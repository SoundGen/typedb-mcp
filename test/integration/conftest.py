import os
import secrets

import pytest
import requests

import config
import database
from query import query


@pytest.fixture(scope="session", autouse=True)
def typedb_it():
    """Point the server modules at the TypeDB named by TYPEDB_IT_URL; skip without it."""
    url = os.environ.get("TYPEDB_IT_URL")
    if not url:
        pytest.skip("TYPEDB_IT_URL not set")
    password = os.environ.get("TYPEDB_PASSWORD")
    if not password:
        pytest.fail("TYPEDB_PASSWORD must be set when TYPEDB_IT_URL is set")
    config.TYPEDB_URL = url
    config.TYPEDB_USERNAME = "admin"
    config.TYPEDB_PASSWORD = password


@pytest.fixture
def temp_db():
    """Throwaway database with two synthetic items; deleted afterwards."""
    config.READ_ONLY = False
    name = "mcp_it_" + secrets.token_hex(4)
    database.create_database(name)
    try:
        query("define attribute item-id, value string; entity item, owns item-id @key;", name, "schema")
        query('insert $a isa item, has item-id "ITEM-0001"; $b isa item, has item-id "ITEM-0002";', name, "write")
        yield name
    finally:
        config.READ_ONLY = False
        try:
            database.delete_database(name)
        except requests.HTTPError as e:
            body = e.args[0] if e.args and isinstance(e.args[0], dict) else {}
            # This build answers a missing database with 400 DBD1, not 404.
            if e.response.status_code != 404 and body.get("code") != "DBD1":
                raise


# ---- synthetic search database (no real data; seeded, so runs are reproducible) ----
import json
import random
import struct

import embedding
import retrieve
from common import UpstreamError, typedb_request, handle_typedb_response

DIM = 16
N_ITEMS = 150  # > 128 so the HNSW candidate expansion path runs
SYNTH_MODEL = "synthetic-model"

SEARCH_SCHEMA = f"""define
  attribute embedding-model, value string;
  attribute embedding-dimension, value integer;
  entity embedding-config, owns embedding-model @card(1..1), owns embedding-dimension @card(1..1);
  attribute embedding-{DIM}, value vector({DIM}, "float32") @index(hnsw:cosine);
  attribute item-id, value string;
  attribute label, value string;
  entity item, owns item-id @key, owns label, owns embedding-{DIM} @card(0..1);
"""

INFO_TQL = 'match $c isa embedding-config, has embedding-model $m, has embedding-dimension $d;\nfetch { "model": $m, "dimension": $d };\n'


def search_tql(threshold: str) -> str:
    return (
        f'given $q: vector({DIM}, "float32");\n'
        "match\n"
        f"  let $e, $s in cosine_similarity_search(embedding-{DIM}, $q, {threshold});\n"
        f"  $i isa item, has embedding-{DIM} $e, has item-id $id, has label $l;\n"
        "sort $s desc, $id asc;\n"
        "limit @K@;\n"
        'fetch { "id": $id, "label": $l, "score": $s };\n'
    )


def candidates_tql() -> str:
    return (
        f"match $i isa item, has item-id $id, has label $l, has embedding-{DIM} $e;\n"
        "sort $id asc;\n"
        'fetch { "id": $id, "label": $l, "vector": $e };\n'
    )


def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def synthetic_vectors() -> dict[str, list[float]]:
    rnd = random.Random(42)
    centres = [[rnd.gauss(0, 1) for _ in range(DIM)] for _ in range(30)]
    return {f"ITEM-{i:04d}": [f32(c + rnd.gauss(0, 0.8)) for c in centres[i % 30]] for i in range(1, N_ITEMS + 1)}


def write(db: str, tql: str, rows=None, tx: str = "write") -> None:
    body = {"databaseName": db, "transactionType": tx, "query": tql, "commit": True}
    if rows is not None:
        body["givenRows"] = rows
    handle_typedb_response(typedb_request("POST", "/v1/query", json=body))


def new_database() -> str:
    name = "mcp_it_" + secrets.token_hex(4)
    config.READ_ONLY = False
    database.create_database(name)
    return name


def drop_database(name: str) -> None:
    try:
        database.delete_database(name)
    except requests.HTTPError as e:
        body = e.args[0] if e.args and isinstance(e.args[0], dict) else {}
        if e.response.status_code != 404 and body.get("code") != "DBD1":
            raise


@pytest.fixture(scope="module")
def search_db():
    """Synthetic database: marker row plus 150 items with 16-dim vectors. Yields (name, vectors by id)."""
    name = new_database()
    try:
        write(name, SEARCH_SCHEMA, tx="schema")
        write(name, f'insert $c isa embedding-config, has embedding-model "{SYNTH_MODEL}", has embedding-dimension {DIM};')
        vectors = synthetic_vectors()
        insert = (
            f'given $id: string, $l: string, $v: vector({DIM}, "float32");\n'
            f"insert $i isa item, has item-id == $id, has label == $l, has embedding-{DIM} == $v;"
        )
        items = list(vectors.items())
        for start in range(0, len(items), 50):
            rows = [
                {
                    "id": {"kind": "value", "valueType": "string", "value": id_},
                    "l": {"kind": "value", "valueType": "string", "value": "synthetic " + str(int(id_[5:]))},
                    "v": {"kind": "value", "valueType": f'vector({DIM}, "float32")', "value": vec},
                }
                for id_, vec in items[start:start + 50]
            ]
            write(name, insert, rows)
        yield name, vectors
    finally:
        config.READ_ONLY = False
        drop_database(name)


@pytest.fixture(scope="module")
def queries_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("queries")
    (d / "embedding_info.tql").write_text(INFO_TQL)
    (d / "nearest.tql").write_text(search_tql("-1.0"))
    (d / "close.tql").write_text(search_tql("0.5"))
    (d / "nearest.candidates.tql").write_text(candidates_tql())
    (d / "close.candidates.tql").write_text(candidates_tql())
    return d


def fake_embed(vectors):
    """'synthetic query <n>' -> vector of ITEM-n plus fixed-seed noise, plain doubles like real OpenAI output."""
    def embed(text):
        prefix = "synthetic query "
        if not (text.startswith(prefix) and text[len(prefix):].isdigit()):
            raise UpstreamError("embedding request failed: fake has no vector")
        n = int(text[len(prefix):])
        rnd = random.Random(1000 + n)
        return [x + rnd.gauss(0, 0.05) for x in vectors[f"ITEM-{n:04d}"]]
    return embed


@pytest.fixture(params=[False, True], ids=["typedb", "client-cosine"])
def search_server(request, monkeypatch, search_db, queries_dir):
    """Search server in both ranking modes; the candidate cache is cleared around every test."""
    return make_search_server(request.param, monkeypatch, search_db, queries_dir)


@pytest.fixture
def server_modes(monkeypatch, search_db, queries_dir):
    """Factory for tests that compare both modes: server_modes(client_cosine) -> server."""
    return lambda client: make_search_server(client, monkeypatch, search_db, queries_dir)


def make_search_server(client_cosine, monkeypatch, search_db, queries_dir):
    from server import build_server
    monkeypatch.setattr(retrieve, "_CANDIDATES", {})  # undone by monkeypatch after the test
    name, vectors = search_db
    for attr, value in (
        ("QUERIES_DIR", str(queries_dir)), ("DATABASES", (name,)), ("EMBEDDING_PROVIDER", "openai"),
        ("EMBEDDING_MODEL", SYNTH_MODEL), ("EMBEDDING_DIMENSIONS", DIM), ("READ_ONLY", False),
        ("CLIENT_COSINE", client_cosine),
    ):
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(retrieve, "TEMPLATES", {})
    monkeypatch.setattr(retrieve, "INFO_TEMPLATE", "")
    monkeypatch.setattr(retrieve, "CANDIDATE_TEMPLATES", {})
    monkeypatch.setattr(retrieve, "THRESHOLDS", {})
    monkeypatch.setenv("OPENAI_API_KEY", "it-dummy-key")  # the real key is never used here
    monkeypatch.setattr(embedding, "embed", fake_embed(vectors))
    retrieve.load_templates()
    retrieve.startup_check()
    return build_server(read_only=True, search=True)
