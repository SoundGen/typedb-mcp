import asyncio
import math

import pytest
import requests
from fastmcp import Client
from starlette.testclient import TestClient

import config
import retrieve
from conftest import SEARCH_SCHEMA, drop_database, f32, new_database, write

pytestmark = pytest.mark.integration


def mcp_call(server, args):
    async def go():
        async with Client(server) as client:
            return (await client.call_tool("semantic_search", args)).data
    return asyncio.run(go())


def reference(vectors, query, k, threshold):
    """Exact cosine over the stored float32 vectors, sorted by (-score, id)."""
    q = [f32(x) for x in query]
    qn = math.sqrt(sum(x * x for x in q))
    scored = [(sum(a * b for a, b in zip(q, v)) / (qn * math.sqrt(sum(b * b for b in v))), id_) for id_, v in vectors.items()]
    return sorted([(s, i) for s, i in scored if s >= threshold], key=lambda t: (-t[0], t[1]))[:k]


def test_tool_and_route_agree_and_match_exact_cosine(search_server, search_db):
    _, vectors = search_db
    import embedding
    body = {"database": search_db[0], "template": "nearest", "text": "synthetic query 7", "k": 5}
    via_mcp = mcp_call(search_server, body)
    with TestClient(search_server.http_app(), base_url="http://127.0.0.1:8001") as tc:
        r = tc.post("/v1/retrieve", json=body)
    assert r.status_code == 200
    assert r.json() == via_mcp
    assert set(via_mcp) == {"template", "model", "dimension", "results"}
    assert via_mcp["template"] == "nearest" and via_mcp["model"] == "synthetic-model" and via_mcp["dimension"] == 16
    results = via_mcp["results"]
    assert len(results) == 5
    assert all(set(x) == {"id", "label", "score"} for x in results)
    assert [(-x["score"], x["id"]) for x in results] == sorted((-x["score"], x["id"]) for x in results)
    ref = reference(vectors, embedding.embed("synthetic query 7"), 5, -1.0)
    assert [x["id"] for x in results] == [i for _, i in ref]


def test_threshold_is_not_padded(search_server, search_db):
    _, vectors = search_db
    import embedding
    body = {"database": search_db[0], "template": "close", "text": "synthetic query 7", "k": 50}
    with TestClient(search_server.http_app(), base_url="http://127.0.0.1:8001") as tc:
        results = tc.post("/v1/retrieve", json=body).json()["results"]
    ref = reference(vectors, embedding.embed("synthetic query 7"), 50, 0.5)
    # Pitfall 5: no candidate within 1e-5 of the threshold, else TypeDB and Python could disagree
    assert all(abs(s - 0.5) > 1e-5 for s, _ in reference(vectors, embedding.embed("synthetic query 7"), 150, -1.0))
    assert all(x["score"] >= 0.5 for x in results)
    assert 0 < len(results) < 50
    assert [x["id"] for x in results] == [i for _, i in ref]


# Indices chosen at seed 42: no exact score of these queries lies within 1e-5 of the 0.5 threshold (Pitfall 5).
EQUALITY_QUERIES = [3, 7, 12, 23, 66]


@pytest.mark.parametrize("template,k", [("nearest", 10), ("close", 50)])
def test_client_cosine_equals_typedb_search(server_modes, search_db, template, k):
    import embedding
    _, vectors = search_db
    std, client = server_modes(False), server_modes(True)
    for n in EQUALITY_QUERIES:
        text = f"synthetic query {n}"
        ref = reference(vectors, embedding.embed(text), 150, -1.0)
        assert all(abs(s - 0.5) > 1e-5 for s, _ in ref)
        body = {"database": search_db[0], "template": template, "text": text, "k": k}
        a, b = mcp_call(std, body)["results"], mcp_call(client, body)["results"]
        assert a, text
        assert [x["id"] for x in a] == [x["id"] for x in b]
        assert [x["label"] for x in a] == [x["label"] for x in b]
        assert max(abs(x["score"] - y["score"]) for x, y in zip(a, b)) <= 1e-5


def test_health(search_server):
    with TestClient(search_server.http_app(), base_url="http://127.0.0.1:8001") as tc:
        r = tc.get("/health")
    assert (r.status_code, r.json()) == (200, {"status": "ok"})


def test_query_text_never_reaches_typedb(search_server, search_db, monkeypatch):
    bodies = []
    real = requests.sessions.Session.request

    def spy(session, method, url, **kwargs):
        bodies.append(str(kwargs.get("json")) + str(kwargs.get("data")))
        return real(session, method, url, **kwargs)

    monkeypatch.setattr(requests.sessions.Session, "request", spy)
    mcp_call(search_server, {"database": search_db[0], "template": "nearest", "text": "synthetic query 7", "k": 3})
    if not config.CLIENT_COSINE:  # client mode sends no vector at all
        assert any("givenRows" in b for b in bodies)
    assert not any("synthetic query" in b for b in bodies)


def refused(capsys, fn, *needles):
    with pytest.raises(SystemExit) as e:
        fn()
    assert e.value.code == 1
    err = capsys.readouterr().err
    assert "it-dummy-key" not in err
    for n in needles:
        assert n in err, err


def test_start_refused_on_other_model(search_server, search_db, monkeypatch, capsys):
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "other-model")
    refused(capsys, retrieve.startup_check, f"database {search_db[0]}", "'synthetic-model'", "'other-model'")


def test_start_refused_on_other_dimension(search_server, search_db, monkeypatch, capsys):
    # templates stay loaded for 16; only the configured dimension changes, so the marker comparison is what trips
    monkeypatch.setattr(config, "EMBEDDING_DIMENSIONS", 32)
    refused(capsys, retrieve.startup_check, f"database {search_db[0]}", "dimension 16")
    refused(capsys, retrieve.load_templates, "vector length 16")


def test_start_refused_without_marker_row(search_server, monkeypatch, capsys):
    empty = new_database()
    try:
        write(empty, SEARCH_SCHEMA, tx="schema")
        monkeypatch.setattr(config, "DATABASES", (empty,))
        refused(capsys, retrieve.startup_check, f"database {empty}", "0 rows")
    finally:
        drop_database(empty)


@pytest.mark.parametrize("patch", [
    {"template": "missing"}, {"template": "embedding_info"}, {"template": "nearest.candidates"},
    {"database": "other"}, {"k": 0}, {"k": 51}, {"k": True}, {"k": "5"}, {"text": "  "}, {"threshold": 0.5},
])
def test_invalid_input_answers_400(search_server, search_db, patch):
    body = {"database": search_db[0], "template": "nearest", "text": "synthetic query 7", **patch}
    with TestClient(search_server.http_app(), base_url="http://127.0.0.1:8001") as tc:
        r = tc.post("/v1/retrieve", json=body)
    assert r.status_code == 400 and set(r.json()) == {"error"}
