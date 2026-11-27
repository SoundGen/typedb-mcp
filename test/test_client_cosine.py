import json
import math
import struct

import pytest
import requests

import common
import config
import embedding
import retrieve
import server
from common import UpstreamError

DIM = 2
MAIN = 'given $q: vector(2, "float32");\nmatch let $e, $s in cosine_similarity_search(embedding-2, $q, {t});\nsort $s desc, $id asc;\nlimit @K@;\nfetch {{ "id": $id }};\n'
CAND = 'match $i isa item, has item-id $id, has embedding-2 $e;\nsort $id asc;\nfetch { "id": $id, "label": $id, "vector": $e };\n'
INFO = 'match $c isa embedding-config;\nfetch { "model": "m1", "dimension": 2 };\n'
DOCS = [
    {"id": "b", "label": "lb", "vector": [1.0, 0.0]},
    {"id": "a", "label": "la", "vector": [1.0, 0.0]},  # ties with b: id ascending decides
    {"id": "c", "label": "lc", "vector": [0.0, 1.0]},  # orthogonal to the query: score 0.0
    {"id": "d", "label": "ld", "vector": [0.0, 0.0]},  # zero norm: skipped
    {"id": "e", "label": "le", "vector": [1.0, 1.0]},
]


@pytest.fixture
def env(monkeypatch):
    class State:
        status = 200
        docs = DOCS
        warning = None
        queries = []

    st = State()
    st.queries = []

    def fake(session, method, url, **kwargs):
        path = url.removeprefix("http://typedb.test")
        r = requests.Response()
        r.status_code = 200
        if path == "/v1/signin":
            r._content = b'{"token": "t"}'
            return r
        if path != "/v1/query":
            pytest.fail(f"unexpected request {method} {path}")
        st.queries.append(kwargs["json"])
        r.status_code = st.status
        r._content = json.dumps({"answerType": "conceptDocuments", "answers": st.docs, "warning": st.warning}).encode()
        return r

    monkeypatch.setattr(requests.sessions.Session, "request", fake)
    monkeypatch.setattr(common, "_token", None)
    for attr, value in (("TYPEDB_URL", "http://typedb.test"), ("TOKEN_REUSE", True), ("DATABASES", ("db1", "db2")),
                        ("EMBEDDING_MODEL", "m1"), ("EMBEDDING_DIMENSIONS", DIM), ("CLIENT_COSINE", True)):
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(retrieve, "TEMPLATES", {"t0": MAIN.format(t="0.0"), "t1": MAIN.format(t="0.1")})
    monkeypatch.setattr(retrieve, "THRESHOLDS", {"t0": 0.0, "t1": 0.1})
    monkeypatch.setattr(retrieve, "CANDIDATE_TEMPLATES", {"t0": CAND, "t1": CAND})
    monkeypatch.setattr(retrieve, "_CANDIDATES", {})
    monkeypatch.setattr(embedding, "embed", lambda text: [1.0, 0.0])
    return st


def ids(out):
    return [x["id"] for x in out["results"]]


def test_threshold_boundary_keeps_orthogonal_at_zero_and_drops_at_point_one(env):
    assert ids(retrieve.retrieve("db1", "t0", "x", 50)) == ["a", "b", "e", "c"]
    assert ids(retrieve.retrieve("db1", "t1", "x", 50)) == ["a", "b", "e"]


def test_sort_score_desc_then_id_asc_and_cut_at_k(env):
    out = retrieve.retrieve("db1", "t0", "x", 2)
    assert ids(out) == ["a", "b"]
    assert retrieve.retrieve("db1", "t0", "x", 3)["results"][2]["id"] == "e"


def test_scores_are_cosine_and_vector_is_removed(env):
    out = retrieve.retrieve("db1", "t0", "x", 50)
    by = {x["id"]: x for x in out["results"]}
    assert by["a"]["score"] == pytest.approx(1.0)
    assert by["e"]["score"] == pytest.approx(1 / math.sqrt(2))
    assert by["c"]["score"] == 0.0
    assert all(set(x) == {"id", "label", "score"} for x in out["results"])


def test_response_shape_equals_standard_mode(env):
    out = retrieve.retrieve("db1", "t0", "x", 1)
    assert out == {"template": "t0", "model": "m1", "dimension": DIM, "results": [{"id": "a", "label": "la", "score": out["results"][0]["score"]}]}


def test_query_vector_is_rounded_to_float32(env, monkeypatch):
    monkeypatch.setattr(embedding, "embed", lambda text: [0.1, 0.2])
    f = lambda x: struct.unpack("f", struct.pack("f", x))[0]
    q = [f(0.1), f(0.2)]
    out = retrieve.retrieve("db1", "t0", "x", 50)
    by = {x["id"]: x["score"] for x in out["results"]}
    assert by["a"] == q[0] / math.sqrt(q[0] ** 2 + q[1] ** 2)


def test_fewer_matches_give_fewer_results(env):
    env.docs = [DOCS[0]]
    assert ids(retrieve.retrieve("db1", "t0", "x", 10)) == ["b"]


def test_one_candidates_query_per_database_and_template(env):
    for _ in range(3):
        retrieve.retrieve("db1", "t0", "x", 5)
    assert len(env.queries) == 1
    retrieve.retrieve("db1", "t1", "x", 5)
    retrieve.retrieve("db2", "t0", "x", 5)
    assert len(env.queries) == 3


def test_candidates_request_shape(env):
    retrieve.retrieve("db1", "t0", "x", 5)
    body = env.queries[0]
    assert body["transactionType"] == "read" and body["query"] == CAND and "givenRows" not in body
    assert body["queryOptions"] == {"includeQueryStructure": False, "answerCountLimit": 100000}


@pytest.mark.parametrize("status,warning", [(206, None), (200, "limit reached")])
def test_truncated_candidates_fail_the_request(env, status, warning):
    env.status, env.warning = status, warning
    with pytest.raises(UpstreamError, match="typedb request failed: truncated answer"):
        retrieve.retrieve("db1", "t0", "x", 5)
    assert retrieve._CANDIDATES == {}


@pytest.mark.parametrize("bad", [
    {"label": "x", "vector": [1.0, 0.0]},
    {"id": 7, "vector": [1.0, 0.0]},
    {"id": "x", "vector": "1,0"},
    {"id": "x", "vector": [1.0]},
    {"id": "x", "vector": [1.0, True]},
    {"id": "x", "vector": [1.0, "0"]},
    {"id": "x", "vector": [1.0, 1e999]},
    {"id": "x", "vector": [1.0, 0.0], "score": 1},
    "not a document",
])
def test_malformed_candidate_is_rejected(env, bad):
    env.docs = [DOCS[0], bad]
    with pytest.raises(UpstreamError, match="typedb request failed: bad candidate"):
        retrieve.retrieve("db1", "t0", "x", 5)


def test_zero_query_vector_is_rejected(env, monkeypatch):
    monkeypatch.setattr(embedding, "embed", lambda text: [0.0, 0.0])
    with pytest.raises(UpstreamError, match="embedding request failed: bad vector"):
        retrieve.retrieve("db1", "t0", "x", 5)


# ---- start checks ----

def write_queries(tmp_path, main=None, cand=CAND, info=INFO):
    (tmp_path / "embedding_info.tql").write_text(info)
    (tmp_path / "t0.tql").write_text(main if main is not None else MAIN.format(t="0.5"))
    if cand is not None:
        (tmp_path / "t0.candidates.tql").write_text(cand)


def load(monkeypatch, tmp_path, client):
    monkeypatch.setattr(config, "QUERIES_DIR", str(tmp_path))
    monkeypatch.setattr(config, "EMBEDDING_DIMENSIONS", DIM)
    monkeypatch.setattr(config, "CLIENT_COSINE", client)
    retrieve.load_templates()


def test_client_mode_loads_candidates_and_threshold(monkeypatch, tmp_path):
    write_queries(tmp_path)
    load(monkeypatch, tmp_path, True)
    assert retrieve.THRESHOLDS == {"t0": 0.5} and retrieve.CANDIDATE_TEMPLATES == {"t0": CAND}


def test_standard_mode_ignores_candidates_files(monkeypatch, tmp_path):
    write_queries(tmp_path, cand=None)
    load(monkeypatch, tmp_path, False)
    assert retrieve.THRESHOLDS == {} and retrieve.CANDIDATE_TEMPLATES == {}
    write_queries(tmp_path, cand="not even tql @K@ $q")
    load(monkeypatch, tmp_path, False)
    assert list(retrieve.TEMPLATES) == ["t0"]


@pytest.mark.parametrize("kwargs,needle", [
    ({"cand": None}, "t0.candidates.tql is missing"),
    ({"cand": CAND + "limit @K@;"}, "t0.candidates.tql"),
    ({"cand": CAND + "# $q"}, "t0.candidates.tql"),
    ({"main": MAIN.format(t="0.5").replace("0.5", "$t")}, "found 0"),
    ({"main": MAIN.format(t="0.5") + MAIN.format(t="0.5").split("\n")[1]}, "found"),
])
def test_client_mode_refuses_to_start(monkeypatch, tmp_path, capsys, kwargs, needle):
    write_queries(tmp_path, **kwargs)
    with pytest.raises(SystemExit) as e:
        load(monkeypatch, tmp_path, True)
    assert e.value.code == 1
    assert needle in capsys.readouterr().err


def test_flag_needs_embedding_provider(capsys):
    with pytest.raises(SystemExit) as e:
        server.parse_args(["--typedb-address", "http://x", "--client-cosine"])
    assert e.value.code == 2
    assert "--client-cosine needs --embedding-provider" in capsys.readouterr().err


def test_flag_is_accepted_with_search():
    args = server.parse_args(["--typedb-address", "http://x", "--client-cosine", "--queries-dir", "q", "--database", "d",
                              "--embedding-provider", "openai", "--embedding-model", "m", "--embedding-dimensions", "2"])
    assert args.client_cosine is True
