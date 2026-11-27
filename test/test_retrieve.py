import json
import logging

import pytest
import requests

import common
import config
import embedding
import retrieve
from common import UpstreamError

DIM = 4
TEXT = "caller text 4711"
SEARCH = 'given $q: vector(4, "float32");\nmatch let $e, $s in cosine_similarity_search(embedding-4, $q, 0.1);\nsort $s desc;\nlimit @K@;\nfetch { "id": $s };\n'
VEC = [0.25, -0.5, 0.125, 0.0625]


@pytest.fixture
def env(monkeypatch):
    """Fake TypeDB behind Session.request; any URL except sign-in and /v1/query fails the test."""
    class State:
        status = 200
        body = {"answerType": "conceptDocuments", "answers": [{"id": 0.9}], "warning": None}
        raw = None
        error = None
        queries = []
        log = []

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
        st.queries.append(kwargs)
        if st.error:
            raise st.error
        r.status_code = st.status
        r._content = st.raw if st.raw is not None else json.dumps(st.body).encode()
        return r

    monkeypatch.setattr(requests.sessions.Session, "request", fake)
    monkeypatch.setattr(common, "_token", None)
    for attr, value in (("TYPEDB_URL", "http://typedb.test"), ("TOKEN_REUSE", True), ("DATABASES", ("db1",)),
                        ("EMBEDDING_MODEL", "m1"), ("EMBEDDING_DIMENSIONS", DIM)):
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(retrieve, "TEMPLATES", {"search": SEARCH})
    monkeypatch.setattr(embedding, "embed", lambda text: list(VEC))
    return st


def test_request_to_typedb_has_exact_shape(env):
    out = retrieve.retrieve("db1", "search", TEXT, 7)
    assert out == {"template": "search", "model": "m1", "dimension": DIM, "results": [{"id": 0.9}]}
    (kw,) = env.queries
    body = kw["json"]
    assert body == {
        "databaseName": "db1", "transactionType": "read",
        "query": SEARCH.replace("@K@", "7"),
        "queryOptions": {"includeQueryStructure": False},
        "givenRows": [{"q": {"kind": "value", "valueType": 'vector(4, "float32")', "value": VEC}}],
    }
    assert TEXT not in json.dumps(body)


def test_k_defaults_to_5(env):
    retrieve.retrieve("db1", "search", TEXT)
    assert "limit 5;" in env.queries[0]["json"]["query"]


def test_no_match_gives_empty_results(env):
    env.body = {"answerType": "conceptDocuments", "answers": [], "warning": None}
    assert retrieve.retrieve("db1", "search", TEXT, 3)["results"] == []


@pytest.mark.parametrize("status, body", [
    (206, {"answers": [], "warning": None}),
    (200, {"answers": [], "warning": "answer limit reached"}),
])
def test_truncated_answer_fails(env, status, body):
    env.status, env.body = status, body
    with pytest.raises(UpstreamError, match="^typedb request failed: truncated answer$"):
        retrieve.retrieve("db1", "search", TEXT, 3)


def test_connection_error(env):
    env.error = requests.ConnectionError("down " + str(VEC))
    with pytest.raises(UpstreamError) as e:
        retrieve.retrieve("db1", "search", TEXT, 3)
    assert str(e.value) == "typedb request failed: no connection"
    assert e.value.__cause__ is None and e.value.__suppress_context__


@pytest.mark.parametrize("raw", [b"not json", b"[]", b'{"answers": "x"}', b'{"warning": null}'])
def test_bad_response(env, raw):
    env.raw = raw
    with pytest.raises(UpstreamError, match="^typedb request failed: bad response$"):
        retrieve.retrieve("db1", "search", TEXT, 3)


@pytest.mark.parametrize("code, shown", [("GVN7", " GVN7"), ("gvn7", ""), ("GVN7 x", ""), (None, "")])
def test_typedb_errors_carry_status_and_code_only(env, caplog, code, shown):
    env.status = 400
    env.body = {"code": code, "message": f"[GVN7] bad value {VEC} for vector"}
    caplog.set_level(logging.DEBUG)
    with pytest.raises(UpstreamError) as e:
        retrieve.retrieve("db1", "search", TEXT, 3)
    assert str(e.value) == f"typedb request failed: HTTP 400{shown}"
    for needle in ("0.125", "0.0625", "bad value", TEXT):
        assert needle not in str(e.value) and needle not in caplog.text


def test_error_with_unparsable_body(env):
    env.status, env.raw = 500, b"<html>0.125</html>"
    with pytest.raises(UpstreamError, match="^typedb request failed: HTTP 500$"):
        retrieve.retrieve("db1", "search", TEXT, 3)


@pytest.mark.parametrize("vec", [[0.1] * 3, [float("nan")] * 4, [1e39] * 4, [True] * 4])
def test_bad_embedding_never_reaches_typedb(env, monkeypatch, vec):
    monkeypatch.setattr(embedding, "embed", lambda text: vec)
    with pytest.raises(UpstreamError, match="^embedding request failed: bad vector$"):
        retrieve.retrieve("db1", "search", TEXT, 3)
    assert env.queries == []
