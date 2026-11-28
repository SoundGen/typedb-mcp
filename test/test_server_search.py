import asyncio
import json
import logging
import time

import httpx
import pytest
import requests
from fastmcp import Client
from fastmcp.exceptions import ToolError
from starlette.testclient import TestClient

import common
import config
import embedding
import retrieve
import server

DIM = 4
SEARCH = 'given $q: vector(4, "float32");\nmatch let $e, $s in cosine_similarity_search(embedding-4, $q, 0.1);\nsort $s desc;\nlimit @K@;\nfetch { "id": $s };\n'
READ_TOOLS = {"query", "database_list", "database_schema"}
GOOD = {"database": "db1", "template": "search", "text": "warm pad"}


class Typedb:
    """Fake TypeDB: signs in and answers /v1/query with min(limit, available) rows; any other URL fails the test."""

    def __init__(self):
        self.calls = []
        self.available = 20

    def __call__(self, session, method, url, **kwargs):
        path = url.removeprefix("http://typedb.test")
        self.calls.append(path)
        r = requests.Response()
        r.status_code = 200
        if path == "/v1/signin":
            body = {"token": "t"}
        elif path == "/v1/query":
            limit = int(kwargs["json"]["query"].split("limit ")[1].split(";")[0])
            body = {"answers": [{"id": 1 - i / 100} for i in range(min(limit, self.available))], "warning": None}
        else:
            pytest.fail(f"unexpected request {method} {path}")
        r._content = json.dumps(body).encode()
        return r


@pytest.fixture
def typedb(monkeypatch):
    fake = Typedb()
    monkeypatch.setattr(requests.sessions.Session, "request", lambda s, method, url, **kw: fake(s, method, url, **kw))
    monkeypatch.setattr(common, "_token", None)
    for attr, value in (("TYPEDB_URL", "http://typedb.test"), ("TOKEN_REUSE", True), ("READ_ONLY", True),
                        ("DATABASES", ("db1",)), ("EMBEDDING_MODEL", "m1"), ("EMBEDDING_DIMENSIONS", DIM)):
        monkeypatch.setattr(config, attr, value)
    monkeypatch.setattr(retrieve, "TEMPLATES", {"search": SEARCH})
    monkeypatch.setattr(embedding, "embed", lambda text: [0.1, 0.2, 0.3, 0.4])
    return fake


@pytest.fixture
def app(typedb):
    return server.build_server(read_only=True, search=True)


@pytest.fixture
def http(app):
    with TestClient(app.http_app()) as tc:
        yield tc


def mcp(app, args):
    async def go():
        async with Client(app) as client:
            return (await client.call_tool("semantic_search", args)).data
    return asyncio.run(go())


BAD = [
    ("template missing", {"template": "missing"}),
    ("template embedding_info", {"template": "embedding_info"}),
    ("template candidates", {"template": "nearest.candidates"}),
    ("template uppercase", {"template": "Nearest"}),
    ("template 65 chars", {"template": "a" * 65}),
    ("template number", {"template": 5}),
    ("database other", {"database": "other"}),
    ("database case", {"database": "DB1"}),
    ("k 0", {"k": 0}),
    ("k 51", {"k": 51}),
    ("k negative", {"k": -1}),
    ("text empty", {"text": ""}),
    ("text blank", {"text": "   \n\t"}),
    ("text 8001", {"text": "x" * 8001}),
    ("text number", {"text": 12345}),
]
HTTP_ONLY_BAD = [
    ("k true", {"k": True}),
    ("k float", {"k": 5.0}),
    ("k string", {"k": "5"}),
    ("k null", {"k": None}),
    ("extra key", {"threshold": 0.9}),
]


def no_echo(message, patch):
    for v in patch.values():
        if isinstance(v, str) and len(v) > 2:
            assert v not in message


@pytest.mark.parametrize("name, patch", BAD + HTTP_ONLY_BAD, ids=[n for n, _ in BAD + HTTP_ONLY_BAD])
def test_http_rejects_with_400_and_no_echo(http, typedb, patch, name):
    r = http.post("/v1/retrieve", json={**GOOD, **patch})
    assert r.status_code == 400 and set(r.json()) == {"error"}
    no_echo(r.json()["error"], patch)
    assert typedb.calls == []  # rejected before any embedding or TypeDB call


@pytest.mark.parametrize("name, patch", BAD, ids=[n for n, _ in BAD])
def test_tool_rejects_with_tool_error(app, typedb, patch, name):
    with pytest.raises(ToolError) as e:
        mcp(app, {**GOOD, **patch})
    no_echo(str(e.value), patch)
    assert typedb.calls == []


@pytest.mark.parametrize("body", [[1, 2], "text", 5, None, {}, {"database": "db1"}])
def test_http_rejects_bad_body_shapes(http, body):
    r = http.post("/v1/retrieve", json=body)
    assert r.status_code == 400 and set(r.json()) == {"error"}


def test_http_rejects_invalid_json(http):
    r = http.post("/v1/retrieve", content=b'{"database": ', headers={"content-type": "application/json"})
    assert r.status_code == 400 and set(r.json()) == {"error"} and "database" not in r.json()["error"]


def test_k_defaults_to_5_on_http_and_mcp(app, http):
    assert len(http.post("/v1/retrieve", json=GOOD).json()["results"]) == 5
    assert len(mcp(app, GOOD)["results"]) == 5


def test_fewer_matches_give_fewer_results(app, http, typedb):
    typedb.available = 2
    assert len(http.post("/v1/retrieve", json={**GOOD, "k": 10}).json()["results"]) == 2
    typedb.available = 0
    assert http.post("/v1/retrieve", json=GOOD).json()["results"] == []
    assert mcp(app, GOOD)["results"] == []


def test_upstream_failure_is_502_without_secrets(app, http, monkeypatch, caplog):
    def boom(text):
        raise common.UpstreamError("embedding request failed: HTTP 401 invalid_api_key")
    monkeypatch.setattr(embedding, "embed", boom)
    caplog.set_level(logging.DEBUG)
    r = http.post("/v1/retrieve", json=GOOD)
    assert (r.status_code, r.json()) == (502, {"error": "embedding request failed: HTTP 401 invalid_api_key"})
    with pytest.raises(ToolError, match="HTTP 401 invalid_api_key"):
        mcp(app, GOOD)
    assert "warm pad" not in caplog.text


@pytest.mark.parametrize("exc", [ValueError("secret-value"), UnicodeError("secret-value"), RuntimeError("secret-value"), KeyError("secret-value")])
def test_unexpected_exception_is_500_without_message(app, http, monkeypatch, caplog, exc):
    def boom(text):
        raise exc
    monkeypatch.setattr(embedding, "embed", boom)
    caplog.set_level(logging.DEBUG)
    r = http.post("/v1/retrieve", json=GOOD)
    assert (r.status_code, r.json()) == (500, {"error": "internal error"})
    assert "secret-value" not in caplog.text and "warm pad" not in caplog.text


def test_signin_answer_without_token_is_sanitized_502(app, http, monkeypatch):
    def signin_only(session, method, url, **kw):
        r = requests.Response()
        r.status_code = 200
        r._content = b'{"detail": "secret-value"}'
        return r
    monkeypatch.setattr(requests.sessions.Session, "request", signin_only)
    r = http.post("/v1/retrieve", json=GOOD)
    assert (r.status_code, r.json()) == (502, {"error": "typedb request failed: bad response"})
    with pytest.raises(ToolError) as e:
        mcp(app, GOOD)
    assert "secret-value" not in str(e.value) and "KeyError" not in str(e.value)


def test_health_makes_no_http_call(http, typedb):
    r = http.get("/health")
    assert (r.status_code, r.json()) == (200, {"status": "ok"})
    assert typedb.calls == []


def test_health_stays_responsive_during_slow_retrieve(app, typedb, monkeypatch):
    # Assumption A2: a blocking embed runs in a worker thread, so the event loop still answers /health.
    monkeypatch.setattr(embedding, "embed", lambda text: (time.sleep(1.5), [0.1, 0.2, 0.3, 0.4])[1])

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.http_app()), base_url="http://t") as c:
            slow = asyncio.create_task(c.post("/v1/retrieve", json=GOOD))
            await asyncio.sleep(0.2)
            t0 = time.monotonic()
            h = await c.get("/health")
            took = time.monotonic() - t0
            calls_during = len(typedb.calls)
            return h, took, calls_during, await slow

    h, took, calls_during, slow = asyncio.run(go())
    assert h.status_code == 200 and took < 0.5
    assert calls_during == 0
    assert slow.status_code == 200 and len(slow.json()["results"]) == 5


def test_search_off_equals_read_only_config(typedb):
    async def names(s):
        async with Client(s) as c:
            return {t.name for t in await c.list_tools()}
    off = server.build_server(read_only=True)
    assert asyncio.run(names(off)) == READ_TOOLS
    assert asyncio.run(names(server.build_server(read_only=True, search=True))) == READ_TOOLS | {"semantic_search"}
    with TestClient(off.http_app()) as tc:
        assert tc.post("/v1/retrieve", json=GOOD).status_code == 404
        assert tc.get("/health").status_code == 200
