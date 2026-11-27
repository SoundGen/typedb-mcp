import json
import logging

import pytest
import requests

import config
import embedding
from common import UpstreamError

KEY = "sk-test-secret-key-1234567890"
DIM = 4


@pytest.fixture
def http(monkeypatch):
    """Replaces Session.request; fails on any URL except the OpenAI embeddings endpoint. Set .status/.body/.error."""
    class State:
        calls = []
        status = 200
        body = {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]}
        raw = None
        error = None

    state = State()
    state.calls = []

    def fake(session, method, url, **kwargs):
        if url != "https://api.openai.com/v1/embeddings":
            pytest.fail(f"unexpected request {method} {url}")
        state.calls.append((method, url, kwargs))
        if state.error:
            raise state.error
        r = requests.Response()
        r.status_code = state.status
        r._content = state.raw if state.raw is not None else json.dumps(state.body).encode()
        return r

    monkeypatch.setattr(requests.sessions.Session, "request", fake)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "m1")
    monkeypatch.setattr(config, "EMBEDDING_DIMENSIONS", DIM)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    return state


def fails(text_part="embedding request failed"):
    return pytest.raises(UpstreamError, match=text_part)


def test_request_shape(http):
    assert embedding.embed("hello") == [0.1, 0.2, 0.3, 0.4]
    (method, url, kw), = http.calls
    assert (method.upper(), url) == ("POST", "https://api.openai.com/v1/embeddings")
    assert kw["json"] == {"model": "m1", "input": "hello", "dimensions": DIM}
    assert kw["headers"] == {"Authorization": f"Bearer {KEY}"}
    assert kw["timeout"] == (5, 30)


def test_no_api_key(http, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with fails("embedding request failed: no api key"):
        embedding.embed("x")
    assert http.calls == []


def test_connection_error(http):
    http.error = requests.ConnectionError(f"boom {KEY}")
    with fails("embedding request failed: no connection") as e:
        embedding.embed("x")
    assert KEY not in str(e.value) and e.value.__cause__ is None and e.value.__suppress_context__


def test_timeout(http):
    http.error = requests.Timeout("slow")
    with fails("embedding request failed: no connection"):
        embedding.embed("x")


@pytest.mark.parametrize("raw", [b"not json", b"[]", b'{"data": []}', b'{"data": [{}]}', b'{"data": 5}'])
def test_unparsable_answer(http, raw):
    http.raw = raw
    with fails("embedding request failed: bad response"):
        embedding.embed("x")


@pytest.mark.parametrize("status, error, expect", [
    (401, {"message": f"Incorrect API key provided: {KEY[:12]}...", "type": "invalid_request_error", "code": "invalid_api_key"}, "HTTP 401 invalid_api_key"),
    (429, {"message": "You exceeded your quota", "type": "insufficient_quota", "code": "insufficient_quota"}, "HTTP 429 insufficient_quota"),
    (500, {"message": f"oops {KEY}", "type": "server_error", "code": None}, "HTTP 500 server_error"),
    (400, {"message": "x", "code": "bad code with spaces and 1234567890 digits and more"}, "HTTP 400"),
    (400, {"message": "x", "code": "a" * 41}, "HTTP 400"),
])
def test_error_texts_carry_status_and_code_only(http, status, error, expect, caplog):
    http.status = status
    http.body = {"error": error}
    caplog.set_level(logging.DEBUG)
    with pytest.raises(UpstreamError) as e:
        embedding.embed("a caller text")
    assert str(e.value) == f"embedding request failed: {expect}"
    assert KEY[:12] not in str(e.value) and "caller" not in str(e.value)
    assert KEY[:12] not in caplog.text and "a caller text" not in caplog.text


@pytest.mark.parametrize("raw", [b"<html>", b'"just a string"', b'{"error": "text"}', b"[1]"])
def test_error_with_odd_body(http, raw):
    http.status = 503
    http.raw = raw
    with pytest.raises(UpstreamError) as e:
        embedding.embed("x")
    assert str(e.value) == "embedding request failed: HTTP 503"


@pytest.mark.parametrize("vec", [
    [0.1, 0.2, 0.3],                      # wrong length
    [0.1, 0.2, 0.3, 0.4, 0.5],
    [0.1, 0.2, 0.3, float("nan")],
    [0.1, 0.2, 0.3, 1e39],                # outside float32
    [0.1, 0.2, 0.3, float("inf")],
    [0.1, 0.2, 0.3, True],                # bool is not a number here
    [0.1, 0.2, 0.3, "0.4"],
    "0.1,0.2,0.3,0.4",
    None,
])
def test_check_vector_rejects(vec):
    with fails("embedding request failed: bad vector") as e:
        embedding.check_vector(vec, DIM)
    assert "1e+39" not in str(e.value) and "0.1" not in str(e.value)


def test_check_vector_accepts_ints_and_floats():
    v = [1, 0.5, -3.4e38, 0]
    assert embedding.check_vector(v, DIM) is v
