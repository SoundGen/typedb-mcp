import os
import re
import sys
import time
from pathlib import Path

import requests

import config
import embedding
from common import InputError, UpstreamError, typedb_request

TEMPLATE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VECTOR_RE = re.compile(r'given\s+\$q\s*:\s*vector\((\d+),\s*"float32"\)')
_PLACEHOLDER_RE = re.compile(r"@[A-Z][A-Z0-9_]*@")
_ERR_CODE_RE = re.compile(r"[A-Z]{3}[0-9]+")

TEMPLATES: dict[str, str] = {}  # search templates by name, loaded once at start
INFO_TEMPLATE = ""


def fail(message: str):
    print("error: " + message, file=sys.stderr)
    raise SystemExit(1)


def load_templates() -> None:
    """Read <queries dir>/*.tql: embedding_info.tql plus one search template per other valid file name."""
    global INFO_TEMPLATE
    TEMPLATES.clear()
    INFO_TEMPLATE = ""
    root = Path(config.QUERIES_DIR) if config.QUERIES_DIR else None
    if root is None or not root.is_dir():
        fail(f"queries dir is not a directory: {config.QUERIES_DIR}")
    for path in sorted(root.glob("*.tql")):
        stem = path.stem
        text = path.read_text(encoding="utf-8")
        if stem == "embedding_info":
            INFO_TEMPLATE = text
        elif stem.endswith(".candidates"):
            continue  # client-side cosine candidates, loaded elsewhere
        elif TEMPLATE_RE.fullmatch(stem):
            dims = _VECTOR_RE.findall(text)
            if len(dims) != 1 or text.count("given $q") != 1:
                fail(f'template {path.name}: must declare given $q: vector(N, "float32") exactly once')
            if int(dims[0]) != config.EMBEDDING_DIMENSIONS:
                fail(f"template {path.name}: vector length {dims[0]} differs from --embedding-dimensions {config.EMBEDDING_DIMENSIONS}")
            if "@K@" not in text:
                fail(f"template {path.name}: placeholder @K@ is missing")
            if set(_PLACEHOLDER_RE.findall(text)) - {"@K@"}:
                fail(f"template {path.name}: only the placeholder @K@ is allowed")
            TEMPLATES[stem] = text
        else:
            fail(f"template file name not allowed: {path.name}")
    if not INFO_TEMPLATE:
        fail(f"{root}/embedding_info.tql is missing")


def _query(database: str, tql: str, given_rows=None) -> dict:
    """POST /v1/query as a read transaction; errors carry only the HTTP status and TypeDB's error code."""
    body = {
        "databaseName": database, "transactionType": "read", "query": tql,
        "queryOptions": {"includeQueryStructure": False},
    }
    if given_rows is not None:
        body["givenRows"] = given_rows
    try:
        r = typedb_request("POST", "/v1/query", json=body)
    except (requests.ConnectionError, requests.Timeout):
        raise UpstreamError("typedb request failed: no connection") from None
    except (requests.RequestException, ValueError):  # e.g. sign-in rejected
        raise UpstreamError("typedb request failed: bad response") from None
    if r.status_code >= 400:
        code = ""
        try:
            raw = r.json().get("code")
            if isinstance(raw, str) and _ERR_CODE_RE.fullmatch(raw):
                code = " " + raw
        except (ValueError, AttributeError):
            pass
        raise UpstreamError(f"typedb request failed: HTTP {r.status_code}{code}") from None
    try:
        data = r.json()
    except ValueError:
        raise UpstreamError("typedb request failed: bad response") from None
    if not isinstance(data, dict):
        raise UpstreamError("typedb request failed: bad response")
    if r.status_code == 206 or data.get("warning") is not None:
        raise UpstreamError("typedb request failed: truncated answer")
    return data


def _wait_for_typedb() -> None:
    for attempt in range(10):
        try:
            r = typedb_request("GET", "/v1/databases", timeout=10)
        except (requests.ConnectionError, requests.Timeout):  # only these are retried
            if attempt == 9:
                fail("typedb is not reachable")
            time.sleep(1)
            continue
        except (requests.RequestException, ValueError):
            fail("typedb sign-in failed")
        if r.status_code >= 400:
            fail(f"typedb request failed: HTTP {r.status_code}")
        return


def startup_check() -> None:
    """Refuse to start (exit 1) unless every database's marker, type schema and key match the configuration."""
    if not os.environ.get("OPENAI_API_KEY"):
        fail("OPENAI_API_KEY is not set")
    _wait_for_typedb()
    want = f'vector({config.EMBEDDING_DIMENSIONS}, "float32")'
    for db in config.DATABASES:
        try:
            rows = _query(db, INFO_TEMPLATE).get("answers")
            if not isinstance(rows, list) or len(rows) != 1:
                fail(f"database {db}: embedding_info returned {len(rows) if isinstance(rows, list) else '?'} rows, expected exactly 1")
            row = rows[0]
            if not isinstance(row, dict) or row.get("model") != config.EMBEDDING_MODEL:
                fail(f"database {db}: marker model {row.get('model') if isinstance(row, dict) else '?'!r} differs from --embedding-model {config.EMBEDDING_MODEL!r}")
            dim = row.get("dimension")
            if type(dim) is not int or dim != config.EMBEDDING_DIMENSIONS:
                fail(f"database {db}: marker dimension {dim!r} differs from --embedding-dimensions {config.EMBEDDING_DIMENSIONS}")
            r = typedb_request("GET", f"/v1/databases/{db}/type-schema")
            if r.status_code >= 400:
                fail(f"database {db}: type schema request failed: HTTP {r.status_code}")
            if want not in r.text:
                fail(f"database {db}: type schema declares no {want}")
        except UpstreamError as e:
            fail(f"database {db}: {e}")
        except (requests.RequestException, ValueError):
            fail(f"database {db}: typedb request failed: no connection")


def validate(database, template, text, k) -> None:
    """Strict input check (HTTP gets no Pydantic coercion); messages never echo the input."""
    if not (isinstance(database, str) and database in config.DATABASES):
        raise InputError("invalid database")
    if not (isinstance(template, str) and TEMPLATE_RE.fullmatch(template) and template in TEMPLATES):
        raise InputError("invalid template")
    if not (isinstance(text, str) and 1 <= len(text) <= 8000 and text.strip()):
        raise InputError("invalid text")
    if not (type(k) is int and 1 <= k <= 50):
        raise InputError("invalid k")


def retrieve(database: str, template: str, text: str, k: int = 5) -> dict:
    """Embed text, run the named template with the vector bound to $q, return {template, model, dimension, results}."""
    validate(database, template, text, k)
    vector = embedding.check_vector(embedding.embed(text), config.EMBEDDING_DIMENSIONS)
    # Trust boundary: caller text reaches only the embedding provider; TypeDB sees a checked int (@K@) and a givenRows vector.
    tql = TEMPLATES[template].replace("@K@", str(k))
    rows = [{"q": {"kind": "value", "valueType": f'vector({config.EMBEDDING_DIMENSIONS}, "float32")', "value": vector}}]
    answers = _query(database, tql, rows).get("answers")
    if not isinstance(answers, list):
        raise UpstreamError("typedb request failed: bad response")
    return {"template": template, "model": config.EMBEDDING_MODEL, "dimension": config.EMBEDDING_DIMENSIONS, "results": answers}
