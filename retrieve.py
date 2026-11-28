import math
import operator
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import requests

import config
import embedding
from common import InputError, UpstreamError, typedb_request

TEMPLATE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VECTOR_RE = re.compile(r'given\s+\$q\s*:\s*vector\((\d+),\s*"float32"\)')
_PLACEHOLDER_RE = re.compile(r"@[A-Z][A-Z0-9_]*@")
_ERR_CODE_RE = re.compile(r"[A-Z]{3}[0-9]+")
THRESHOLD_RE = re.compile(r"cosine_similarity_search\(\s*[\w-]+\s*,\s*\$q\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")

TEMPLATES: dict[str, str] = {}  # search templates by name, loaded once at start
INFO_TEMPLATE = ""
CANDIDATE_TEMPLATES: dict[str, str] = {}  # <name>.candidates.tql, only with --client-cosine
THRESHOLDS: dict[str, float] = {}  # threshold literal of <name>.tql, only with --client-cosine
_CANDIDATES: dict[tuple[str, str], list] = {}  # (database, template) -> candidates, kept until restart
_CANDIDATES_LOCK = threading.Lock()


def fail(message: str):
    print("error: " + message, file=sys.stderr)
    raise SystemExit(1)


def load_templates() -> None:
    """Read <queries dir>/*.tql: embedding_info.tql plus one search template per other valid file name."""
    global INFO_TEMPLATE
    TEMPLATES.clear()
    CANDIDATE_TEMPLATES.clear()
    THRESHOLDS.clear()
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
            if config.CLIENT_COSINE:
                _load_client_template(root, stem, text)
        else:
            fail(f"template file name not allowed: {path.name}")
    if not INFO_TEMPLATE:
        fail(f"{root}/embedding_info.tql is missing")


def _load_client_template(root: Path, stem: str, text: str) -> None:
    """--client-cosine: the threshold lives only in <name>.tql (D-04); candidates come from <name>.candidates.tql."""
    found = THRESHOLD_RE.findall(text)
    if len(found) != 1:
        fail(f"template {stem}.tql: threshold literal must appear exactly once in cosine_similarity_search(..., $q, <threshold>), found {len(found)}")
    THRESHOLDS[stem] = float(found[0])
    cand = root / f"{stem}.candidates.tql"
    if not cand.is_file():
        fail(f"{cand.name} is missing (needed by --client-cosine for template {stem})")
    ctext = cand.read_text(encoding="utf-8")
    if "@K@" in ctext or "$q" in ctext:
        fail(f"{cand.name}: a candidates template must not contain @K@ or $q")
    CANDIDATE_TEMPLATES[stem] = ctext


def _query(database: str, tql: str, given_rows=None, options=None) -> dict:
    """POST /v1/query as a read transaction; errors carry only the HTTP status and TypeDB's error code."""
    body = {
        "databaseName": database, "transactionType": "read", "query": tql,
        "queryOptions": {"includeQueryStructure": False, **(options or {})},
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
        except (requests.RequestException, ValueError, UpstreamError):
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
            r = typedb_request("GET", f"/v1/databases/{quote(db, safe='')}/type-schema")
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


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def _load_candidates(database: str, template: str) -> list:
    """All candidates of (database, template), loaded once; no expiry - restart after a rebuild (D-07)."""
    with _CANDIDATES_LOCK:
        key = (database, template)
        if key in _CANDIDATES:
            return _CANDIDATES[key]
        docs = _query(database, CANDIDATE_TEMPLATES[template], None, {"answerCountLimit": 100000}).get("answers")
        if not isinstance(docs, list):
            raise UpstreamError("typedb request failed: bad response")
        out = []
        for d in docs:
            vec = d.get("vector") if isinstance(d, dict) else None
            if (not isinstance(d.get("id") if isinstance(d, dict) else None, str) or "score" in d
                    or not isinstance(vec, list) or len(vec) != config.EMBEDDING_DIMENSIONS
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in vec)):
                raise UpstreamError("typedb request failed: bad candidate")
            norm = math.sqrt(sum(map(operator.mul, vec, vec)))
            if norm > 0:
                out.append((d["id"], {k: v for k, v in d.items() if k != "vector"}, vec, norm))
        _CANDIDATES[key] = out
        return out


def _rank(vector: list, candidates: list, threshold: float, k: int) -> list:
    """Cosine in pure Python (no numpy); score >= threshold, sorted by (-score, id), cut at k."""
    q = [_f32(x) for x in vector]
    qn = math.sqrt(sum(map(operator.mul, q, q)))
    if qn == 0:
        raise UpstreamError("embedding request failed: bad vector")
    scored = [(sum(map(operator.mul, q, v)) / (qn * n), id_, doc) for id_, doc, v, n in candidates]
    hits = sorted((t for t in scored if t[0] >= threshold), key=lambda t: (-t[0], t[1]))[:k]
    return [{**doc, "score": s} for s, _, doc in hits]


def retrieve(database: str, template: str, text: str, k: int = 5) -> dict:
    """Embed text, run the named template with the vector bound to $q, return {template, model, dimension, results}."""
    validate(database, template, text, k)
    vector = embedding.check_vector(embedding.embed(text), config.EMBEDDING_DIMENSIONS)
    if config.CLIENT_COSINE:
        results = _rank(vector, _load_candidates(database, template), THRESHOLDS[template], k)
        return {"template": template, "model": config.EMBEDDING_MODEL, "dimension": config.EMBEDDING_DIMENSIONS, "results": results}
    # Trust boundary: caller text reaches only the embedding provider; TypeDB sees a checked int (@K@) and a givenRows vector.
    tql = TEMPLATES[template].replace("@K@", str(k))
    rows = [{"q": {"kind": "value", "valueType": f'vector({config.EMBEDDING_DIMENSIONS}, "float32")', "value": vector}}]
    answers = _query(database, tql, rows).get("answers")
    if not isinstance(answers, list):
        raise UpstreamError("typedb request failed: bad response")
    return {"template": template, "model": config.EMBEDDING_MODEL, "dimension": config.EMBEDDING_DIMENSIONS, "results": answers}
