import os
import re

import requests

import config
from common import UpstreamError

OPENAI_URL = "https://api.openai.com/v1/embeddings"
F32_MAX = 3.4028234663852886e38
_CODE_RE = re.compile(r"[A-Za-z0-9_]{1,40}")


def check_vector(vec, dimension: int) -> list[float]:
    """Require exactly `dimension` finite float32-range numbers (bool excluded; NaN fails the comparison)."""
    ok = (
        isinstance(vec, list) and len(vec) == dimension
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) <= F32_MAX for x in vec)
    )
    if not ok:
        raise UpstreamError("embedding request failed: bad vector") from None
    return vec


def embed(text: str) -> list[float]:
    """Embed text with OpenAI. Errors never carry the provider message (it may hold key fragments). No retries."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise UpstreamError("embedding request failed: no api key")
    try:
        r = requests.post(
            OPENAI_URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": config.EMBEDDING_MODEL, "input": text, "dimensions": config.EMBEDDING_DIMENSIONS},
            timeout=(5, 30),
        )
    except requests.RequestException:
        raise UpstreamError("embedding request failed: no connection") from None
    if r.status_code >= 400:
        code = ""
        try:
            err = r.json().get("error") or {}
            raw = err.get("code") or err.get("type")
            if isinstance(raw, str) and _CODE_RE.fullmatch(raw):
                code = " " + raw
        except (ValueError, AttributeError):
            pass
        raise UpstreamError(f"embedding request failed: HTTP {r.status_code}{code}") from None
    try:
        return r.json()["data"][0]["embedding"]  # retrieve() runs check_vector on it
    except (ValueError, KeyError, IndexError, TypeError):
        raise UpstreamError("embedding request failed: bad response") from None
