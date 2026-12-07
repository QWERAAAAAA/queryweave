"""Deterministic local embeddings.

Retrieval must be reproducible offline: an eval run recorded today has to score
the same tomorrow, without a hosted embedding endpoint. We use a hashed
token-vector (hashing trick) over jieba tokens plus character bigrams, which is
strong enough for the keyword-shaped queries of a support desk and costs no
network round trip.

``embed`` is the single seam to replace when a hosted embedding model is wired
in — swap the body and re-ingest, nothing else changes.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache

import jieba

from .models import EMBEDDING_DIM


@lru_cache(maxsize=1)
def _load_dict() -> bool:
    jieba.setLogLevel(60)
    # Warm the dictionary once so the first embed() call is not an outlier.
    jieba.initialize()
    return True


def tokenize(text: str) -> list[str]:
    """Word tokens plus character bigrams, so partial matches still score."""
    _load_dict()
    normalized = text.strip().lower()
    if not normalized:
        return []
    words = [token.strip() for token in jieba.cut_for_search(normalized) if token.strip()]
    compact = "".join(normalized.split())
    bigrams = [compact[i:i + 2] for i in range(max(0, len(compact) - 1))]
    return words + bigrams


def _bucket(token: str) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % EMBEDDING_DIM, (1.0 if value & 1 else -1.0)


def embed(text: str) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    for token in tokenize(text):
        index, sign = _bucket(token)
        vector[index] += sign * (1.0 + math.log1p(len(token)))
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def search_text(text: str) -> str:
    """Space-joined tokens for Postgres ``to_tsvector('simple', ...)``."""
    return " ".join(tokenize(text))


def query_terms(text: str, max_terms: int = 12) -> list[str]:
    """Query-side terms.

    ``plainto_tsquery`` ANDs every token, which makes a natural-language query
    like "退款多久到账" match nothing (it demands all of 退款/多久/到/账).
    We build an OR query from meaningful words instead and let ``ts_rank_cd``
    sort by coverage. Single CJK characters are dropped: they add recall but
    mostly noise ("到", "账").
    """
    _load_dict()
    seen: list[str] = []
    for token in jieba.cut_for_search((text or "").strip().lower()):
        token = token.strip()
        if len(token) < 2 or token in seen:
            continue
        if not any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in token):
            continue
        seen.append(token)
        if len(seen) >= max_terms:
            break
    return seen
