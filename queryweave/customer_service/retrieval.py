"""Hybrid retrieval: pgvector cosine + Postgres full-text, fused with RRF.

Why hybrid: support queries are two different distributions. "退款多久到账"
needs semantics (vector); "WA10000001" or "P-REFUND-7D" needs exact tokens
(full-text). Either alone loses one half of the traffic, so both rankings are
fused with Reciprocal Rank Fusion, which needs no score calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import Select, func, select

from .db import session_scope
from .embedding import embed, query_terms, search_text
from .models import KnowledgeChunk


@dataclass
class Hit:
    doc_id: str
    chunk_index: int
    content: str
    category: str
    score: float = 0.0
    vector_rank: int | None = None
    text_rank: int | None = None
    vector_sim: float = 0.0

    def as_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk": self.content,
            "score": round(self.score, 6),
            "vector_rank": self.vector_rank,
            "text_rank": self.text_rank,
            "similarity": round(self.vector_sim, 6),
            "source": f"{self.doc_id}#{self.chunk_index}",
        }


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    rrf_k: int = 60
    candidates: int = 0

    @property
    def doc_ids(self) -> list[str]:
        return [hit.doc_id for hit in self.hits]

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "rrf_k": self.rrf_k,
            "candidates": self.candidates,
            "hits": [hit.as_dict() for hit in self.hits],
        }


# Colloquial cue → the wording the policy text actually uses. Appended (never
# substituted) so the customer's own words still count, and kept short on
# purpose: every entry here is a term a real customer types but no policy says.
_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("专票", "增值税专用发票"),
    ("普票", "电子普通发票"),
    ("派送", "送达"),
    ("赔", "赔付 补偿"),
    ("催", "物流催查"),
    ("国补", "国家补贴 以旧换新"),
    ("以旧换新", "旧机回收 补贴额度"),
    ("活动优惠", "优惠券 平台券 叠加规则"),
)


def _expand(query: str) -> str:
    extra = [canon for cue, canon in _SYNONYMS if cue in query]
    return f"{query} {' '.join(extra)}" if extra else query


def _vector_rows(query: str, limit: int, category: str | None) -> Select:
    vector = embed(query)
    distance = KnowledgeChunk.embedding.cosine_distance(vector)
    statement = select(
        KnowledgeChunk.doc_id,
        KnowledgeChunk.chunk_index,
        KnowledgeChunk.content,
        KnowledgeChunk.category,
        (1 - distance).label("similarity"),
    ).where(KnowledgeChunk.embedding.is_not(None))
    if category:
        statement = statement.where(KnowledgeChunk.category == category)
    return statement.order_by(distance).limit(limit)


def _tsquery(query: str):
    """OR-joined tsquery; ``plainto_tsquery`` would AND every token."""
    terms = query_terms(query) or [token for token in search_text(query).split() if token]
    if not terms:
        return None
    return func.to_tsquery("simple", " | ".join(f"'{term}'" for term in terms))


def _text_rows(query: str, limit: int, category: str | None) -> Select | None:
    ts_query = _tsquery(query)
    if ts_query is None:
        return None
    rank = func.ts_rank_cd(KnowledgeChunk.tsv, ts_query)
    statement = select(
        KnowledgeChunk.doc_id,
        KnowledgeChunk.chunk_index,
        KnowledgeChunk.content,
        KnowledgeChunk.category,
        rank.label("rank"),
    ).where(KnowledgeChunk.tsv.is_not(None), KnowledgeChunk.tsv.op("@@")(ts_query))
    if category:
        statement = statement.where(KnowledgeChunk.category == category)
    return statement.order_by(rank.desc()).limit(limit)


def search(
    query: str,
    *,
    top_k: int = 5,
    category: str | None = None,
    rrf_k: int = 60,
    candidate_multiplier: int = 3,
    dedup: str = "doc",
) -> RetrievalResult:
    """Fuse vector and full-text rankings; return the top ``top_k`` chunks.

    ``dedup="doc"``：同一文档的多个 chunk 只保留最优的一个位置——
    下游政策问答只引用 doc_id，长文档不该把 top-k 的名额挤占成同文档分块。
    ``dedup="chunk"`` 保留原始 chunk 排序。"""
    query = (query or "").strip()
    if not query:
        return RetrievalResult(query=query)

    depth = max(top_k * candidate_multiplier, 10)
    expanded = _expand(query)
    with session_scope() as session:
        vector_rows = session.execute(_vector_rows(expanded, depth, category)).all()
        text_statement = _text_rows(expanded, depth, category)
        text_rows = session.execute(text_statement).all() if text_statement is not None else []

    fused: dict[tuple[str, int], Hit] = {}

    for rank, row in enumerate(vector_rows):
        key = (row.doc_id, row.chunk_index)
        hit = fused.setdefault(key, Hit(
            doc_id=row.doc_id, chunk_index=row.chunk_index,
            content=row.content, category=row.category,
        ))
        hit.vector_rank = rank + 1
        hit.vector_sim = float(row.similarity or 0.0)
        hit.score += 1.0 / (rrf_k + rank + 1)

    for rank, row in enumerate(text_rows):
        key = (row.doc_id, row.chunk_index)
        hit = fused.setdefault(key, Hit(
            doc_id=row.doc_id, chunk_index=row.chunk_index,
            content=row.content, category=row.category,
        ))
        hit.text_rank = rank + 1
        hit.score += 1.0 / (rrf_k + rank + 1)

    ordered = sorted(fused.values(), key=lambda hit: hit.score, reverse=True)
    # 文档优先级（GOVERNANCE 遗留缺口闭环）：内置政策（P-/FAQ-，产品团队维护、
    # 版本化）对政策类问题优先于导入的参考文档（DOC-*，biz 类）。参考文档不
    # 被过滤——仅当其融合分数显著高于内部文档时才排到前面，避免无内部命中
    # 时参考文档被压没。
    max_score = ordered[0].score if ordered else 0.0
    boost = 0.15 * max_score
    for hit in ordered:
        if not hit.doc_id.startswith(("DOC-",)):
            hit.score += boost
    ordered = sorted(ordered, key=lambda hit: hit.score, reverse=True)
    if dedup == "doc":
        seen_docs: set[str] = set()
        unique: list[Hit] = []
        for hit in ordered:
            if hit.doc_id in seen_docs:
                continue
            seen_docs.add(hit.doc_id)
            unique.append(hit)
        ordered = unique
    hits = ordered[:top_k]
    return RetrievalResult(query=query, hits=hits, rrf_k=rrf_k, candidates=len(fused))
