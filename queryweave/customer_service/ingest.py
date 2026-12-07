"""把业务文档接入知识库（RAG）。

用法::

    .venv/bin/python -m nanobot.customer_service.ingest docs/售后政策.md docs/更多文档/

文档按段落切块，本地嵌入（向量）+ 全文索引（tsvector）双路写入
``cs_kb_chunks``，与内置政策同权参与检索的 RRF 融合 —— agent 调
``search_knowledge`` 时即"读过"这些业务文档，回答因此有据可依。

重复导入是安全的：同一文档按 doc_id 覆盖更新，不产生重复 chunk。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, text

from .db import init_schema, session_scope
from .embedding import embed, search_text
from .models import KnowledgeChunk, Policy


def _split(content: str, size: int = 160) -> list[str]:
    """段落优先切块；超长段落按句再切，保证向量召回的粒度。"""
    chunks: list[str] = []
    paragraphs = [
        p.strip() for p in content.replace("\r\n", "\n").split("\n\n") if p.strip()
    ]
    for paragraph in paragraphs:
        # 去掉 markdown 行首标记，正文合成一段
        body = " ".join(
            line.strip().lstrip("#").strip()
            for line in paragraph.splitlines()
            if line.strip() and not line.strip().startswith("```")
        ).strip()
        if not body:
            continue
        if len(body) <= size:
            chunks.append(body)
            continue
        sentences = [s.strip() for s in body.split("。") if s.strip()]
        buffer = ""
        for sentence in sentences:
            candidate = f"{buffer}{sentence}。" if buffer else f"{sentence}。"
            if len(candidate) > size and buffer:
                chunks.append(buffer)
                buffer = f"{sentence}。"
            else:
                buffer = candidate
        if buffer:
            chunks.append(buffer)
    return chunks


def ingest_document(path: str | Path, *, category: str = "biz") -> dict[str, Any]:
    """导入一个文档；返回导入摘要（doc_id / chunk 数）。"""
    file = Path(path)
    raw = file.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return {"doc": str(file), "skipped": "empty"}
    title = lines[0].lstrip("#").strip() or file.stem
    doc_id = f"DOC-{file.stem.upper()}"

    chunks = _split(raw)
    if not chunks:
        return {"doc": str(file), "skipped": "no content"}

    init_schema()
    with session_scope() as session:
        session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.doc_id == doc_id))
        existing = session.scalar(select(Policy).where(Policy.doc_id == doc_id))
        if existing is None:
            session.add(Policy(
                doc_id=doc_id, category=category, title=title,
                content=raw[:16000], source=str(file),
            ))
        else:
            existing.title = title
            existing.category = category
            existing.content = raw[:16000]
            existing.source = str(file)
        for index, chunk in enumerate(chunks):
            payload = f"{title}。{chunk}"
            session.add(KnowledgeChunk(
                doc_id=doc_id,
                chunk_index=index,
                content=chunk,
                category=category,
                embedding=embed(payload),
                tsv=text("to_tsvector('simple', :t)").bindparams(t=search_text(payload)),
            ))
    return {"doc": str(file), "doc_id": doc_id, "title": title, "chunks": len(chunks)}


def ingest_paths(paths: list[str | Path], *, category: str = "biz") -> list[dict[str, Any]]:
    """导入文件或目录（目录取其中 *.md / *.txt）。"""
    results: list[dict[str, Any]] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            for file in sorted([*path.glob("*.md"), *path.glob("*.txt")]):
                results.append(ingest_document(file, category=category))
        elif path.exists():
            results.append(ingest_document(path, category=category))
        else:
            results.append({"doc": str(path), "error": "not found"})
    return results


if __name__ == "__main__":
    arguments = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if not arguments:
        print("usage: python -m nanobot.customer_service.ingest <doc.md | dir> ...")
        raise SystemExit(1)
    print(json.dumps(ingest_paths(arguments), ensure_ascii=False, indent=2))
