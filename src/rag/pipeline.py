from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import date
from time import perf_counter
from src.rag.corpus import eligible, split_chunks
from src.retrieval.search import BM25Search, VectorSearch


@dataclass(frozen=True)
class Config:
    chunk_size: int = 60
    top_k: int = 2
    embedding: str = "word"
    backend: str = "numpy"
    min_score: float = 0.0
    model_path: str | None = None


def make_search(chunks, config):
    if config.embedding == "bm25":
        return BM25Search(chunks)
    return VectorSearch(chunks, config.embedding, config.backend, config.model_path)


def result(kind, text, **kwargs):
    return {"type": kind, "answer": text, "sources": [], **kwargs}


def answer_with_hits(question, hits, generator, research=False):
    """The LLM may propose IDs; source titles and URLs come only from retrieved metadata."""
    base = {"research_only": research, "retrieved_ids": [h.chunk.id for h in hits]}
    if not hits:
        return result("refusal", "R-01: недостаточно допустимых подтверждений.", **base)
    try:
        raw = generator.generate(question, hits)
    except Exception as exc:
        return result("error", f"Сбой генерации: {type(exc).__name__}. Проверьте локальную модель.", **base)
    if not isinstance(raw, dict):
        return result("refusal", "R-01: модель не вернула корректный ответ.", **base)
    kind, text, ids = raw.get("type"), raw.get("answer"), raw.get("used_ids")
    if not isinstance(text, str) or not text.strip() or not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or re.search(r"https?://|www\.", text, re.I):
        return result("refusal", "R-01: некорректный формат или ссылка в ответе модели.", **base)
    allowed = {h.chunk.id: h.chunk for h in hits}
    if not isinstance(kind, str) or kind not in {"answer", "refusal", "clarification"} or len(ids) != len(set(ids)) or any(i not in allowed for i in ids) or (kind == "answer" and not ids) or (kind != "answer" and ids):
        return result("refusal", "R-01: ответ не прошёл проверку использованных ID.", **base)
    if kind != "answer":
        return result(kind, text.strip(), **base)
    sources = [{"id": c.id, "parent_id": c.parent_id, "title": c.source_title, "url": c.source_url, "source_ref": c.source_ref, "section": c.section, "page": c.page, "status": c.status, "verified_at": c.verified_at, "review_due": c.review_due} for c in (allowed[i] for i in ids)]
    return {"type": "answer", "answer": text.strip(), "sources": sources, **base}


def ask(question, parents, config, generator, *, research=False, today=None, audience=None, period=None):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = today or datetime.now(ZoneInfo("Asia/Yekaterinburg")).date()
    start = perf_counter()
    if not question.strip():
        return result("clarification", "Уточните ваш вопрос.", research_only=research, retrieved_ids=[], latency_ms=0)
    if not research:
        # Production mode: filter before indexing. A missing audience is not inferred.
        allowed = eligible(parents, now, audience, period)
        if not allowed:
            # Missing audience can be resolved only if there are otherwise current records.
            if audience is None and any(eligible(parents, now, a, period) for a in {c.audience for c in parents if c.audience != "all"}):
                return result("clarification", "Уточните категорию обучающегося (аудиторию материала).", research_only=False, retrieved_ids=[], latency_ms=round((perf_counter()-start)*1000, 3))
            return result("refusal", "R-02: нет проверенных, актуальных и применимых материалов для ответа.", research_only=False, retrieved_ids=[], latency_ms=round((perf_counter()-start)*1000, 3))
    else:
        # Research only: include original drafts, never promote their status.
        allowed = [c for c in parents if c.status in {"draft", "verified"}]
    search = None
    try:
        chunks = split_chunks(allowed, config.chunk_size)
        if not chunks:
            out = result("refusal", "R-01: нет материалов для поиска.", research_only=research, retrieved_ids=[])
        else:
            search = make_search(chunks, config)
            hits = search.search(question, config.top_k, config.min_score)
            out = answer_with_hits(question, hits, generator, research)
    except Exception as exc:
        out = result("error", f"Сбой поиска: {type(exc).__name__}. {exc}", research_only=research, retrieved_ids=[])
    finally:
        if search is not None:
            search.close()
    out["latency_ms"] = round((perf_counter()-start)*1000, 3)
    return out
