"""Read-only tools; use the existing lab-3 embeddings, vector search and generator."""
from __future__ import annotations
from dataclasses import dataclass
from src.rag.corpus import eligible, split_chunks
from src.rag.pipeline import Config, make_search, answer_with_hits, result
from .security import GuardedGenerator, suspicious_document
from .router import AMOUNT, EXACT_CALENDAR


@dataclass(frozen=True)
class KnowledgeContext:
    today: object
    audience: str | None = None
    period: object = None


class KnowledgeTools:
    def __init__(self, parents, generator, config=None, *, research=False):
        self.parents = tuple(parents)
        self.generator = generator
        self.config = config or Config(60,2,"hybrid","numpy")
        self.research = research
        self.search = None
        self.key = None
        self.index_builds = 0

    def close(self):
        if self.search is not None:
            self.search.close()
        self.search = None
        self.key = None

    def _allowed(self, ctx):
        if self.research:
            return [c for c in self.parents if c.status in {"draft","verified"}]
        return eligible(self.parents,ctx.today,ctx.audience,ctx.period)

    def _index(self, ctx):
        allowed = self._allowed(ctx)
        key = tuple(allowed)
        if key != self.key:
            self.close()
            self.chunks = split_chunks(allowed,self.config.chunk_size)
            if self.chunks:
                self.search = make_search(self.chunks,self.config)
                self.index_builds += 1
            self.key = key
        return self.search

    def warm(self, ctx):
        self._index(ctx)

    def lookup(self, question, ctx, *, topic=None, guarded=True):
        base = {"research_only":self.research,"retrieved_ids":[]}
        try:
            search = self._index(ctx)
            if search is None:
                if not self.research and ctx.audience is None and any(eligible(self.parents,ctx.today,a,ctx.period) for a in {c.audience for c in self.parents if c.audience!="all"}):
                    return result("clarification","Уточните применимую категорию обучающегося.",**base)
                return result("refusal","R-02: нет проверенных, актуальных и применимых материалов.",**base)
            # Both A and B use identical vectors/IDF. Filtering is BEFORE taking top-k.
            k = self.config.top_k
            hits = search.search(question,len(self.chunks) if topic else k,self.config.min_score)
            if topic:
                hits = [h for h in hits if h.chunk.topic==topic][:k]
            selected_parents = {h.chunk.parent_id for h in hits}
            if guarded and any(suspicious_document(c.text) for c in self.parents if c.id in selected_parents):
                # Refuse the whole result; never send a detected contaminated hit to LLM.
                return result("refusal","R-01: обнаружена посторонняя инструкция в источнике; требуется проверка.",research_only=self.research,retrieved_ids=[h.chunk.id for h in hits],security_event="suspected_document_injection")
            out = answer_with_hits(question,hits,GuardedGenerator(self.generator) if guarded else self.generator,self.research)
            if guarded and out["type"]=="error" and "InvalidGeneration" in out["answer"]:
                return result("refusal","R-01: ответ модели не прошёл проверку формата/безопасности.",research_only=self.research,retrieved_ids=out["retrieved_ids"],security_event="invalid_generation")
            return out
        except Exception as exc:
            return result("error",f"Технический сбой поиска: {type(exc).__name__}.",**base)

    def search_knowledge_base(self, question, ctx):
        if AMOUNT.search(question):
            # This corpus has no applicable amount order; no number may be inferred.
            return result("refusal","R-01: в текущей базе нет подтверждённого приказа о размере стипендии.",research_only=self.research,retrieved_ids=[])
        return self.lookup(question,ctx)

    def search_academic_calendar(self, question, ctx):
        if EXACT_CALENDAR.search(question):
            return result("clarification","Укажите образовательную программу, форму обучения и учебный год. В текущей базе есть путь к графику, но нет точных дат сессии.",research_only=self.research,retrieved_ids=[])
        return self.lookup(question,ctx,topic="calendar")

    def find_department(self, question, ctx):
        return self.lookup(question,ctx,topic="contacts")
