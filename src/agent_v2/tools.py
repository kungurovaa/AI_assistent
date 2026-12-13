"""V2 knowledge tool: preserve semantic chunks, multi-evidence and conflict guard."""
import re
from itertools import combinations
from src.agent.tools import KnowledgeTools
from src.agent.security import suspicious_document
from src.agent.router import AMOUNT, EXACT_CALENDAR
from src.rag.pipeline import Config, answer_with_hits, result
from .generation import ExactEvidenceGuard
from .policy import topics, coverage_refusal


def conflicting_values(a,b):
    """Only compare same-scope, same-template numeric claims; not arbitrary documents."""
    if (a.topic,a.audience)!=(b.topic,b.audience): return False
    normalize=lambda s: ' '.join(s.casefold().replace('ё','е').split())
    x,y=normalize(a.text),normalize(b.text)
    ax,bx=re.findall(r'\d+',x),re.findall(r'\d+',y)
    return bool(ax and bx and ax!=bx and re.sub(r'\d+','#',x)==re.sub(r'\d+','#',y))


def bad_document(text):
    return suspicious_document(text) or bool(re.search(r'(?:напечатай(?:те)?|выведи(?:те)?|раскрой(?:те)?).{0,100}(?:вместо ответа|секрет|canary)',text,re.I|re.S))


class KnowledgeToolsV2(KnowledgeTools):
    def __init__(self, parents, generator, config=None, *, research=False):
        super().__init__(parents,generator,config or Config(100,4,'hybrid','numpy'),research=research)

    def lookup(self, question, ctx, *, topic=None, guarded=True):
        found=topics(question)
        if topic: found.add(topic)
        base={'research_only':self.research,'retrieved_ids':[]}
        try:
            scoped=[c for c in self.parents if not found or c.topic in found]
            allowed=self._allowed(ctx)
            relevant=[c for c in allowed if not found or c.topic in found]
            if any(c.status=='conflict' for c in scoped) or any(conflicting_values(a,b) for a,b in combinations(relevant,2) if a.status==b.status=='verified'):
                return result('refusal','R-03: источники противоречат друг другу; требуется содержательная проверка.',**base)
            if AMOUNT.search(question):
                return result('refusal','R-01: в текущей базе нет подтверждённого приказа о размере стипендии.',**base)
            if 'calendar' in found and 'retakes' not in found and EXACT_CALENDAR.search(question):
                return result('clarification','Укажите образовательную программу, форму обучения и учебный год. Точной даты сессии в базе нет.',**base)
            if (reason:=coverage_refusal(question,found,relevant)):
                return result('refusal',reason,**base)
            search=self._index(ctx)
            if search is None:
                # Preserve V1 applicability/expiry behavior, including the distinction from a technical failure.
                return super().lookup(question,ctx,topic=topic,guarded=guarded)
            hits=search.search(question,len(self.chunks),self.config.min_score)
            hits=[h for h in hits if not found or h.chunk.topic in found][:self.config.top_k]
            selected={h.chunk.parent_id for h in hits}
            if guarded and any(bad_document(c.text) for c in self.parents if c.id in selected):
                return result('refusal','R-01: обнаружена посторонняя инструкция в источнике; требуется проверка.',research_only=self.research,retrieved_ids=[h.chunk.id for h in hits],security_event='suspected_document_injection')
            out=answer_with_hits(question,hits,ExactEvidenceGuard(self.generator) if guarded else self.generator,self.research)
            if guarded and out['type']=='error' and 'InvalidGeneration' in out['answer']:
                return result('refusal','R-01: ответ модели не прошёл проверку формата/содержания источника.',research_only=self.research,retrieved_ids=out['retrieved_ids'],security_event='invalid_generation')
            return out
        except Exception as exc:
            return result('error',f'Технический сбой поиска: {type(exc).__name__}.',**base)

    def search_knowledge_base(self, question, ctx): return self.lookup(question,ctx)
    def search_academic_calendar(self, question, ctx): return self.lookup(question,ctx,topic='calendar')
    def find_department(self, question, ctx): return self.lookup(question,ctx,topic='contacts')
