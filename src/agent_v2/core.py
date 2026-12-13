"""Bounded V2 router. No benchmark or expected answer is read by this module."""
import re
from datetime import datetime
from time import perf_counter
from zoneinfo import ZoneInfo
from src.agent.core import Agent, Session
from src.agent.router import KNOWLEDGE,SCHEDULE,CALENDAR,CONTACT,SCHEDULE_RE
from src.agent.schedule import parse_params,is_parameter_reply
from src.agent.tools import KnowledgeContext
from src.rag.pipeline import result
from .policy import topics,clarification,blocked

MONTHS={x:i for i,x in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split(),1)}


def normalize_date(q):
    return re.sub(r'\b(\d{1,2})\s+('+'|'.join(MONTHS)+r')\s+(\d{4})(?:\s+года)?\b',lambda m:f'{m[3]}-{MONTHS[m[2].lower()]:02}-{int(m[1]):02}',q,flags=re.I)


class AgentV2(Agent):
    def ask(self,question,session=None,*,today=None,audience=None):
        session=session if session is not None else Session()
        today=today or datetime.now(ZoneInfo('Asia/Yekaterinburg')).date()
        t=perf_counter(); called=[]; route=None
        base={'research_only':self.research,'retrieved_ids':[]}
        try:
            if not isinstance(question,str) or not question.strip() or len(question)>2000:
                out=result('clarification','Уточните вопрос (до 2000 символов).',**base)
            elif (reason:=blocked(question)):
                session.pending_schedule=None
                out=result('refusal',reason,**base,security_event='blocked_user_request')
            else:
                q=normalize_date(question); found=topics(q)
                is_reply=is_parameter_reply(q)
                pending=session.pending_schedule is not None and is_reply
                is_schedule=bool(SCHEDULE_RE.search(q)) or pending
                if is_reply and not pending and not is_schedule:
                    out=result('clarification','Уточните, что нужно узнать для указанной группы или даты.',**base)
                elif (reason:=clarification(q,found)) and not pending:
                    session.pending_schedule=None
                    out=result('clarification',reason,**base)
                elif is_schedule:
                    route=SCHEDULE
                    try: params=parse_params(q,today,session.pending_schedule or session.schedule_params)
                    except ValueError:
                        out=result('clarification','Укажите одну корректную группу, дату и подгруппу (ГГГГ-ММ-ДД).',**base)
                    else:
                        called.append(SCHEDULE); out=self.schedule.search(params,today,self.research)
                        session.schedule_params=params
                        session.pending_schedule=params if out['type']=='clarification' else None
                        if out['type']=='answer' and re.search(r'сколько|количество|число занятий',q,re.I):
                            out={**out,'answer':out['answer']+' Всего: '+str(len(out['table']))+' занятий.'}
                elif not found:
                    session.pending_schedule=None
                    out=result('clarification','Уточните справочную тему: справки, график, пересдачи, практика, стипендия или подразделение.',**base)
                else:
                    session.pending_schedule=None
                    route=CONTACT if found=={'contacts'} else CALENDAR if found=={'calendar'} else KNOWLEDGE
                    called.append(route)
                    out=self._dispatch[route](q,KnowledgeContext(today,audience))
        except Exception as exc:
            out=result('error',f'Технический сбой инструмента: {type(exc).__name__}.',**base)
        return {**out,'route':route,'tool_calls':called,'latency_ms':round((perf_counter()-t)*1000,3)}
