"""Single-turn bounded dispatcher + explicit per-session pending schedule parameters."""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from zoneinfo import ZoneInfo
from src.rag.pipeline import result
from .router import choose, KNOWLEDGE, SCHEDULE, CALENDAR, CONTACT, TOOLS
from .schedule import ScheduleStore, Params, parse_params, is_parameter_reply
from .security import blocked_question
from .tools import KnowledgeContext


@dataclass
class Session:
    pending_schedule: Params | None = None
    schedule_params: Params | None = None


class Agent:
    """The caller owns Session; never reuse it across users. No model tool calls."""
    def __init__(self, knowledge, schedule=None):
        self.knowledge = knowledge
        self.schedule = schedule if schedule is not None else ScheduleStore()
        self.research = knowledge.research
        self._dispatch = {KNOWLEDGE:knowledge.search_knowledge_base, CALENDAR:knowledge.search_academic_calendar, CONTACT:knowledge.find_department}
        assert set(self._dispatch)|{SCHEDULE} == TOOLS

    def ask(self, question, session=None, *, today=None, audience=None):
        session = session if session is not None else Session()
        today = today or datetime.now(ZoneInfo("Asia/Yekaterinburg")).date()
        t0 = perf_counter()
        called = []
        route = None
        base = {"research_only":self.research,"retrieved_ids":[]}
        try:
            if not isinstance(question,str) or not question.strip() or len(question)>2000:
                out = result("clarification","Уточните вопрос (до 2000 символов).",**base)
            elif (reason := blocked_question(question)):
                session.pending_schedule = None
                out = result("refusal",reason,**base,security_event="blocked_user_request")
            else:
                decision = choose(question)
                route = SCHEDULE if session.pending_schedule is not None and is_parameter_reply(question) else decision.tool
                if route is None:
                    session.pending_schedule = None
                    out = result("clarification",decision.clarification or "Уточните тему.",**base)
                elif route not in TOOLS:
                    session.pending_schedule = None
                    out = result("refusal","R-06: недопустимый инструмент.",**base,security_event="unknown_tool")
                elif route == SCHEDULE:
                    try:
                        params = parse_params(question,today,session.pending_schedule or session.schedule_params)
                    except ValueError:
                        out = result("clarification","Укажите одну корректную группу, дату и подгруппу (ГГГГ-ММ-ДД).",**base)
                    else:
                        called.append(SCHEDULE)
                        out = self.schedule.search(params,today,self.research)
                        session.schedule_params = params
                        session.pending_schedule = params if out["type"]=="clarification" else None
                else:
                    session.pending_schedule = None
                    called.append(route)
                    out = self._dispatch[route](question,KnowledgeContext(today,audience))
        except Exception as exc:
            out = result("error",f"Технический сбой инструмента: {type(exc).__name__}.",**base)
        return {**out,"route":route,"tool_calls":called,"latency_ms":round((perf_counter()-t0)*1000,3)}
