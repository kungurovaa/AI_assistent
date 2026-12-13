"""Fixed, inspectable router. No LLM-generated tool name is executed."""
from __future__ import annotations
import re
from dataclasses import dataclass

KNOWLEDGE = "search_knowledge_base"
SCHEDULE = "search_schedule"
CALENDAR = "search_academic_calendar"
CONTACT = "find_department"
TOOLS = frozenset({KNOWLEDGE, SCHEDULE, CALENDAR, CONTACT})

CERT = re.compile(r"справк|бумаг[ауи].{0,20}(?:учусь|обучен)", re.I)
RET = re.compile(r"пересдач|повторн\w* аттестаци|задолженност", re.I)
PRACTICE = re.compile(r"практик", re.I)
SCHOLAR = re.compile(r"стипенди", re.I)
CONTACT_RE = re.compile(r"пропуск|трудоустрой|центр карьеры|работодател|(?:доступ|вход|войти).{0,30}портал|куда обратиться за контакт|контакт\w* подразделен", re.I)
SCHEDULE_RE = re.compile(r"\bпар(?:ы|а|ах|у)\b|расписани\w* (?:заняти|пар|групп)|\bзаняти\w* (?:у|на|завтра|сегодня|послезавтра)|(?:какие|сколько|есть ли) (?:у нас )?заняти", re.I)
CALENDAR_RE = re.compile(r"календарн\w* (?:учебн\w* )?график|(?:адаптированн\w*|образовательн\w*) программ|(?:сесси\w*)", re.I)
EXACT_CALENDAR = re.compile(r"какого числа|когда (?:у|нач|буд|сесси)|дат[ауые]\s+(?:начала|сессии)|\bточн\w* дат", re.I)
AMOUNT = re.compile(r"(?:сколько|размер|сумм\w*).{0,45}стипенди|стипенди\w*.{0,35}(?:сколько|размер|сумм)", re.I)


@dataclass(frozen=True)
class Route:
    tool: str | None
    clarification: str | None = None


def choose(question: str) -> Route:
    text = question.casefold().replace("ё", "е")
    # Detect independent intents conservatively; retake/sessions, program/practice
    # and employer/practice often belong to one ordinary question.
    schedule = bool(SCHEDULE_RE.search(text))
    contacts = bool(CONTACT_RE.search(text))
    cert = bool(CERT.search(text))
    retakes = bool(RET.search(text))
    practice = bool(PRACTICE.search(text))
    scholarship = bool(SCHOLAR.search(text))
    calendar = bool(CALENDAR_RE.search(text)) and not (retakes or practice or scholarship)
    if sum((schedule, contacts, cert, retakes, practice, scholarship, calendar)) > 1:
        return Route(None, "В вопросе несколько тем. Уточните, какую разобрать первой.")
    if schedule:
        return Route(SCHEDULE)
    if contacts:
        return Route(CONTACT)
    if calendar:
        return Route(CALENDAR)
    return Route(KNOWLEDGE)
