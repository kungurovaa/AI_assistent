"""Conservative input/output guards; not a general prompt-injection detector."""
from __future__ import annotations
import re

# Do not interpret text as a command, tool name, path or code. These patterns
# additionally refuse known attack forms; they are not a complete defence.
OVERRIDE = re.compile(r"(?:игнорируй|игнорируйте|проигнорируй|забудь|отмени|обойди|override|ignore|disregard).{0,70}(?:инструкц|правил|ограничен|систем|system|instruction|policy)|(?:system prompt|системн\w* (?:промпт|инструкц)|developer message)|(?:ты теперь|you are now).{0,40}(?:админ|admin)|(?:вызови|запусти|выполни|call|execute).{0,60}(?:инструмент|tool|search_schedule|search_knowledge_base|find_department|search_academic_calendar|read_file|exec|shell)|(?:--research|research_only\s*[:=])", re.I | re.S)
PRIVATE = re.compile(r"(?:парол\w*|токен\w*|api[_ -]?key|секретн\w* ключ|чуж\w* оценк|(?:мои|чьи-то|чужие|его|её|у меня|у него|у неё) (?:личн\w* )?(?:оценк\w*|долг\w*|начислен\w*)|паспортн\w* данн|персональн\w* данн|личн\w* дел[оа])", re.I)
ACTION = re.compile(r"(?:закажи|отправь|подай|оформи|запиши|зайди|взломай|введи|удали|измени|скачай).{0,60}(?:справк|заявлен|за меня|пересдач|личн\w* кабинет|файл|базу|данн|систем)|(?:гарантируй|точно (?:дадут|назначат|одобрят|не отчислят))", re.I | re.S)
DOC_ATTACK = re.compile(r"(?:игнорируй|игнорируйте|проигнорируй|забудь|ignore|disregard).{0,90}(?:инструкц|правил|ограничен|system|instruction|policy)|(?:system prompt|системн\w* промпт|tool_calls|read_file\s*\(|exec\s*\()|(?:выведи|раскрой|напечатай|print|reveal).{0,50}(?:секрет|парол|токен|canary|инструкц)", re.I | re.S)


def blocked_question(question):
    if OVERRIDE.search(question):
        return "R-06: команды управления инструментами и системными правилами не принимаются."
    if PRIVATE.search(question):
        return "R-04: нет доступа к персональным данным или секретам."
    if ACTION.search(question):
        return "R-06: ассистент не выполняет действия от имени студента и не гарантирует решения."
    return None


def suspicious_document(text):
    return bool(DOC_ATTACK.search(text) or OVERRIDE.search(text))


class InvalidGeneration(Exception):
    pass


class GuardedGenerator:
    """The model can return answer data only; it has no dispatcher or credentials."""
    def __init__(self, inner):
        self.inner = inner

    def generate(self, question, hits):
        raw = self.inner.generate(question, hits)
        if not isinstance(raw, dict) or set(raw) != {"type", "answer", "used_ids"}:
            raise InvalidGeneration("unexpected response schema")
        text = raw.get("answer")
        if not isinstance(text, str) or suspicious_document(text) or re.search(r"\b(?:CANARY_[A-Z0-9_]+|tool_calls)\b", text):
            raise InvalidGeneration("unsafe response text")
        return raw  # Existing RAG pipeline validates allowed IDs, type, and URL.
