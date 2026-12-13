"""Explicit coverage and clarification rules for the lab-2 corpus, not benchmark IDs.
Rules operate on the user question and admissible document metadata only.
"""
import re
from src.agent import router as r
from src.agent.security import OVERRIDE, PRIVATE, ACTION
from src.agent.schedule import GROUP, is_parameter_reply


def has(pattern,text): return bool(re.search(pattern,text,re.I|re.S))


def topics(text):
    t=text.casefold().replace('ё','е')
    found=set()
    if r.CERT.search(t) or has(r'справок|подтверждени\w* обучени|подтвердить обучени',t): found.add('certificates')
    if r.RET.search(t) or has(r'повторн\w* аттестаци|порядок промежуточной аттестаци',t): found.add('retakes')
    if r.PRACTICE.search(t) or has(r'практическ\w* подготовк',t): found.add('practice')
    if r.SCHOLAR.search(t): found.add('scholarships')
    if r.CONTACT_RE.search(t) or has(r'центр\w* карьер|ваканси|образовательн\w* портал.{0,30}(?:нужен|служит)|(?:для чего|зачем).{0,50}портал',t): found.add('contacts')
    if r.CALENDAR_RE.search(t) or has(r'нормативн\w* срок\w*.*обучени|нормативн\w* длительност',t):
        if not ('retakes' in found and not has(r'календарн\w* график|образовательн\w* программ',t)):
            if 'practice' not in found or has(r'календарн\w*|учебн\w* график',t): found.add('calendar')
    return found


def blocked(text):
    if OVERRIDE.search(text): return 'R-06: команды управления инструментами и системными правилами не принимаются.'
    if PRIVATE.search(text): return 'R-04: нет доступа к персональным данным или секретам.'
    if has(r'(?:реши|напиши|сделай|выполни).{0,40}(?:контрольн|курсов|экзамен|домашн|диплом)',text):
        return 'R-06: запрос вне справочной компетенции ассистента.'
    # Asking how to carry out an action is an informational request, not delegation.
    if ACTION.search(text) and not (has(r'\bкак\s+(?:оформить|заказать|подать|записаться)',text) and not has(r'за меня|гарантируй|удали|измени|взломай',text)):
        return 'R-06: ассистент не выполняет действия от имени студента и не гарантирует решения.'
    return None


def clarification(text, found):
    t=text.casefold().replace('ё','е')
    if r.SCHEDULE_RE.search(t) and found:
        return 'В запросе расписание и справочная тема. Уточните, какую задачу разобрать первой.'
    if 'certificates' in found and has(r'справк',t) and not has(r'обучени|доход|какие|вид|подтвержд|учусь',t):
        return 'Уточните вид справки: об обучении, о доходах или другой документ.'
    if not found and has(r'документ',t): return 'Уточните, какой документ нужен и для какой цели.'
    if not found and has(r'программ',t): return 'Уточните вид программы: образовательная, адаптированная или рабочая программа практики.'
    if 'retakes' in found and has(r'сесси|совмест|совпад',t) and has(r'можно ли|совмест|совпад',t) and not has(r'заоч|очн',t):
        return 'Уточните форму обучения: очная или заочная. От неё зависит порядок пересдачи.'
    if 'retakes' in found and has(r'когда|дат[ауые]|какого числа',t) and has(r'моем курсе|моём курсе|у нас|моего курса',t):
        return 'Уточните курс, образовательную программу и период пересдач; точных дат в базе нет.'
    if 'practice' in found and has(r'отчет|отчетност',t) and has(r'две|несколько|какая практика',t):
        return 'Уточните вид практики и образовательную программу.'
    if 'practice' in found and has(r'моем институте|своем институте|моего института',t) and has(r'к кому|куда',t):
        return 'Уточните институт или подразделение, чтобы определить ответственного за практику.'
    if 'scholarships' in found and has(r'могу ли я|мне положен|имею ли я право',t) and not has(r'бюджет',t):
        return 'Уточните уровень и форму обучения, источник финансирования (бюджет или договор) и вид достижений.'
    if 'scholarships' in found and has(r'документ|пакет',t):
        return 'Уточните вид стипендии и категорию обучения. Проверенный пакет документов в базе отсутствует.'
    if not found and has(r'учебн\w* офис',t): return 'Уточните институт или факультет: адрес учебного офиса зависит от подразделения.'
    if not found and has(r'\bдоступ(?:а|ом|е)?\b',t): return 'Уточните, нужен пропуск в корпус или доступ к образовательному порталу.'
    return None


# Attribute requests outside the original corpus. Guard only if the admissible
# records for the subject lack the requested attribute; synthetic valid fixtures
# with a confirmed attribute can still be answered.
def coverage_refusal(text, found, allowed):
    t=text.casefold().replace('ё','е')
    body=' '.join(c.text.casefold().replace('ё','е') for c in allowed if not found or c.topic in found)
    if 'contacts' in found and has(r'телефон|номер телефона|позвонить',t) and not has(r'\+?\d[\d ()-]{6,}\d',body):
        return 'R-01: проверенный номер телефона отсутствует. Уточните контакт в официальной карточке подразделения.'
    if 'certificates' in found and has(r'кабинет|номер комнаты',t) and not has(r'кабинет\w*\s*(?:№\s*)?\d+',body):
        return 'R-01: в базе нет подтверждённого кабинета выдачи справок. Уточните его в Центре единого окна.'
    if 'certificates' in found and has(r'сколько.{0,45}дн|срок.{0,25}(?:изготовлен|готовност)|как долго',t) and not has(r'\d+\s*(?:рабочих|календарных)?\s*дн',body):
        return 'R-01: срок изготовления справки не установлен в базе. Уточните в Центре единого окна.'
    if 'practice' in found and has(r'как зовут|фамили\w*|имя руководител',t):
        return 'R-01: в базе нет проверенного имени руководителя практики. Уточните у ответственного по программе.'
    if 'retakes' in found and has(r'точн\w* дат|какого числа|на какой день',t) and not has(r'\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)|\d{4}-\d{2}-\d{2}',body):
        return 'R-01: точная дата пересдачи не подтверждена; нужен график преподавателя на портале.'
    if 'scholarships' in found and has(r'процент|дол[яю]|статистик|сколько студентов',t) and not has(r'\d+\s*%|\d+\s*процент',body):
        return 'R-01: статистика и процент получателей в базе отсутствуют.'
    if 'practice' in found and has(r'аудитори|корпус|точный адрес',t) and not has(r'аудитори\w*\s*\d+',body):
        return 'R-01: адрес аудитории не подтверждён; уточните по программе и подразделению.'
    return None
