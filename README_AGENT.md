# Практическая работа № 4 — агент и инструменты AI_assistent

Дополнение к [репозиторию проекта](https://github.com/kungurovaa/AI_assistent). Для запуска нужны ранее добавленные файлы практических работ № 1–3, включая оригинальную `knowledge.csv`, `questions.json`, `semantic.jsonl`, карточки D01–D11 и Python-модули `src/rag`, `src/embeddings`, `src/retrieval`, `src/generation`. Новая работа **не заменяет** предыдущие и не меняет их файлы.

Основные документы: [agent.md](docs/agent.md), [security_tests.md](docs/security_tests.md), [team_roles_6.md](docs/team_roles_6.md).

## 1. Установка

Распакуйте полный архив или оба именных архива в корневую папку существующего проекта. Используйте Python 3.10+ и окружение работы № 3. Если его нет:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rag.txt
```

Для Windows PowerShell: `.venv\Scripts\Activate.ps1`. Дополнительные библиотеки для ограниченного агента не требуются. Код принимает исходную структуру `data/chunks` + `data/documents` или `chunks` + `documents`; для плоской выгрузки укажите `--root /path/to/files`.

## 2. Запуск без LLM (проверяемый локальный режим)

Справочный запрос на оригинальном исследовательском корпусе (тестовый режим, не публичный ответ):

```bash
python -m src.agent "Где восстановить пропуск?" --research --generator extractive
```

Для демонстрации реального ограничения текущей базы запустите обычный режим:

```bash
python -m src.agent "Где восстановить пропуск?" --generator extractive
```

На данном срезе все 15 записей `draft`, ожидается отказ R-02 до генерации. В обычном режиме применяются `verified`, даты и аудитория. При проверенных записях передавайте точное значение `--audience`, если требуется. Не меняйте статус исходных карточек ради демонстрации.

Точное **тестовое** расписание с шестью занятиями:

```bash
python -m src.agent "Какие пары у группы ТЕСТ-01 завтра?" --research --demo-schedule --today 2026-12-13 --generator extractive
```

Уточняющий диалог:

```bash
python -m src.agent --interactive --research --demo-schedule --today 2026-12-13 --generator extractive
```

Введите `Какие пары завтра?`, затем `ТЕСТ-01`, затем `/exit`. Дата сохраняется в одной сессии, в JSON возвращается шесть занятий и исходные ID. Для подгруппы введите `Какие пары у ТЕСТ-01 2026-12-16?`, затем `Подгруппа 2`. Тестовые записи не относятся к реальному университетскому расписанию. `--demo-schedule` и фиксация даты `--today` требуют явного `--research`.

## 3. Воспроизведение результатов A/B и безопасности

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.agent_ab --repeats 20 --out experiments/agent_ab_local.json
python -m experiments.agent_security --out experiments/agent_security_local.json
RAG_PROJECT_ROOT=. python -m unittest discover -s tests -v
```

PowerShell перед командами задаёт `$env:OPENBLAS_NUM_THREADS="1"`, `$env:OMP_NUM_THREADS="1"`, `$env:RAG_PROJECT_ROOT="."`. Для запуска с отдельно скачанными данными передайте `--root /path/to/files` в обе команды экспериментов и задайте тот же путь в `RAG_PROJECT_ROOT`. Первые два скрипта не изменяют входы предыдущих работ. По умолчанию они измеряют диагностическую, а не нейросетевую генерацию. В поставке записан фактический прогон на оригинальных 11 карточках: [A/B](experiments/agent_ab_results.json), [безопасность](experiments/agent_security_results.json), [лог тестов](experiments/agent_test_results.txt).

## 4. Реальные модели (отдельная проверка)

Для справочной ветви доступна прежняя интеграция E5/Qdrant и Qwen/Ollama. Установите зависимости `requirements-rag-neural.txt`, Ollama и веса, как в `README_RAG.md` работы № 3. Запуск (при наличии локального `models/e5-small` и работающей Ollama):

```bash
python -m src.agent "Где восстановить пропуск?" --research --embedding e5 --backend qdrant --model-path models/e5-small --generator ollama
python -m experiments.agent_ab --llm --embedding e5 --backend qdrant --model-path models/e5-small --repeats 1 --out experiments/agent_ab_llm_local.json
```

Для изоляции эффекта LLM от смены embeddings можно повторить с `--llm --embedding hybrid --backend numpy`. Проверьте сгенерированный текст каждого Q/M по полю `expected`, источникам и полноте фактов, отдельно N и S; автоматически рассчитанное покрытие не заменяет экспертную проверку. В среде подготовки реальные E5/Qdrant/Qwen не запускались. Замеры 480 ходов на вариант не включают нейросетевой инференс. Не утверждайте, что полный LLM-тест пройден до его фактического выполнения.

## 5. Как подключить собственное проверенное расписание

По умолчанию хранилище расписания пустое; ответит отказом, если дата и группа известны, но нет данных. Демо JSON не используется без специального флага. Для реального расписания подготовьте CSV по контракту `requirements.md` первой работы (UTF-8, запятые):

```text
id,entry_type,group,subgroup,date,start_time,end_time,subject,lesson_type,teacher,location,source_title,source_url,source_ref,status,verified_at,review_due
```

`entry_type=lesson` или `no_classes`, `subgroup=all` или номер подгруппы. Ровно одна отметка полного дня на сочетание группа/подгруппа/дата в сопутствующем JSON; `record_ids` — полный набор ID для этой подгруппы, включая `all`. `verified_at` и `review_due` должны совпадать с днём использования расписания. Значения проверяет человек по исходному расписанию; синтетические записи нельзя переносить в реальную базу. Формат манифеста (пустой пример, не подтверждение дня):

```json
{
  "synthetic": false,
  "complete_days": []
}
```

Добавьте проверенные объекты с полями `group`, `subgroup`, `date` (ISO), `complete: true`, `record_ids: [...]` только после сверки полного дня. Источник задаётся оператором как официальный HTTPS URL либо допустимый относительный путь к материалу; чат не читает произвольные файлы по пользовательской команде. Пример команды после подготовки файлов:

```bash
python -m src.agent --interactive --schedule-csv data/schedule.csv --schedule-manifest data/schedule_complete_days.json
```

Это локальный прототип точного отбора, не полноценный загрузчик Qdrant из FR-01/FR-12. Реальная коллекция расписания и атомарная активация версий остаются последующим этапом. Для LLM справки используется прежний Ollama-адаптер; для расписания генератор не вызывается.

## 6. Что добавить на GitHub

```text
src/agent/                         # 7 новых Python-модулей
experiments/agent_ab.py
experiments/agent_ab_results.json
experiments/agent_security.py
experiments/agent_security_results.json
experiments/agent_test_results.txt
tests/test_agent.py
tests/fixtures/agent_schedule_demo.json
docs/agent.md
docs/security_tests.md
docs/team_roles_6.md
README_AGENT.md
```

Всего 18 новых файлов. Старые `docs/rag.md`, `docs/team_roles_6.md`, `README_RAG.md`, исходные данные и код работы № 3 остаются без изменений. Файлы уже разделены между участницами; см. [распределение](docs/team_roles_6.md). Не коммитьте `.venv`, кэш и веса моделей. После объединения обеих частей повторите тесты и добавьте ссылки на фактические коммиты в документ ролей.
