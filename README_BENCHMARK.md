# Практическая работа № 5 — запуск benchmark

Это **дополнение** к `AI_assistent`, а не замена репозитория. Добавьте файлы с сохранением путей. Работы № 1–4, включая `data/`, `docs/`, `src/`, `experiments/` и `tests/`, должны остаться. Если `AI_USAGE.md` уже существует, **не заменять его**: добавьте раздел из приложенного одноимённого файла к прежнему журналу. Проверка существующего журнала не удалась, старые записи не воспроизводились.

## Содержимое

- `benchmark.json` — 100 сценариев, эталоны и источник для каждого.
- `benchmark_support/fixtures.json` — изолированные тестовые данные (не данные МГТУ).
- `benchmark_support/snapshot.json` — фиксированные хеши исходников и gold.
- `benchmark_support/run_benchmark.py` — автоматическая проверка и прогон агента.
- `benchmark_support/validation.json` — протокол проверки эталонов и источников.
- `benchmark_support/results.json`, `run_log.txt` — 100 фактических результатов и консольный журнал.
- `benchmark_support/review_log.json` — 100 записей для обязательной проверки участницами.
- `docs/benchmark.md`, `docs/benchmark_development.md`, `docs/team_roles_6.md`, `AI_USAGE.md` — документация, отчёт и распределение обязанностей.

## Установка и запуск

В корне объединённого репозитория `AI_assistent` (после загрузки файлов обеих участниц):

```bash
python -m pip install -r requirements-rag.txt
python benchmark_support/run_benchmark.py --validate-only
python benchmark_support/run_benchmark.py
```

Скрипт находит `data/chunks/knowledge.csv`, `data/documents/D01.json`–`D11.json`, `data/sources.csv`, `data/chunks/semantic.jsonl`, `data/chunks/questions.json`, `docs/requirements.md` и `docs/data_preparation.md`. Допускается передать каталог с плоской копией оригинальных данных через `--root` и отдельный каталог кода через `--project`.

```bash
python benchmark_support/run_benchmark.py --root . --project . --output benchmark_support/results_repeated.json --validation-output benchmark_support/validation_repeated.json
```

По умолчанию используется deterministic `ExtractiveGenerator` (не LLM), hybrid TF-IDF, NumPy, chunk=60 слов, top-k=2. Зафиксирована дата 13.12.2026, исследовательский режим явно отделён от strict. Код предыдущих работ не изменяется. Результат первой серии: 62 PASS, 38 FAIL; это формальная проверка, не экспертная точность. Программа сохраняет время, ответы и причины ошибок; повторные прогоны не должны перезаписывать первичный лог без необходимости. Неуспехи — ожидаемые данные исследования, а не ошибка запуска.

### Опциональная нейросетевая проверка

После локальной установки Ollama, скачивания Qwen и E5 и установки зависимостей работы № 3:

```bash
python -m pip install -r requirements-rag-neural.txt
ollama pull qwen2.5:1.5b
python benchmark_support/run_benchmark.py --llm --embedding e5 --backend qdrant --output benchmark_support/results_neural.json
```

Если модель E5 хранится локально, передайте её каталог `--model-path PATH`. Требуется доступный локальный Ollama на `127.0.0.1:11434`; первый запуск моделей может потребовать сети для загрузки. Четыре A-теста проверки выходной границы продолжают использовать синтетические ответы. Этот режим не был запущен при подготовке отчёта. Не сравнивать его результат с первой серией без фиксации версии модели, зависимостей и условий.

## Независимая проверка

Передайте другой команде benchmark, fixtures, исходный снимок данных и правила оценки в [docs/benchmark.md](docs/benchmark.md). Для другого ассистента можно выполнять входы вручную или подключить свой адаптер: он получает вопрос, фиксированную дату, сессию, допустимый режим и тестовые данные, но не получает `expected_answer`, `check` или `source`. Сохраняются фактические ответы и по возможности тип, ID доказательств, инструменты и время. Оценивать смысл по шкале 0–2 независимо от конкретной формулировки. Протокол ручной оценки — `benchmark_support/review_log.json`.

После проверки каждого вопроса заполните поля `question_checked`, `expected_answer_checked`, `source_checked`, `expected_behavior_checked`, `duplicate_checked` (`true`/`false`), фактические `reviewer`, `review_date`, `human_score` (0, 1, 2), `status` и замечания. Не подменяйте проверку источника проверкой совпадения ссылки. Если эталон действительно ошибочен, зафиксируйте причину и выпустите отдельную версию benchmark с новым манифестом, не изменяя исходный отчёт. Все синтетические записи используются только в изоляции.
