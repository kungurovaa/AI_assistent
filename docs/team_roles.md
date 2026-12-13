# Распределение ролей команды

**Проект:** ИИ-ассистент для студентов МГТУ им. Г. И. Носова  
**Учебная группа / профиль:** Прикладная информатика в цифровой экономике  
**Преподаватель:** Карманова Екатерина Владимировна

| Участница | GitHub | Основное направление |
|---|---|---|
| Ворущенко Полина | [VorushaPollya](https://github.com/VorushaPollya) | База знаний, подготовка фрагментов, поиск, оценка полноты доказательств |
| Кунгурова Алиса | [kungurovaa](https://github.com/kungurovaa) | Проектирование, требования, интеграция компонентов, генерация и документация |

## Практическая работа № 1 — проектирование интеллектуальной системы

| Участница | Подтверждённый вклад | Коммиты |
|---|---|---|
| Кунгурова Алиса | Первоначальная загрузка `project_description.md`, `requirements.md`, `risks.md`, `use_cases.md`, `architecture_v1.png`; дальнейшее обновление описания, требований, рисков; обновление схемы и сценариев. | [6ca5ac7](https://github.com/kungurovaa/AI_assistent/commit/6ca5ac7) (21.09.2026), [425074a](https://github.com/kungurovaa/AI_assistent/commit/425074a) (02.12.2026), [74459a7](https://github.com/kungurovaa/AI_assistent/commit/74459a7) (07.12.2026) |
| Ворущенко Полина | Загрузка обновлённых пользовательских сценариев `use_cases_1.md`, удаление старого `use_cases.md`; удаление прежней и загрузка новой схемы `architecture_v1.png`. | [e4f58fb](https://github.com/kungurovaa/AI_assistent/commit/e4f58fb), [3227f2d](https://github.com/kungurovaa/AI_assistent/commit/3227f2d), [b276701](https://github.com/kungurovaa/AI_assistent/commit/b276701), [bdb28d0](https://github.com/kungurovaa/AI_assistent/commit/bdb28d0) (10.12.2026) |

Дополнительно, 05.10.2026 коммит [50b8338](https://github.com/kungurovaa/AI_assistent/commit/50b8338) изменил `requirements.md`. В истории Git указан автор `Alice` без связанного GitHub-аккаунта. Этот коммит не приписан конкретной участнице без дополнительного подтверждения.

## Практическая работа № 2 — подготовка базы знаний

| Участница | Подтверждённый вклад | Коммит |
|---|---|---|
| Кунгурова Алиса | Загрузка `data_preparation.md` — описание отбора и очистки материалов, метаданных, сравнения стратегий разбиения и правил обновления. | [74459a7](https://github.com/kungurovaa/AI_assistent/commit/74459a7) (07.12.2026) |
| Ворущенко Полина | Загрузка 19 файлов: `README.md`, `sources.csv`, `documents/D01.json`–`D11.json`; `chunks/prepare.py`, `questions.json`, `comparison.json`, `fixed.jsonl`, `semantic.jsonl`, `knowledge.csv`. Это корпус, скрипт воспроизведения и результаты эксперимента. | [e4e6d1c](https://github.com/kungurovaa/AI_assistent/commit/e4e6d1c) (10.12.2026) |

История GitHub подтверждает загрузку/изменение файлов указанными аккаунтами; она не позволяет установить все действия вне репозитория и степень личного авторства каждого абзаца.

## Практическая работа № 3 — разработка и исследование RAG

Распределение ответственности для нового этапа продолжает специализацию из работ № 1–2. Код и черновик отчёта подготовлены при помощи ИИ; приведённые ниже зоны ответственности являются предложенным распределением, а не утверждением о уже сделанных личных коммитах. Участницам необходимо принять, самостоятельно проверить и зафиксировать свой вклад при добавлении файлов.

| Участница | Роль | Зона ответственности / файлы |
|---|---|---|
| Ворущенко Полина (`VorushaPollya`) | Data & Retrieval | Загрузка исходного корпуса, сохранение метаданных, разбиение и соответствие фактам: `src/rag/corpus.py`; локальный поиск и Qdrant: `src/retrieval/`; эксперименты 1 и 2 (`experiments/experiment_01.md`, `experiment_02.md`); проверка полной пересборки корпуса и воспроизводимости измерений на базе работы № 2, `experiments/verify_inputs.py`, `evidence_spans.json`, `input_verification.json`. |
| Кунгурова Алиса (`kungurovaa`) | Embeddings & Generation / Integration | Векторизация: `src/embeddings/`; локальная генерация через Ollama: `src/generation/`; общий конвейер и CLI: `src/rag/pipeline.py`, `src/rag/__main__.py`; эксперимент 3 (`experiment_03.md`), интеграционные тесты и основной отчёт `docs/rag.md`. |
| Обе участницы | Совместная проверка | `experiments/run.py`, анализ `results.json`, сравнение baseline и улучшения, независимая оценка реальных ответов Qwen, проверка источников перед переводом `draft` в `verified`. |

### Как оформить реальные изменения

Каждая участница проверяет свои модули, запускает соответствующие тесты, вносит необходимые исправления и коммитит их со своего GitHub-аккаунта. После этого в эту таблицу добавляются ссылки на фактические коммиты работы № 3. Даты и результаты проверок не следует записывать до их проведения.

Источники: [история коммитов](https://github.com/kungurovaa/AI_assistent/commits), [срез проекта](https://github.com/kungurovaa/AI_assistent/tree/e4e6d1c6a379f9ad56edc4fd6c19a55845c0e86a), [страница преподавателя МГТУ](https://www.mtg.magtu.ru/staff/personalnye-stranitsy-prepodavatelej/item/karmanova-ekaterina-vladimirovna.html).

## Файлы для загрузки обновлённой версии работы № 3

Распределение файлов уточнено после полной проверки оригинальных данных, включая все 11 карточек и пересборку работы № 2. Полина загружает файлы корпуса, поиска и экспериментов, включая новые материалы сверки; Алиса — векторизацию, генерацию, интеграцию и отчёт. Архивы не содержат старых файлов и не требуют их перезаписи. Совместные задачи распределены по аккаунтам для удобства коммитов. Обе участницы проверяют весь конвейер после объединения.

### Ворущенко Полина (`VorushaPollya`) — 14 файлов

- `src/__init__.py`
- `src/rag/__init__.py`
- `src/rag/corpus.py`
- `src/retrieval/__init__.py`
- `src/retrieval/search.py`
- `experiments/__init__.py`
- `experiments/experiment_01.md`
- `experiments/experiment_02.md`
- `experiments/run.py`
- `experiments/results.json`
- `experiments/verify_inputs.py`
- `experiments/evidence_spans.json`
- `experiments/input_verification.json`
- `docs/team_roles.md`

### Кунгурова Алиса (`kungurovaa`) — 16 файлов

- `src/embeddings/__init__.py`
- `src/embeddings/models.py`
- `src/generation/__init__.py`
- `src/generation/generator.py`
- `src/rag/pipeline.py`
- `src/rag/__main__.py`
- `experiments/experiment_03.md`
- `experiments/answer_review.md`
- `experiments/smoke_result.json`
- `experiments/strict_answer.json`
- `experiments/test_results.txt`
- `tests/test_rag.py`
- `docs/rag.md`
- `requirements-rag.txt`
- `requirements-rag-neural.txt`
- `README_RAG.md`

