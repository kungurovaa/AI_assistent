# Практическая работа № 3 — RAG-компонент AI_assistent

Дополнение к существующему проекту [kungurovaa/AI_assistent](https://github.com/kungurovaa/AI_assistent). Оно не заменяет материалы работ № 1–2. Исходные данные берутся из уже существующих `chunks/knowledge.csv`, `chunks/questions.json` и `chunks/semantic.jsonl`. При наличии `documents/D*.json` эталоны выравниваются автоматически; для проверенного среза без карточек используется `experiments/evidence_spans.json`. Поддерживаются структура `data/chunks`, `data/documents` и плоская выгрузка через `--root`.

Основной отчёт: [docs/rag.md](docs/rag.md). Роли: [docs/team_roles_6.md](docs/team_roles_6.md).

## 1. Установка и добавление файлов

Распакуйте полный архив в корень существующего клона репозитория, где уже находятся `chunks/`, `sources.csv` и `requirements.md` и все 11 карточек в `documents/`. Либо распакуйте оба именных архива в один корень по очереди. Архив содержит только новые файлы; прежний `README.md` не перезаписывается. Если клона ещё нет:

```bash
git clone https://github.com/kungurovaa/AI_assistent.git
cd AI_assistent
# Распакуйте AI_assistent_practice_3_complete.zip в эту папку.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rag.txt
```

Windows PowerShell: активируйте среду командой `.venv\Scripts\Activate.ps1`.

## 2. Воспроизведение измеренных экспериментов (без нейросетевых моделей)

```bash
python -m experiments.verify_inputs --out experiments/input_verification_local.json
python -m experiments.run --out experiments/results_local.json
RAG_PROJECT_ROOT=. python -m unittest discover -s tests -v
```

Для полной пересборки второй работы из корня репозитория (если структура `chunks/` и `documents/`):

```bash
python chunks/prepare.py --check
```

Фиксированные значения из поставляемого `results.json` повторно измерены на оригинальных файлах, скачанных участницей с GitHub, включая все 11 карточек `documents/D01.json`–`D11.json`. SHA-256 `knowledge.csv` совпал с суммой работы № 2. Полная пересборка `prepare.py --check` подтвердила все четыре выходных файла; `verify_inputs.py` дополнительно воспроизводит оригинальный BM25 и сравнивает точные интервалы всех 18 эталонных фактов с карточками. В протоколе сохранены SHA-256 карточек и пересобранных файлов, а `full_original_prepare_build_verified` имеет значение `true`. Пройдено 15 автоматических тестов. Для выгрузок без карточек остаётся резервное сопоставление [evidence_spans.json](experiments/evidence_spans.json), ограниченное точным срезом данных; в финальном измерении оно не использовалось вместо карточек. [Протокол](experiments/input_verification.json). При изменении базы используйте полные оригинальные карточки и пересчитайте эксперименты. Сверка фиксированного среза ожидаемо сообщит об изменении файлов.

Если исходники скачаны отдельно в одну папку (без `chunks/`), укажите её путь:

```bash
python -m experiments.verify_inputs --root /path/to/downloaded_files
python -m experiments.run --root /path/to/downloaded_files --out experiments/results_local.json
```

Для Windows PowerShell проверка тестов с оригинальными файлами: `$env:RAG_PROJECT_ROOT = "."; python -m unittest discover -s tests -v`.

Проверка конвейера без LLM (только диагностическая выдача фрагмента, не реальная генерация):

```bash
python -m src.rag "Где можно восстановить пропуск?" --research --embedding hybrid --backend numpy --generator extractive --chunk-size 60 --top-k 2
```

## 3. Полный RAG с Qdrant, E5 и Qwen

Установите [Ollama](https://ollama.com/) и Python-зависимости. Первоначальная загрузка моделей требует сети; после неё поиск и генерация работают локально.

```bash
python -m pip install -r requirements-rag-neural.txt
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small', device='cpu').save('models/e5-small')"
ollama pull qwen2.5:1.5b
```

Если Ollama не запущена, выполните `ollama serve` в отдельном терминале. Исследовательский запрос:

```bash
python -m src.rag "Где можно восстановить пропуск?" --research --embedding e5 --backend qdrant --model-path models/e5-small --chunk-size 100 --top-k 5
```

Для запуска именно выбранной по офлайн-экспериментам конфигурации с реальной локальной LLM:

```bash
python -m src.rag "Где можно восстановить пропуск?" --research --embedding hybrid --backend qdrant --chunk-size 60 --top-k 2
```

Для baseline с LLM:

```bash
python -m src.rag "Где можно восстановить пропуск?" --research --embedding word --backend numpy --chunk-size 60 --top-k 2
```

Для дополнительного сравнения E5 и оценки ответов Qwen на всех конфигурациях:

```bash
python -m experiments.run --neural --backend qdrant --model-path models/e5-small --llm --out experiments/results_llm_local.json
```

Инструкция для экспертной оценки текста ответов: [experiments/answer_review.md](experiments/answer_review.md). В данной поставке, включая повторную проверку оригинальных файлов, реальный запуск E5/Qdrant/Qwen не выполнялся из-за отсутствия пакетов, сервиса и весов моделей. Тест Ollama использует имитацию HTTP-ответа; извлекающий адаптер не является LLM.

## 4. Безопасный режим

Без `--research` используются только материалы `verified` с актуальными датами и совпадающей подтверждённой аудиторией (`--audience`, точное значение из CSV) либо `all`. По умолчанию запись со статусом `draft` не отправляется LLM. На исходном корпусе все 15 записей — черновики, поэтому нормальный режим возвращает отказ до инициализации модели:

```bash
python -m src.rag "Где можно восстановить пропуск?"
```

Режим `--research` допускает черновики исключительно для экспериментов и всегда помечает результат `research_only: true`. Не публикуйте его как проверенный студенческий чат.

## 5. Структура

```text
src/
  embeddings/    # TF-IDF и E5
  retrieval/     # косинусный поиск NumPy/Qdrant, BM25
  generation/    # Ollama и тестовый извлекающий адаптер
  rag/           # импорт, фильтрация, разбиение, pipeline и CLI
experiments/
  experiment_01.md
  experiment_02.md
  experiment_03.md
  run.py
  results.json
  evidence_spans.json
  verify_inputs.py
  input_verification.json
  answer_review.md
  smoke_result.json
  strict_answer.json
  test_results.txt
docs/
  rag.md
  team_roles_6.md
tests/
  test_rag.py
```

Подготовленные файлы ещё не добавлены на GitHub. Перед коммитом проверьте результаты на своей копии проекта, пройдите экспертную оценку реальной LLM и не добавляйте `.venv`, кэш и веса моделей.
