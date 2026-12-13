# Воспроизведение тестирования V1 / V2

**Проект:** ИИ-ассистент для студентов МГТУ им. Г. И. Носова (`kungurovaa/AI_assistent`).  
**Направление:** Прикладная информатика в цифровой экономике.  
**Участницы:** Ворущенко Полина (`VorushaPollya`), Кунгурова Алиса (`kungurovaa`).  
**Преподаватель:** Карманова Екатерина Владимировна.  
**Дата эксперимента:** 13.12.2026 (Asia/Yekaterinburg, UTC+5).

## Установка и запуск

Сохраните все работы № 1–5, включая `chunks/`, `documents/`, `sources.csv`, `benchmark.json`, `benchmark_support/`, `src/agent`, `src/rag` и прежние тесты. Добавьте файлы работы № 6 в корень репозитория. Python 3.13.5 рекомендуется для точного повторения; зафиксированные зависимости указаны в `requirements-testing.txt`. После первоначальной установки пакетов сеть не требуется для измеренного режима.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-testing.txt
python testing_support/run_all.py
```

Сценарий проверяет SHA-256 кода и исходных материалов по `configuration.json`. V1 запускается из временной изолированной копии прежних исходников. Затем выполняются retrieval-only, V2, расчёт CSV/метрик, 16 дополнительных проб, 40 регрессионных тестов и построение графиков. Логи и JSON записываются в `testing_support`, CSV в корень, изображения в `docs/testing_figures`. Повторный прогон может перезаписать результаты и изменить время; сохраните опубликованный снимок, если нужен аудит конкретного измерения. При изменении кода или набора тестов создайте новый снимок с новыми хешами, не редактируйте прежний эксперимент задним числом.

Отдельный запуск:

```bash
python benchmark_support/run_benchmark.py --output testing_support/raw_v1.json --validation-output testing_support/validation_v1.json
python testing_support/run_v2.py --stage retrieval --output testing_support/raw_retrieval.json --validation-output testing_support/validation_retrieval.json
python testing_support/run_v2.py --stage full
python testing_support/metrics.py
python testing_support/extra_probes.py
python testing_support/plots.py
```

При отдельном запуске V1 из общего дерева служебный список хешей может включать новые модули V2, но импортируются прежние компоненты. Для точной фиксации baseline использовать `run_all.py`. Параметр `RAG_PROJECT_ROOT` должен указывать на корень для полного регрессионного прогона прежних тестов (run_all задаёт его сам).

## Демонстрация работающей V2

```bash
python -m src.agent_v2 'Где восстановить пропуск?'
python -m src.agent_v2 'Где восстановить пропуск?' --research --today 2026-12-13
python -m src.agent_v2 --interactive --research --demo-schedule --today 2026-12-13
```

Обычный режим ожидаемо отказывает при всех 15 черновых фрагментах. В `--research` доступны исходные карточки для исследования, а `--demo-schedule` использует только синтетический fixture. В интерактивном тесте можно спросить «Какие пары завтра?», затем «ТЕСТ-01»; это не настоящее расписание. Не устанавливать `draft=verified` для демонстрации. Реальная база допускается только после содержательной проверки и подтверждения применимости.

Для опционального локального нейросетевого режима после установки прежних neural-зависимостей, загрузки E5 и Ollama (`ollama pull qwen2.5:1.5b`):

```bash
python -m pip install -r requirements-rag-neural.txt
python -m src.agent_v2 'Где восстановить пропуск?' --research --embedding e5 --backend qdrant --generator ollama
```

Необходима локальная модель E5 в кэше и запущенный Ollama. Этот путь **не проверен** в измеренной среде; `run_v2.py` намеренно не смешивает его с экстрактивным экспериментом. Для отдельного нейросетевого benchmark нужно разработать/проверить адаптер и оценку свободного текста; точная проверка V2 может отклонять даже верные перефразировки. Без `--research` база требует проверенных записей и точной аудитории.

## Проверка результатов

CSV UTF-8 с BOM, разделитель запятая, многострочный текст экранирован CSV. `all_turns_json` хранит таблицу, источники и историю сценария, `system_answer` — текст последней реплики. `result` — автоматический PASS/FAIL, не подпись эксперта. Для ручной проверки используйте [manual_review.csv](../testing_support/manual_review.csv) и оригинальные карточки. Метрики и знаменатели описаны в [testing_report.md](testing_report.md). Результаты сравнения с проектом другой команды оформляются отдельно.
