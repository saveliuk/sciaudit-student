# Вклад

| Участник | Что сделано |
| --- | --- |
| `nikita` | Claims и `source_location` для CUB и HellaSwag-Pro, ручная разметка, проверка сырых ответов baseline и агента, время в `human_minutes`. Код загрузки PDF, BM25, однопроходного baseline, агента (verification и self-check), схем и подсчёта метрик: `src/`, `run.py`, `scripts/`. |
| `student_02` | Независимая проверка всех 12 claims по статье: `data/submission/reviews.jsonl`. Согласие со всеми итоговыми вердиктами, `review_status: agreed` в `final_annotations.jsonl`. Подтверждение смысловой эквивалентности 8 перефразирований в `data/robustness/manifest.jsonl`. |

Спорных вердиктов между участниками не осталось. Единственное содержательное сужение относительно сырых моделей — `cub_01`: оба оставляют `overclaimed`, потому что abstract шире семи протестированных методов.
