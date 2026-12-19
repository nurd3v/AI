# ИИ-полиграф

Вспомогательный инструмент для анализа физиологических реакций (КГР, пульс, дыхание)
в полиграфологических исследованиях. Выделяет реакции, считает их признаки, сравнивает
реакции на проверочные (R) и контрольные (C) вопросы и даёт предварительную оценку.

> **Система не определяет правдивость ответов.** Это вспомогательный анализ физиологических
> реакций без юридической силы. Окончательную оценку даёт специалист.

ТЗ: `ТЗ_ИИ_Полиграф_MVP_v1.1.docx`; план на 2 недели и урезанный объём — [PLAN.md](PLAN.md).

## Установка

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Нужен Python 3.10+ (проверено на 3.13, Windows 11; на Ubuntu не проверялось).
Обученная модель уже лежит в `models/`, поэтому дашборд и `run` работают сразу после установки.

**Датасеты.** Для работы ничего скачивать не нужно: все данные синтетические и создаются
командой `generate`. Публичные датасеты из ТЗ (WESAD и др.) в MVP не используются; как их
получить и куда положить при подключении — в [DATA.md](DATA.md).

## Запуск

```bash
# Сгенерировать синтетическую сессию (сценарии: r_gt_c, c_gt_r, equal)
python -m polygraph generate --scenario c_gt_r --seed 1 --noise moderate --out data/c_gt_r_1

# Проверить входные файлы
python -m polygraph validate --signals examples/synthetic/r_gt_c_seed42/signals.csv \
                             --stimuli examples/synthetic/r_gt_c_seed42/stimuli.csv

# Предобработка: фильтры, разметка артефактов, фазика КГР, ЧСС → папка с результатами
python -m polygraph preprocess --signals .../signals.csv --out outputs/pre
#   --artifacts my_artifacts.csv — заменить автоматическую разметку своей (ручной)

# Признаки реакций: таблица «стимул × признак»
python -m polygraph features --signals .../signals.csv --stimuli .../stimuli.csv --out outputs/features.csv

# Полный анализ: предобработка → признаки → сравнительный скоринг R vs C
python -m polygraph run --signals .../signals.csv --stimuli .../stimuli.csv --out outputs/run1
#   → features.csv, scoring_pairs.csv, scoring_questions.csv, artifacts.csv, summary.json,
#     manual_edits.json
#   --pdf — PDF-протокол (protocol.pdf); --comment "…" --specialist "…" — поля протокола
#   --edits manual_edits.json — применить ручные правки, сохранённые в дашборде

# Обучить ML-модель на синтетике (≈ 2 мин): датасет → CV с базовыми решениями → модель
python -m polygraph train            # → models/stress_lgbm.joblib, reports/ml_report.json
#   --reuse — взять уже собранный data/ml_dataset.csv; --sessions N — сессий на сценарий

# EDF+: стимулы берутся из аннотаций, --stimuli не нужен
python -m polygraph run --signals examples/edf/r_gt_c_seed42.edf --out outputs/edf1 --pdf
python -m polygraph generate --scenario c_gt_r --seed 3 --edf --out data/c_gt_r_3   # + session.edf

# Сгенерировать «трудную» сессию: реакция не во всех каналах, крупные спонтанные реакции
python -m polygraph generate --scenario r_gt_c --seed 1 --profile hard --out data/hard_1

# Нарисовать сессию (весь отрезок или --start/--end); --processed — после предобработки
python -m polygraph plot --signals .../signals.csv --stimuli .../stimuli.csv \
                         --processed --start 0 --end 300 --out session.png

# Дашборд (только с этого компьютера)
streamlit run app/streamlit_app.py --server.address localhost

# Тесты
pytest --cov=polygraph
```

## Форматы данных

- **Сигналы (CSV):** колонка `time` (с) или ручной ввод частоты; каналы распознаются по имени
  (`eda`/`gsr` → КГР, `ppg`/`bvp` → ФПГ, `resp` → дыхание, `mov`/`acc` → движение);
  разделитель `,` или `;` определяется автоматически; пропуски — пустые ячейки.
- **Сигналы (EDF / EDF+):** каналы и частоты — из заголовка, метки каналов распознаются
  так же, как имена колонок CSV (`EDA`, `GSR`, `BVP`, `Resp chest`…). Разные частоты
  по каналам допустимы: всё приводится к общей сетке с наибольшей частотой. Прерывистые
  EDF+D не поддерживаются.
- **Стимулы (CSV):** `onset`, `question_id`, `type` (N/R/C/O) — обязательны;
  `answer_time` (по умолчанию onset + 4 с), `chart` (по умолчанию 1), `text`.
- **Стимулы из аннотаций EDF+:** если `--stimuli` не указан, разметка берётся из аннотаций
  вида `R5`, `R5;R`, `R5;R;2` или `R5;R;2;текст вопроса` (question_id; type; chart; text).
  Длительность аннотации, если задана, — время до ответа. Прочие аннотации пропускаются
  с предупреждением.

Примеры: `examples/synthetic/` (CSV), `examples/edf/` (EDF+ со стимулами в аннотациях),
`examples/invalid/` (некорректные файлы — проверка сообщений об ошибках).
Данные, генератор и маппинг меток ML — [DATA.md](DATA.md).

Синтетическая сессия — папка с файлами `signals.csv`, `stimuli.csv`,
`truth_reactions.csv` (заложенные реакции), `truth_artifacts.csv`, `truth_hr.csv`
(истинная ЧСС, 4 Гц), `meta.json`.

Алгоритмы — [ARCHITECTURE.md](ARCHITECTURE.md), метрики — [RESULTS.md](RESULTS.md),
ограничения — [LIMITATIONS.md](LIMITATIONS.md), данные — [DATA.md](DATA.md),
тезисы защиты и сценарий демо — [PRESENTATION.md](PRESENTATION.md).

## Конфигурация

Все параметры (фильтры, окна, пороги, параметры генератора) — в
[config/default.yaml](config/default.yaml). Свои значения: `python -m polygraph --config my.yaml ...`
(файл накладывается поверх значений по умолчанию).

## Структура

```
polygraph/      пакет: config, loaders (ввод CSV), edf (ввод EDF/EDF+), synth (генератор), preprocess, features,
                scoring (R vs C), ml (LightGBM + базовые решения), manual (ручные правки), protocol (PDF),
                pipeline (сквозной анализ),
                evaluation (сверка с истинной разметкой), viz (графики), cli
app/            Streamlit-дашборд
config/         default.yaml
examples/       пример синтетической сессии
models/         обученная ML-модель
reports/        отчёт по метрикам ML
tests/          pytest
```
