# ИИ-полиграф MVP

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

Нужен Python 3.10+ (проверено на 3.13, Windows 11).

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
#   → features.csv, scoring_pairs.csv, scoring_questions.csv, artifacts.csv, summary.json

# Нарисовать сессию (весь отрезок или --start/--end); --processed — после предобработки
python -m polygraph plot --signals .../signals.csv --stimuli .../stimuli.csv \
                         --processed --start 0 --end 300 --out session.png

# Дашборд
streamlit run app/streamlit_app.py

# Тесты
pytest --cov=polygraph
```

## Форматы данных

- **Сигналы (CSV):** колонка `time` (с) или ручной ввод частоты; каналы распознаются по имени
  (`eda`/`gsr` → КГР, `ppg`/`bvp` → ФПГ, `resp` → дыхание, `mov`/`acc` → движение);
  разделитель `,` или `;` определяется автоматически; пропуски — пустые ячейки.
- **Стимулы (CSV):** `onset`, `question_id`, `type` (N/R/C/O) — обязательны;
  `answer_time` (по умолчанию onset + 4 с), `chart` (по умолчанию 1), `text`.

Синтетическая сессия — папка с файлами `signals.csv`, `stimuli.csv`,
`truth_reactions.csv` (заложенные реакции), `truth_artifacts.csv`, `truth_hr.csv`
(истинная ЧСС, 4 Гц), `meta.json`.

Алгоритмы — [ARCHITECTURE.md](ARCHITECTURE.md), метрики — [RESULTS.md](RESULTS.md),
ограничения — [LIMITATIONS.md](LIMITATIONS.md).

## Конфигурация

Все параметры (фильтры, окна, пороги, параметры генератора) — в
[config/default.yaml](config/default.yaml). Свои значения: `python -m polygraph --config my.yaml ...`
(файл накладывается поверх значений по умолчанию).

## Структура

```
polygraph/      пакет: config, loaders (ввод), synth (генератор), preprocess, features,
                scoring (R vs C), pipeline (сквозной анализ),
                evaluation (сверка с истинной разметкой), viz (графики), cli
app/            Streamlit-дашборд
config/         default.yaml
examples/       пример синтетической сессии
tests/          pytest
```
