# Некорректные файлы

Примеры для проверки сообщений об ошибках (критерий приёмки ТЗ, раздел 11):
`python -m polygraph validate --signals <файл> [--stimuli <файл>]` должен завершиться
с кодом 2 и понятным сообщением на русском. Проверяются тестом `tests/test_edf.py`.

| Файл | Ошибка |
|---|---|
| signals_no_channels.csv | нет ни одного распознанного канала |
| signals_text_value.csv | нечисловое значение в канале |
| signals_time_not_increasing.csv | time не возрастает |
| stimuli_bad_type.csv | недопустимый тип вопроса (используйте с `examples/synthetic/.../signals.csv`) |
| stimuli_missing_column.csv | нет обязательной колонки question_id |
| stimuli_after_end.csv | стимул позже конца записи |
| not_really.edf | файл не читается как EDF |
