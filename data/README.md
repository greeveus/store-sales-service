# Исходные данные

Используется набор Store Sales — Time Series Forecasting (Corporación Favorita), тот же, что в ПР-2 и ПР-3.

Для повторного обучения нужны три файла из исходного набора:

- `train.csv` — история продаж и промо;
- `holidays_events.csv` — календарь событий;
- `test.csv` — будущий план промо, без фактических продаж.

CSV и архивы исключены из Git через `.gitignore`. В текущем проекте CSV находятся в корне, рядом с `train.py`; команда обучения из корня:

```powershell
.\.venv\Scripts\python.exe train.py --data-dir .
```

Если все три CSV положены в эту папку `data/`, команда из корня проекта:

```powershell
.\.venv\Scripts\python.exe train.py --data-dir .\data
```

Для запуска API и тестов достаточно сохранённых файлов в `artifacts/`; исходные CSV нужны для повторного обучения.
