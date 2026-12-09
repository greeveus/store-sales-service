"""Общий расчёт 17 признаков для обучения и прогноза продаж."""

# ОБОЗНАЧЕНИЯ КОММЕНТАРИЕВ
# [ПРАКТИКА — СПРАВКА] — текст из ноутбуков, исторические выводы и планы.
#     Он дополнительно сдвинут вправо после # и ограничен началом/концом справки.
# [К КОДУ] — объяснение действий соседнего программного блока.
# Строки документации функций (тройные кавычки) также описывают работу кода.
# Справочный текст сам по себе не означает, что соответствующий расчёт реализован.


import numpy as np
import pandas as pd

# >>> [ПРАКТИКА — СПРАВКА]
#     Источник: ПЗ2_Данные_Группа8.ipynb; Markdown-ячейки 11.
#
#     ---
#     ## 6. Целевая переменная
#
#     **`sales`** — объём продаж категории в магазине за день (штуки; у весовых товаров дробные
#     значения). Готовая колонка есть в `train.csv`, в `test.csv` её нет — её предсказываем.
# <<< [КОНЕЦ СПРАВКИ]

# [К КОДУ] Признаки исходного Ridge из ПР-3:
# mean7/14/28 — средние log1p-продажи за последние 7/14/28 дней;
# same_dow_4w — среднее четырёх последних доступных наблюдений с тем же днём недели;
# zero_share28 — доля нулевых продаж за 28 дней;
# log_promo/promo_flag — log1p числа товаров на промо и наличие промо;
# dow0..dow6 — день недели; holiday — национальный праздник;
# payday — 15-е число или конец месяца; horizon — номер будущего дня.
# Данные продаж заканчиваются датой отсечения. Будущими входами служат
# только заранее известные промо и календарь, а не будущие продажи.

HISTORY_DAYS = 28
MAX_HORIZON = 31
FEATURE_NAMES = [
    "mean7", "mean14", "mean28", "same_dow_4w", "zero_share28",
    "log_promo", "promo_flag",
    "dow0", "dow1", "dow2", "dow3", "dow4", "dow5", "dow6",
    "holiday", "payday", "horizon",
]


# [К КОДУ] Общий расчёт входной таблицы из 17 признаков для обучения и сервиса.
def make_features(history, future_dates, promotions, holidays):
    """История: 28 дней × ряды; промо: будущие дни × те же ряды.

    Даты прогноза должны идти подряд, сразу после истории.
    Результат: строки сначала по горизонту, затем по ряду.
    """
    # [К КОДУ] Приводим входы к массивам и проверяем размеры, даты и неотрицательность значений.
    history = np.asarray(history, dtype=float)
    promotions = np.asarray(promotions, dtype=float)
    future_dates = pd.DatetimeIndex(future_dates)
    horizon = len(future_dates)
    if history.ndim != 2 or history.shape[0] != HISTORY_DAYS:
        raise ValueError("Нужна история ровно за 28 дней для каждого ряда")
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError("Горизонт должен быть от 1 до 31 дня")
    if promotions.shape != (horizon, history.shape[1]):
        raise ValueError("Размер плана промо не совпадает с датами и рядами")
    if (not np.isfinite(history).all() or (history < 0).any()
            or not np.isfinite(promotions).all() or (promotions < 0).any()):
        raise ValueError("Продажи и промо должны быть конечными и неотрицательными")
    if not future_dates.equals(pd.date_range(future_dates[0], periods=horizon)):
        raise ValueError("Даты прогноза должны идти подряд, без пропусков")

    # >>> [ПРАКТИКА — СПРАВКА]
    #     Гистограмма из этого описания строилась в ПР-2; здесь она не строится.
    #     Источник: ПЗ2_Данные_Группа8.ipynb; Markdown-ячейки 22, 24, 28, 30.
    #     Выводы исследования распределения и графика из ПР-2. Сам график строился в ноутбуке; при
    #     каждом прогнозе рисовать его не требуется. Обработка нулевых рядов рассматривалась отдельно:
    #     принудительное обнуление не входит в выбранный Pipeline.
    #
    #     ---
    #     ## 10. Распределение целевой переменной
    #
    #     **Вывод п. 10.** Распределение сильно скошено: **31,3% нулей**, медиана 11 при среднем 357,8,
    #     асимметрия 7,4. Нули сосредоточены в редких категориях (BOOKS — 97%, BABY CARE — 94,1%).
    #     Классов нет (это регрессия), аналог дисбаланса — доля нулей. Поэтому учим модель на `log(1 +
    #     sales)`, оцениваем по RMSLE, а ряды с одними нулями обрабатываем отдельно.
    #
    #     ---
    #     ## 12. График
    #
    #     Распределение целевой переменной в логарифмическом масштабе. Сохраняем в
    #     `fig_target_distribution.png` для отчёта.
    #
    #     **Вывод к графику:** 31,3% строк — нули (столбец слева), остальное распределено в широком
    #     диапазоне. Поэтому модель обучаем на `log(1 + sales)`, оцениваем по RMSLE, а нулевые ряды
    #     (BOOKS, BABY CARE) обрабатываем отдельно.
    # <<< [КОНЕЦ СПРАВКИ]

    # [К КОДУ] Преобразуем историю через log1p и считаем средние за 7/14/28 дней и долю нулей.
    # Это расчёт признаков; поиск выбросов и построение графиков здесь не выполняются.
    log_history = np.log1p(history)
    mean7 = log_history[-7:].mean(axis=0)
    mean14 = log_history[-14:].mean(axis=0)
    mean28 = log_history.mean(axis=0)
    zero_share = (history == 0).mean(axis=0)
    holiday_dates = set(pd.to_datetime(list(holidays)))
    series_count = history.shape[1]
    rows = []

    for h, day in enumerate(future_dates, start=1):
        # [К КОДУ] Четыре последних доступных дня с тем же днём недели.
        # k = ceil(h / 7): сколько недель нужно отступить от будущего дня,
        # чтобы попасть в уже известную историю. Поэтому даже для h=31
        # все четыре значения same_dow берутся до даты отсечения включительно.

        k = (h + 6) // 7
        indices = 27 + h - 7 * np.arange(k, k + 4)
        same_dow = log_history[indices].mean(axis=0)
        weekdays = np.zeros((series_count, 7))
        weekdays[:, day.day_of_week] = 1
        promo = promotions[h - 1]
        # [К КОДУ] Для каждого ряда объединяем историю, промо, день недели, праздник, выплаты и горизонт.
        rows.append(np.column_stack([
            mean7, mean14, mean28, same_dow, zero_share,
            np.log1p(promo), (promo > 0).astype(float), weekdays,
            np.full(series_count, float(day in holiday_dates)),
            np.full(series_count, float(day.day == 15 or day.is_month_end)),
            np.full(series_count, h),
        ]))
    return np.vstack(rows)


# [К КОДУ] Получаем признаки общей функцией, вызываем модель и возвращаем продажи в исходной шкале.
def predict_sales(model, history, future_dates, promotions, holidays):
    """Возвращает продажи в исходной шкале: дни × ряды."""
    features = make_features(history, future_dates, promotions, holidays)
    # [К КОДУ] Модель обучена на log1p(sales); expm1 возвращает прогноз в исходную шкалу.
    # Отрицательный прогноз логарифма ограничиваем нулём: продажи неотрицательны.

    prediction_log = np.clip(model.predict(features), 0, None)
    return np.expm1(prediction_log).reshape(len(future_dates), history.shape[1])
