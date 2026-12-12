# Сквозной разбор результатов: порядок и код

Шаблон для этапа 4 на данных одной строки на пользователя (выгрузка из BigQuery: лог назначения + CRM по ID назначения). Порядок шагов важнее кода: каждый следующий шаг имеет смысл, только если предыдущий не остановил анализ.

```python
import sys; sys.path.append("<путь к скилу>/scripts")
import numpy as np
from stats_tools import *

# df: assign_date, variant (0/1), source, size, prior_sessions (NaN у новых),
#     spend (расход на назначенного пользователя), lead, mql, pipeline_value
t = df.variant.to_numpy()

# 1. Сбои по дням (по дате назначения)
daily = df.groupby(["assign_date", "variant"]).agg(n=("lead", "size"), ev=("lead", "sum")).unstack()
dq = data_quality_report(daily.index, daily["n"][0], daily["n"][1], daily["ev"][0], daily["ev"][1])
dq["advice"]          # флаги → проверить релизы/теги; подтверждённые дни исключить в ОБЕИХ группах

# 2. SRM по всему тесту
srm_check([(t == 0).sum(), (t == 1).sum()])            # p < 0.001 → стоп

# 3. Баланс: признаки до назначения и расход на пользователя
balance_check({"spend": df.spend, "linkedin": (df.source == "linkedin").astype(float)}, t)

# 4. Главная метрика (заявка на посетителя) — методом из дизайна
two_prop_test(df.lead[t == 0].sum(), (t == 0).sum(), df.lead[t == 1].sum(), (t == 1).sum())
cuped_test(df.lead.astype(float), df.prior_sessions, t)   # NaN в истории → индикатор пропуска

# 5. CPL при сплите после клика
post_click_cpa(df.spend[t == 0].sum(), (t == 0).sum(), df.lead[t == 0].sum(),
               df.spend[t == 1].sum(), (t == 1).sum(), df.lead[t == 1].sum())

# 6. Лаговые метрики — только созревшие единицы
m = mature_units(df.assign_date, "2026-11-05", window_days=21, treat=t)["mask"]
two_prop_test(df.mql[m & (t == 0)].sum(), (m & (t == 0)).sum(), df.mql[m & (t == 1)].sum(), (m & (t == 1)).sum())
ratio_delta_test(df.mql[m & (t == 0)], df.lead[m & (t == 0)],      # guardrail: доля MQL среди заявок
                 df.mql[m & (t == 1)], df.lead[m & (t == 1)])

# 7. Денежная метрика с выбросами — порог по объединённым данным, квантиль из дизайна
v = df.pipeline_value[m].to_numpy(); tm = t[m]
cap = winsorize(v, 0.99, reference=v[v > 0])["upper_cap"]   # откажет, если сделок мало
welch_test(np.minimum(v[tm == 0], cap), np.minimum(v[tm == 1], cap))

# 8. Сегменты (заранее названные) и динамика по неделям
segment_effects(df.lead.astype(float), t, df.source)
segment_effects(df.lead.astype(float), t, df.assign_week)
```

Что показал сквозной прогон на симулированном B2B-тесте (30 000 посетителей, заявки 3–4%, +15% к заявкам, сбой пикселя в варианте на 3 дня, 55% посетителей без истории, одна сделка на €900 000):

- `data_quality_report` нашёл все три дня сбоя (третий — только окном из трёх дней). Без исключения этих дней эффект по заявкам ≈ 0%, после исключения ≈ +7%.
- CUPED по числу прошлых сессий почти ничего не снял: история слабо предсказывает заявку. Это честный результат, а не ошибка: корректировка не всегда помогает.
- 30 000 посетителей мало для +15% к заявкам при конверсии 3,5%: интервал примерно от −5% до +20%, вывод «нет ответа». Это надо видеть на этапе дизайна (`mde_two_props`).
- Сделок с ценностью после созревания — 28. `winsorize` отказался считать порог 99%: выброс сам бы его задал. Пайплайн на посетителя на таком объёме не тестируется — решение по заявкам и MQL, пайплайн как контекст.
- MQL можно оценивать только по 39% посетителей, чьё 21-дневное окно закрылось к дате среза.
