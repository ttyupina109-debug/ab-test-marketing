"""Расчёты для скила ab-test-marketing.

Импорт:
    import sys; sys.path.append("<путь к скилу>/scripts")
    from stats_tools import *

Зависимости: numpy, scipy. Для CUPAC желательно scikit-learn (без него — линейная модель).

Соглашения:
- A — контроль, B — вариант. Эффект = B − A.
- Все функции возвращают dict с понятными ключами; интервалы — кортежи (low, high).
- Функции из ab-test-guide (wilson_ci, two_prop_test, bayes_two_props, sample_size_two_props,
  mde_two_props, design_effect, duration_weeks, break_even_lift, srm_check, cuped,
  cluster_level_test, holm, benjamini_hochberg) сохранены с той же сигнатурой.

Проверка формул: tests/test_stats_tools.py в репозитории (сверка со scipy/statsmodels и симуляции).
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy import optimize, stats

__all__ = [
    # доли
    "wilson_ci", "two_prop_test", "bayes_two_props",
    # непрерывные
    "welch_test", "bayes_means", "bootstrap_test",
    # метрики-отношения
    "ratio_delta_test", "bootstrap_ratio_test", "cpa_test", "post_click_cpa",
    # выборка и MDE
    "sample_size_two_props", "mde_two_props", "sample_size_means", "mde_means", "mde_from_data",
    "sample_size_ratio", "design_effect", "duration_weeks", "false_positive_risk",
    # не хуже
    "sample_size_noninferiority_props", "sample_size_noninferiority_means",
    "noninferiority_test", "noninferiority_two_props",
    # экономика
    "break_even_lift",
    # проверки
    "srm_check", "cluster_level_test",
    # качество данных
    "data_quality_report", "mature_units", "binary_missing_bounds", "balance_check", "winsorize",
    # уменьшение дисперсии
    "cuped", "cuped_test", "cupac_test", "lin_test", "post_stratification_test",
    "compare_adjustments",
    # множественные сравнения
    "bonferroni", "holm", "benjamini_hochberg", "adjust_pvalues", "segment_effects",
    # последовательные тесты
    "msprt_test", "msprt_sequence", "gsd_boundaries", "gsd_sample_inflation",
    # сплит, проверка критерия, непараметрика, бакеты
    "hash_split", "pvalue_uniformity", "aa_simulation", "mann_whitney_test",
    "linearize", "bucket_test", "poisson_bootstrap_test", "quantile_test",
]


def _z(conf: float) -> float:
    return float(stats.norm.ppf(1 - (1 - conf) / 2))


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _values(x, name: str = "значения", min_n: int = 2) -> np.ndarray:
    """Проверка числового ряда: без пропусков и бесконечностей, не короче min_n.

    Пропуски не удаляются молча: пропуск выручки у пользователя без покупки — это 0,
    а пропуск из-за сбоя трекинга — потерянное наблюдение. Решение за аналитиком.
    """
    v = np.asarray(x, dtype=float).ravel()
    bad = ~np.isfinite(v)
    if bad.any():
        raise ValueError(
            f"{name}: {int(bad.sum())} пропусков или бесконечных значений из {len(v)}. "
            "Решите явно: 0 (не было покупки) или исключить (сбой трекинга, одинаково в обеих группах); "
            "посмотрите data_quality_report.")
    if len(v) < min_n:
        raise ValueError(f"{name}: нужно хотя бы {min_n} наблюдения, сейчас {len(v)}.")
    return v


def _treat(treat, n: int) -> np.ndarray:
    t = np.asarray(treat).ravel()
    if len(t) != n:
        raise ValueError(f"treat: длина {len(t)} не совпадает с метрикой ({n}).")
    u = set(np.unique(t).tolist())
    if not u <= {0, 1, True, False} or len(u) < 2:
        raise ValueError("treat должен содержать 0 (контроль) и 1 (вариант), обе группы непустые.")
    t = t.astype(bool)
    if t.sum() < 2 or (~t).sum() < 2:
        raise ValueError("В каждой группе нужно хотя бы 2 наблюдения.")
    return t


def _labels(x, n: int, name: str) -> np.ndarray:
    """Категории (сегменты, страты): пропуски становятся отдельной категорией «(пусто)»."""
    lab = np.array(["(пусто)" if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v)
                    for v in np.asarray(x, dtype=object).ravel()])
    if len(lab) != n:
        raise ValueError(f"{name}: длина {len(lab)} не совпадает с метрикой ({n}).")
    return lab


def _rel_ci(lr: float, se_log: float, z: float) -> tuple[float, float]:
    """Интервал относительного эффекта по логарифму отношения (без переполнения)."""
    return (math.exp(min(lr - z * se_log, 700)) - 1, math.exp(min(lr + z * se_log, 700)) - 1)


# ======================================================================
# 1. Доли (бинарные метрики на пользователя)
# ======================================================================

def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Интервал Уилсона для доли k/n. Работает и на маленьких n."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = _z(conf)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def two_prop_test(x_a: int, n_a: int, x_b: int, n_b: int, conf: float = 0.95) -> dict:
    """Сравнение бинарных исходов независимых единиц: B против A.

    Интервал разницы — Ньюкомба на основе Уилсона. Двусторонний p — z-тест
    с пулингом или тест Фишера при ожидаемой частоте < 5.
    """
    if n_a <= 0 or n_b <= 0 or not (0 <= x_a <= n_a and 0 <= x_b <= n_b):
        raise ValueError("Нужны положительные размеры групп и числа успехов от 0 до n.")
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    se_diff = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = diff / se_pool if se_pool > 0 else float("nan")
    expected_min = min(n_a, n_b) * min(p_pool, 1 - p_pool)
    method = "fisher_exact" if expected_min < 5 else "pooled_z"
    if method == "fisher_exact":
        p_value = stats.fisher_exact([[x_a, n_a - x_a], [x_b, n_b - x_b]]).pvalue
    else:
        p_value = 2 * stats.norm.sf(abs(z))
    lo_a, hi_a = wilson_ci(x_a, n_a, conf)
    lo_b, hi_b = wilson_ci(x_b, n_b, conf)
    relative_lift = p_b / p_a - 1 if x_a > 0 else float("nan")
    relative_ci = (float("nan"), float("nan"))
    if method == "pooled_z" and 0 < p_a < 1 and 0 < p_b < 1:
        se_log = math.sqrt((1 - p_a) / x_a + (1 - p_b) / x_b)
        relative_ci = _rel_ci(math.log(p_b / p_a), se_log, _z(conf))
    return {
        "p_a": p_a, "p_b": p_b, "diff": diff,
        "ci": (diff - math.hypot(p_b - lo_b, hi_a - p_a),
               diff + math.hypot(hi_b - p_b, p_a - lo_a)),
        "se": se_diff, "relative_lift": relative_lift, "relative_ci": relative_ci,
        "z": float(z), "p_value": float(p_value), "p_value_method": method,
    }


def bayes_two_props(x_a: int, n_a: int, x_b: int, n_b: int, rope: float = 0.01,
                    draws: int = 200_000, seed: int = 0) -> dict:
    """Байесовское сравнение двух долей: B против A, приор Beta(1, 1).

    rope — полуширина зоны практической эквивалентности в абсолютных долях
    (0.01 = ±1 п.п.). Ожидаемые потери — в тех же единицах.
    """
    rng = np.random.default_rng(seed)
    pa = rng.beta(1 + x_a, 1 + n_a - x_a, draws)
    pb = rng.beta(1 + x_b, 1 + n_b - x_b, draws)
    d = pb - pa
    return {
        "prob_b_better": float((d > 0).mean()),
        "expected_loss_b": float(np.maximum(-d, 0).mean()),
        "expected_loss_a": float(np.maximum(d, 0).mean()),
        "prob_in_rope": float((np.abs(d) < rope).mean()),
        "credible_interval": (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))),
    }


# ======================================================================
# 2. Непрерывные метрики (выручка на пользователя, время, число заявок)
# ======================================================================

def welch_test(a: Sequence[float], b: Sequence[float], conf: float = 0.95) -> dict:
    """t-тест Уэлча для средних: B против A. Одна строка = одна единица рандомизации.

    Относительный эффект mean_b/mean_a − 1 с интервалом по дельта-методу
    (на логарифме отношения, поэтому интервал несимметричный; только для положительных средних).
    Пропуски не допускаются (см. _values). Если обе группы без разброса, интервал не считается.
    """
    a, b = _values(a, "группа A"), _values(b, "группа B")
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb)
    diff = mb - ma
    nan = float("nan")
    out = {"mean_a": float(ma), "mean_b": float(mb), "n_a": na, "n_b": nb,
           "diff": float(diff), "ci": (nan, nan), "se": float(se), "df": nan, "t": nan,
           "p_value": nan, "relative_lift": nan, "relative_ci": (nan, nan)}
    if ma > 0 and mb > 0:
        out["relative_lift"] = mb / ma - 1
    if se == 0:
        out["note"] = "Нет разброса в обеих группах: интервал и p не определены."
        return out
    df = (va + vb) ** 2 / ((va**2 / (na - 1) if va else 0) + (vb**2 / (nb - 1) if vb else 0))
    t = diff / se
    tc = stats.t.ppf(1 - (1 - conf) / 2, df)
    out.update({"ci": (float(diff - tc * se), float(diff + tc * se)), "df": float(df),
                "t": float(t), "p_value": float(2 * stats.t.sf(abs(t), df))})
    if ma > 0 and mb > 0:
        se_log = math.sqrt(va / ma**2 + vb / mb**2)
        out["relative_ci"] = _rel_ci(math.log(mb / ma), se_log, _z(conf))
    return out


def bayes_means(a: Sequence[float], b: Sequence[float], rope: float = 0.0,
                draws: int = 200_000, seed: int = 0) -> dict:
    """Байесовское сравнение средних (нормальное приближение, плоский приор).

    Апостериорная разница ~ N(mean_b − mean_a, se²). Подходит для выручки, ROAS на
    пользователя и др. при n в сотни и больше. rope — в единицах метрики.
    Для метрик-отношений подайте diff и se из ratio_delta_test через _bayes_from_normal.
    """
    r = welch_test(a, b)
    return _bayes_from_normal(r["diff"], r["se"], rope, draws, seed)


def _bayes_from_normal(diff: float, se: float, rope: float = 0.0,
                       draws: int = 200_000, seed: int = 0) -> dict:
    if not (math.isfinite(se) and se > 0):
        raise ValueError("Нужна положительная стандартная ошибка (в данных нет разброса или они пустые).")
    rng = np.random.default_rng(seed)
    d = rng.normal(diff, se, draws)
    return {"prob_b_better": float((d > 0).mean()),
            "expected_loss_b": float(np.maximum(-d, 0).mean()),
            "expected_loss_a": float(np.maximum(d, 0).mean()),
            "prob_in_rope": float((np.abs(d) < rope).mean()) if rope > 0 else float("nan"),
            "credible_interval": (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)))}


def bootstrap_test(a: Sequence[float], b: Sequence[float],
                   stat: str | Callable[[np.ndarray], float] = "mean",
                   n_boot: int = 10_000, conf: float = 0.95, seed: int = 0) -> dict:
    """Бутстреп разницы статистики (mean, median, trimmed или своя функция): B − A.

    Ресемплинг по единицам рандомизации. p-value — по доле бутстреп-разниц по другую
    сторону от нуля (×2); это приближение, для решения ориентируйтесь на интервал.
    """
    a, b = _values(a, "группа A"), _values(b, "группа B")
    if stat == "mean":
        f = np.mean
    elif stat == "median":
        f = np.median
    elif stat == "trimmed":
        f = lambda x: stats.trim_mean(x, 0.05)  # noqa: E731
    else:
        f = stat
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), (n_boot, len(a)))
    ib = rng.integers(0, len(b), (n_boot, len(b)))
    if stat == "mean":
        sa, sb = a[ia].mean(axis=1), b[ib].mean(axis=1)
    else:
        sa = np.array([f(a[i]) for i in ia])
        sb = np.array([f(b[i]) for i in ib])
    d = sb - sa
    lo, hi = np.quantile(d, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    est = float(f(b) - f(a))
    # p по сдвинутому к нулю распределению: доля реплик, отклонившихся от оценки не меньше, чем оценка от нуля
    p = float((1 + (np.abs(d - est) >= abs(est)).sum()) / (n_boot + 1)) if np.ptp(d) > 0 else 1.0
    rel = sb / sa - 1 if np.all(sa > 0) else None
    out = {"diff": est, "ci": (float(lo), float(hi)), "p_value": float(p), "se": float(d.std(ddof=1))}
    if rel is not None:
        out["relative_lift"] = float(f(b) / f(a) - 1)
        out["relative_ci"] = tuple(float(v) for v in np.quantile(rel, [(1 - conf) / 2, 1 - (1 - conf) / 2]))
    return out


# ======================================================================
# 3. Метрики-отношения: ROAS, CPA, средний чек, CTR, конверсия сессий
# ======================================================================

def _ratio_inputs(num: np.ndarray, den: np.ndarray) -> None:
    if num.ndim != 1 or den.ndim != 1 or len(num) != len(den) or len(num) < 2:
        raise ValueError("Нужны парные одномерные ряды минимум из двух независимых единиц.")
    if not np.isfinite(num).all() or not np.isfinite(den).all():
        raise ValueError("Проверьте пропуски и бесконечные значения числителя и знаменателя.")
    if (den < 0).any() or den.sum() <= 0:
        raise ValueError("Знаменатели по единицам должны быть неотрицательными, сумма — положительной.")


def _ratio_var(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """R = sum(num)/sum(den) и дисперсия R по дельта-методу (единицы независимы)."""
    _ratio_inputs(num, den)
    mean_den = den.mean()
    ratio = num.mean() / mean_den
    residual = num - ratio * den
    variance = residual.var(ddof=1) / (len(num) * mean_den**2)
    return float(ratio), float(variance)


def ratio_delta_test(num_a: Sequence[float], den_a: Sequence[float],
                     num_b: Sequence[float], den_b: Sequence[float],
                     conf: float = 0.95) -> dict:
    """Метрика-отношение R = Σnum / Σden, дельта-метод. B против A.

    Каждая позиция массивов — одна единица рандомизации (пользователь, аккаунт, кластер):
    - средний чек: num = выручка пользователя, den = число заказов пользователя;
    - ROAS при рандомизации по пользователям: num = выручка, den = затраты на пользователя;
    - CTR: num = клики, den = показы; конверсия сессий: num = заявки, den = сессии.
    Нельзя подавать строки-события (сессии, заказы): дисперсия будет занижена.
    """
    na_, da = _arr(num_a), _arr(den_a)
    nb_, db = _arr(num_b), _arr(den_b)
    ra, va = _ratio_var(na_, da)
    rb, vb = _ratio_var(nb_, db)
    diff = rb - ra
    se = math.sqrt(va + vb)
    z = _z(conf)
    zstat = diff / se if se > 0 else float("nan")
    p = 2 * stats.norm.sf(abs(zstat))
    ci = (diff - z * se, diff + z * se) if se > 0 else (float("nan"), float("nan"))
    rel, rel_ci = float("nan"), (float("nan"), float("nan"))
    if ra > 0 and rb > 0:
        rel = rb / ra - 1
        se_log = math.sqrt(va / ra**2 + vb / rb**2)
        lr = math.log(rb / ra)
        if se > 0:
            rel_ci = _rel_ci(lr, se_log, z)
    return {"ratio_a": ra, "ratio_b": rb, "diff": diff,
            "ci": ci, "se": se,
            "relative_lift": rel, "relative_ci": rel_ci,
            "z": float(zstat), "p_value": float(p),
            "n_a": len(na_), "n_b": len(nb_)}


def bootstrap_ratio_test(num_a: Sequence[float], den_a: Sequence[float],
                         num_b: Sequence[float], den_b: Sequence[float],
                         n_boot: int = 10_000, conf: float = 0.95, seed: int = 0) -> dict:
    """Бутстреп отношения сумм с пересчётом пар числителя и знаменателя."""
    na_, da = _arr(num_a), _arr(den_a)
    nb_, db = _arr(num_b), _arr(den_b)
    _ratio_inputs(na_, da)
    _ratio_inputs(nb_, db)
    if n_boot < 2:
        raise ValueError("Нужны хотя бы две бутстреп-реплики.")
    rng = np.random.default_rng(seed)
    r_a, r_b = na_.sum() / da.sum(), nb_.sum() / db.sum()
    nan = float("nan")
    result = {"ratio_a": float(r_a), "ratio_b": float(r_b), "diff": float(r_b - r_a),
              "ci": (nan, nan), "se": nan, "p_value": nan,
              "relative_lift": float(r_b / r_a - 1) if r_a > 0 else nan,
              "relative_ci": (nan, nan), "undefined_draws": 0}

    # Limit the number of indices held in memory for large landing-page samples.
    batch_size = max(1, min(n_boot, 250_000 // max(len(na_), len(nb_))))
    a_draws = np.full(n_boot, nan)
    b_draws = np.full(n_boot, nan)
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        for num, den, draws in ((na_, da, a_draws), (nb_, db, b_draws)):
            indices = rng.integers(0, len(num), (end - start, len(num)))
            sampled_den = den[indices].sum(axis=1)
            np.divide(num[indices].sum(axis=1), sampled_den, out=draws[start:end],
                      where=sampled_den > 0)

    valid = np.isfinite(a_draws) & np.isfinite(b_draws)
    result["undefined_draws"] = int((~valid).sum())
    if result["undefined_draws"]:
        return result
    diffs = b_draws - a_draws
    if np.ptp(diffs) == 0:
        return result
    quantiles = [(1 - conf) / 2, 1 - (1 - conf) / 2]
    result["ci"] = tuple(float(v) for v in np.quantile(diffs, quantiles))
    result["se"] = float(diffs.std(ddof=1))
    extreme_draws = (np.abs(diffs - result["diff"]) >= abs(result["diff"])).sum()
    result["p_value"] = float((1 + extreme_draws) / (n_boot + 1))
    if r_a > 0 and np.all(a_draws > 0):
        result["relative_ci"] = tuple(float(v) for v in np.quantile(b_draws / a_draws - 1, quantiles))
    return result


def cpa_test(spend_a: float, conv_a: int, spend_b: float, conv_b: int,
             conf: float = 0.95) -> dict:
    """Модельный CPA / CPL: фиксированные положительные расходы, независимые пуассоновские счётчики.

    Интервал условный на расходах. При нуле конверсий CPA этой группы не определён.
    Логарифмическое приближение подавляется при менее чем 10 конверсиях в любой группе.
    """
    if not all(math.isfinite(spend) and spend >= 0 for spend in (spend_a, spend_b)):
        raise ValueError("Расходы должны быть конечными и неотрицательными.")
    if not all(math.isfinite(count) and count >= 0 and count == int(count) for count in (conv_a, conv_b)):
        raise ValueError("Нужны целые неотрицательные числа конверсий.")
    nan = float("nan")
    cpa_a = spend_a / conv_a if conv_a else nan
    cpa_b = spend_b / conv_b if conv_b else nan
    relative_change = cpa_b / cpa_a - 1 if cpa_a > 0 else nan
    if min(spend_a, spend_b) <= 0 or min(conv_a, conv_b) < 10:
        return {"cpa_a": cpa_a, "cpa_b": cpa_b, "relative_change": relative_change,
                "relative_ci": (nan, nan), "p_value": nan,
                "note": "Условный лог-интервал требует положительных расходов и хотя бы 10 конверсий в каждой группе."}
    lr = math.log(cpa_b / cpa_a)
    se = math.sqrt(1 / conv_a + 1 / conv_b)
    p = 2 * stats.norm.sf(abs(lr / se))
    return {"cpa_a": cpa_a, "cpa_b": cpa_b, "relative_change": relative_change,
            "relative_ci": _rel_ci(lr, se, _z(conf)), "p_value": float(p),
            "note": "Условное пуассоновское приближение при фиксированных расходах и независимых счётчиках."}


def post_click_cpa(spend_a: float, n_a: int, x_a: int, spend_b: float, n_b: int, x_b: int,
                   cpc_tolerance: float = 0.03, conf: float = 0.95) -> dict:
    """CPA при сплите платного трафика ПОСЛЕ клика (посадочная A или B).

    Расчёт оценивает стандартизированный CPA при одинаковом расходе на единицу
    в A и B: CPA_b / CPA_a = CR_a / CR_b. Интервал отражает неопределённость CR
    при этом предположении. Наблюдаемый CPA возвращается отдельно.

    Если CPC групп различается больше cpc_tolerance, это сигнал: вариант назначался неслучайно
    по кампаниям или ключам, либо расходы приписаны вариантам по атрибуции. Сначала разобраться.
    """
    for v in (spend_a, spend_b):
        if not (math.isfinite(v) and v > 0):
            raise ValueError("Расходы должны быть положительными.")
    conv = two_prop_test(x_a, n_a, x_b, n_b, conf)
    nan = float("nan")
    cpc_a, cpc_b = spend_a / n_a, spend_b / n_b
    cpc_pooled = (spend_a + spend_b) / (n_a + n_b)
    gap = cpc_b / cpc_a - 1
    out = {
        "cpa_a_observed": spend_a / x_a if x_a else nan,
        "cpa_b_observed": spend_b / x_b if x_b else nan,
        "cpc_a": cpc_a, "cpc_b": cpc_b, "cpc_gap": gap,
        "cpc_flag": abs(gap) > cpc_tolerance,
        "cpa_a": cpc_pooled / conv["p_a"] if x_a else nan,
        "cpa_b": cpc_pooled / conv["p_b"] if x_b else nan,
        "cpa_relative_change": conv["p_a"] / conv["p_b"] - 1 if x_a and x_b else nan,
        "cpa_relative_ci": (nan, nan),
        "conversion": conv, "p_value": conv["p_value"],
    }
    lo, hi = conv["relative_ci"]
    if math.isfinite(lo) and math.isfinite(hi) and lo > -1:
        out["cpa_relative_ci"] = (1 / (1 + hi) - 1, 1 / (1 + lo) - 1)
    out["cpa_model"] = "equal_cost_per_assigned_unit"
    out["cost_gap_status"] = "review_attribution_and_balance" if out["cpc_flag"] else "within_diagnostic_tolerance"
    if out["cpc_flag"]:
        out["warning"] = (f"Расход на назначенную единицу различается на {gap:+.1%}: проверьте "
                          "случайный дисбаланс, кампании, повторные клики и привязку расходов. "
                          "Стандартизированный эффект остаётся условным сценарием.")
    return out


# ======================================================================
# 4. Выборка, MDE, срок
# ======================================================================


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return float(stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha))


def _proportion_signal(p_a: float, p_b: float, ratio: float, z_alpha: float, z_power: float) -> float:
    p_pool = (p_a + ratio * p_b) / (1 + ratio)
    null_sd = math.sqrt(p_pool * (1 - p_pool) * (1 + 1 / ratio))
    alternative_sd = math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b) / ratio)
    return z_alpha * null_sd + z_power * alternative_sd


def sample_size_two_props(p_a: float, p_b: float, alpha: float = 0.05, power: float = 0.8,
                          two_sided: bool = True, ratio: float = 1.0) -> int:
    """Размер группы A для перехода p_a → p_b. Размер B = ceil(ratio × n_A)."""
    if not (0 < p_a < 1 and 0 < p_b < 1 and p_a != p_b and math.isfinite(ratio) and ratio > 0):
        raise ValueError("Нужны доли в (0, 1), p_a ≠ p_b и конечный ratio > 0.")
    if not (0 < alpha < .5 and .5 < power < 1):
        raise ValueError("Нужно 0 < alpha < 0.5 и 0.5 < power < 1.")
    signal = _proportion_signal(p_a, p_b, ratio, _z_alpha(alpha, two_sided), stats.norm.ppf(power))
    return math.ceil((signal / abs(p_b - p_a)) ** 2)


def mde_two_props(p_a: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8,
                  two_sided: bool = True, ratio: float = 1.0, direction: str = "increase") -> float:
    """Модуль минимального изменения доли при n_A и n_B = ratio × n_A.

    direction: increase или decrease. Если эффект данного направления недостижим, вернуть NaN.
    """
    if not (0 < p_a < 1 and n_per_group > 0 and math.isfinite(n_per_group)
            and math.isfinite(ratio) and ratio > 0 and direction in {"increase", "decrease"}):
        raise ValueError("Нужны baseline в (0, 1), конечные n_A и ratio > 0 и направление изменения.")
    if not (0 < alpha < .5 and .5 < power < 1):
        raise ValueError("Нужно 0 < alpha < 0.5 и 0.5 < power < 1.")
    sign = 1 if direction == "increase" else -1
    upper = (1 - p_a) if sign == 1 else p_a
    z_alpha = _z_alpha(alpha, two_sided)
    z_power = stats.norm.ppf(power)

    def margin(effect: float) -> float:
        p_b = p_a + sign * effect
        signal = _proportion_signal(p_a, p_b, ratio, z_alpha, z_power)
        return effect * math.sqrt(n_per_group) - signal

    if margin(upper) <= 0:
        return float("nan")
    return float(optimize.brentq(margin, 0, upper, xtol=1e-15))


def sample_size_means(sd: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8,
                      two_sided: bool = True, variance_reduction: float = 0.0,
                      ratio: float = 1.0) -> int:
    """Выборка на группу для непрерывной метрики (нормальное приближение).

    sd — стандартное отклонение метрики на единицу (из истории); mde_abs — эффект в единицах.
    variance_reduction — ожидаемая доля снятой дисперсии (CUPED: ρ²), например 0.3.
    """
    if not (sd > 0 and mde_abs != 0 and 0 <= variance_reduction < 1 and ratio > 0):
        raise ValueError("Нужны sd > 0, ненулевой mde_abs, 0 ≤ variance_reduction < 1 и ratio > 0.")
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    # ratio = n_b / n_a; возвращается n_a, при 1:1 — размер каждой группы
    return math.ceil((1 + 1 / ratio) * (z * sd) ** 2 * (1 - variance_reduction) / mde_abs**2)


def mde_means(sd: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8,
              two_sided: bool = True, variance_reduction: float = 0.0, ratio: float = 1.0) -> float:
    """MDE в единицах метрики для непрерывной метрики.

    n_per_group — размер группы A; при неравном сплите ratio = n_b / n_a (как в sample_size_means).
    """
    if not (sd > 0 and n_per_group >= 2 and 0 <= variance_reduction < 1
            and math.isfinite(ratio) and ratio > 0):
        raise ValueError("Нужны sd > 0, n_per_group ≥ 2, 0 ≤ variance_reduction < 1 и ratio > 0.")
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    return z * sd * math.sqrt((1 + 1 / ratio) * (1 - variance_reduction) / n_per_group)


def mde_from_data(a: Sequence[float], b: Sequence[float], alpha: float = 0.05, power: float = 0.8,
                  two_sided: bool = True) -> dict:
    """MDE задним числом по фактическим данным теста: какой эффект тест мог поймать
    с заданной мощностью при наблюдённых дисперсиях и размерах групп.

    Нужен для честного вывода «эффекта не нашли»: если MDE 12%, а ждали 3%, тест
    ничего не говорит про эффект 3%. Это не «наблюдённая мощность» (её не считают).
    """
    a, b = _values(a, "группа A"), _values(b, "группа B")
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    mde = z * se
    ma = float(a.mean())
    return {"mde_abs": float(mde), "mde_rel": float(mde / ma) if ma > 0 else float("nan"),
            "se": float(se), "n_a": len(a), "n_b": len(b)}


def sample_size_ratio(num: Sequence[float], den: Sequence[float], mde_rel: float,
                      alpha: float = 0.05, power: float = 0.8, two_sided: bool = True,
                      variance_reduction: float = 0.0) -> dict:
    """Выборка на группу для метрики-отношения (ROAS, средний чек, CTR) по историческим данным.

    num, den — значения на единицу рандомизации за период, похожий на тест.
    mde_rel — относительный эффект (0.05 = +5%).
    """
    num, den = _arr(num), _arr(den)
    if not 0 <= variance_reduction < 1:
        raise ValueError("0 ≤ variance_reduction < 1.")
    r, var_r = _ratio_var(num, den)
    unit_var = var_r * len(num)  # дисперсия «на одну единицу» после линеаризации
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    if not math.isfinite(mde_rel) or mde_rel == 0 or r == 0 or unit_var <= 0:
        raise ValueError("Для относительного MDE нужны ненулевой baseline, заданный эффект и положительная историческая дисперсия.")
    n = math.ceil(2 * z**2 * unit_var * (1 - variance_reduction) / (mde_rel * r) ** 2)
    return {"ratio": r, "unit_sd_linearized": math.sqrt(unit_var), "n_per_group": n}


def design_effect(cluster_size: float, icc: float) -> float:
    """Во сколько раз растёт нужная выборка при рандомизации по кластерам."""
    return 1 + (cluster_size - 1) * icc


def duration_weeks(n_per_group: int, units_per_week: float, groups: int = 2,
                   ratio: float = 1.0) -> float:
    """Сколько недель набирать выборку при данном потоке (units_per_week — весь поток в тест).

    При неравном сплите двух групп передайте ratio = n_b / n_a и n_per_group = n_a.
    Округляйте вверх до целых недель: недельные циклы сильные, особенно в B2B.
    """
    if units_per_week <= 0:
        raise ValueError("units_per_week > 0")
    total = n_per_group * (1 + ratio) if ratio != 1.0 else n_per_group * groups
    return total / units_per_week


# ======================================================================
# 4a. Тест «не хуже» (non-inferiority): безопасная раскатка
# ======================================================================

def sample_size_noninferiority_props(p_a: float, margin: float, ratio: float = 1.0,
                                     alpha: float = 0.05, power: float = 0.8,
                                     expected_diff: float = 0.0, relative: bool = True) -> dict:
    """Выборка для проверки «вариант не хуже контроля больше чем на margin» (доли).

    margin — допустимое падение: при relative=True доля от p_a (0.15 = «не просядет больше
    чем на 15%»), иначе в абсолютных долях. alpha — односторонний (0.05 соответствует
    90% двустороннему интервалу; строже — 0.025). expected_diff — ожидаемая истинная разница
    (0 = «работает так же»; если ждёте небольшое падение, укажите его со знаком минус —
    выборка вырастет). ratio = n_b / n_a (вариант 10% → ratio = 1/9).
    """
    if not (0 < p_a < 1 and margin > 0 and ratio > 0):
        raise ValueError("Нужны 0 < p_a < 1, margin > 0 и ratio > 0.")
    delta = margin * p_a if relative else margin
    p_b = p_a + expected_diff
    if not 0 < p_b < 1 or delta + expected_diff <= 0:
        raise ValueError("Ожидаемая разница должна быть меньше допустимого падения по модулю.")
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    n_a = math.ceil(z**2 * (p_a * (1 - p_a) + p_b * (1 - p_b) / ratio) / (delta + expected_diff) ** 2)
    n_b = math.ceil(ratio * n_a)
    return {"n_a": n_a, "n_b": n_b, "total": n_a + n_b, "margin_abs": delta,
            "threshold": p_a - delta}


def sample_size_noninferiority_means(sd: float, margin_abs: float, ratio: float = 1.0,
                                     alpha: float = 0.05, power: float = 0.8,
                                     expected_diff: float = 0.0) -> dict:
    """То же для средних (выручка на посетителя и т. п.): margin_abs — допустимое падение в единицах."""
    if not (sd > 0 and margin_abs > 0 and ratio > 0 and margin_abs + expected_diff > 0):
        raise ValueError("Нужны sd > 0, margin_abs > 0, ratio > 0 и ожидаемая разница > −margin.")
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    n_a = math.ceil(z**2 * sd**2 * (1 + 1 / ratio) / (margin_abs + expected_diff) ** 2)
    n_b = math.ceil(ratio * n_a)
    return {"n_a": n_a, "n_b": n_b, "total": n_a + n_b}


def noninferiority_test(diff: float, se: float, margin_abs: float, alpha: float = 0.05,
                        higher_is_better: bool = True) -> dict:
    """Проверка «не хуже» по любой оценке эффекта B − A и её стандартной ошибке
    (из two_prop_test, welch_test, ratio_delta_test, cuped_test).

    Вывод «не хуже», если граница одностороннего (1 − alpha) интервала не заходит за допустимое
    ухудшение: при higher_is_better нижняя граница > −margin_abs; для «дешевле — лучше»
    (CPA, CPL) верхняя граница < +margin_abs. Одновременно видно, не стал ли вариант
    значимо хуже (интервал целиком за нулём в плохую сторону).
    """
    if not (math.isfinite(diff) and se > 0 and margin_abs > 0):
        raise ValueError("Нужны конечная оценка, se > 0 и margin_abs > 0.")
    z = stats.norm.ppf(1 - alpha)
    lo, hi = diff - z * se, diff + z * se
    if higher_is_better:
        stat = (diff + margin_abs) / se
        ok, worse = lo > -margin_abs, hi < 0
    else:
        stat = (margin_abs - diff) / se
        ok, worse = hi < margin_abs, lo > 0
    p = float(stats.norm.sf(stat))
    if ok and not worse:
        verdict = "не хуже: ухудшение больше порога исключено"
    elif ok and worse:
        verdict = "не хуже порога, но значимо хуже контроля: ухудшение есть, хотя и меньше допустимого"
    elif worse:
        verdict = "значимо хуже контроля, и ухудшение больше порога не исключено"
    else:
        verdict = "данных мало: ухудшение больше порога не исключено"
    return {"diff": diff, "ci_one_sided": (lo, hi), "margin_abs": margin_abs,
            "noninferior": bool(ok), "significantly_worse": bool(worse), "p_value": p,
            "verdict": verdict}


def noninferiority_two_props(x_a: int, n_a: int, x_b: int, n_b: int, margin: float,
                             relative: bool = True, alpha: float = 0.05) -> dict:
    """«Не хуже» для конверсии: margin относительно p_a контроля (relative=True) или в долях.

    Порог считается от фактической конверсии контроля; если его задали в дизайне как
    фиксированное число (например, 6.8%), передайте relative=False и margin = p_a_план − 6.8%.
    """
    r = two_prop_test(x_a, n_a, x_b, n_b)
    delta = margin * r["p_a"] if relative else margin
    out = noninferiority_test(r["diff"], r["se"], delta, alpha, True)
    out.update({"p_a": r["p_a"], "p_b": r["p_b"], "threshold": r["p_a"] - delta})
    return out


# ======================================================================
# 5. Экономика
# ======================================================================

def break_even_lift(p_control: float, cost_per_reward: float, value_per_success: float,
                    pay_on_success: bool = True) -> float:
    """Минимальный абсолютный рост доли, при котором изменение окупается.

    pay_on_success=True: награду платят каждому, кто достиг цели, в том числе тем,
    кто достиг бы её и без награды: lift >= c * p_control / (V - c).
    pay_on_success=False: стоимость c платится за каждого участника группы: lift >= c / V.
    """
    c, v = cost_per_reward, value_per_success
    if pay_on_success:
        if v <= c:
            return float("inf")
        return c * p_control / (v - c)
    return c / v


# ======================================================================
# 6. Проверки результатов
# ======================================================================

def srm_check(observed: Sequence[int], expected_share: Sequence[float] | None = None) -> dict:
    """Sample ratio mismatch: хи-квадрат против плановых долей групп. Стоп при p < 0.001."""
    obs = _values(observed, "observed", min_n=2)
    if (obs < 0).any() or obs.sum() <= 0:
        raise ValueError("observed: нужны неотрицательные размеры групп с положительной суммой.")
    share = np.full(len(obs), 1 / len(obs)) if expected_share is None else _arr(expected_share)
    if len(share) != len(obs) or (share <= 0).any():
        raise ValueError("expected_share: по одной положительной доле на группу.")
    exp = share / share.sum() * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    return {"chi2": float(chi2), "p_value": float(p), "srm": bool(p < 0.001)}


def cluster_level_test(cluster_values_a: Sequence[float], cluster_values_b: Sequence[float]) -> dict:
    """Сравнение групп при рандомизации по кластерам: t-тест Уэлча по средним кластеров.

    Если кластеры сильно разного размера — лучше ratio_delta_test(сумма метрики, размер кластера).
    """
    a, b = _values(cluster_values_a, "кластеры A"), _values(cluster_values_b, "кластеры B")
    r = welch_test(a, b)
    out = {"diff": r["diff"], "ci": r["ci"], "t": r["t"], "p_value": r["p_value"]}
    if min(len(a), len(b)) < 10:
        out["warning"] = (f"Кластеров мало ({len(a)} и {len(b)}): t-интервал приблизителен, "
                          "проверьте перестановочным тестом.")
    return out


# ======================================================================
# 6a. Качество данных: провалы по дням, созревание, баланс, выбросы
# ======================================================================

def data_quality_report(dates: Sequence, n_a: Sequence[float], n_b: Sequence[float],
                        events_a: Sequence[float] | None = None,
                        events_b: Sequence[float] | None = None,
                        expected_share_b: float | Sequence[float] = 0.5, low_volume: float = 0.3,
                        alpha_day: float = 0.001, window: int = 3, *,
                        expected_start=None, expected_end=None) -> dict:
    """Дневная проверка данных теста: пропавшие дни, провалы объёма, SRM по дням и
    несимметричные провалы событий (сбой трекинга в одной группе).

    Вход — дневные агрегаты: дата, назначено в A и B, (необязательно) события в A и B
    (заявки, покупки) по дате события или назначения — одинаково для обеих групп.
    expected_share_b — плановая доля варианта: число или по значению на день (постепенная
    раскатка 10% → 20% → 50%), чтобы расширение трафика не принималось за сбой.

    Флаги дня:
    - missing_day — даты нет в ожидаемом календаре, включая границы expected_start / expected_end;
    - assignment_unknown / events_unknown — NaN или None хотя бы по одной группе;
    - low_volume — объём меньше low_volume × медианы (праздник, остановка кампаний, сбой);
    - srm_day — доля B в этот день отличается от плановой (p < alpha_day);
    - event_asymmetry — доля событий группы B в этот день не совпадает с общей по тесту
      (p < alpha_day). Постоянный эффект варианта не флагуется: сравнение идёт с общим
      соотношением, а не с равенством. Типичная причина — сломанный тег в одном варианте;
    - window_asymmetry — то же для окна из `window` подряд идущих дней: ловит сбой, который
      в каждый отдельный день слишком мал для флага.

    Флаг — повод проверить релизы, теги и логи за эти даты, а не автоматическое исключение:
    на 4 неделях данных случайный флаг бывает примерно в 1 тесте из 10.
    """
    d = np.asarray(dates, dtype="datetime64[D]")
    if d.ndim != 1 or not len(d) or np.isnat(d).any():
        raise ValueError("Нужен непустой ряд дневных дат без пропусков.")
    if not (0 < alpha_day < 1 and 0 < low_volume <= 1
            and isinstance(window, (int, np.integer)) and window > 0):
        raise ValueError("Проверьте плановую долю, пороги и длину окна в днях.")

    def daily_counts(values, name):
        counts = np.asarray(values, dtype=float)
        if counts.shape != d.shape:
            raise ValueError(f"{name}: нужно по одному счётчику на дату.")
        known = counts[~np.isnan(counts)]
        if not np.isfinite(known).all() or (known < 0).any() or (known != np.floor(known)).any():
            raise ValueError(f"{name}: нужны целые неотрицательные счётчики или NaN для пропусков.")
        return counts

    na_, nb_ = daily_counts(n_a, "n_a"), daily_counts(n_b, "n_b")
    if not (len(d) == len(na_) == len(nb_)):
        raise ValueError("dates, n_a, n_b должны быть одной длины.")
    if len(np.unique(d)) != len(d):
        raise ValueError("Даты повторяются: агрегируйте до одной строки на день.")
    order = np.argsort(d)
    d, na_, nb_ = d[order], na_[order], nb_[order]
    share = np.broadcast_to(np.asarray(expected_share_b, dtype=float), d.shape).copy()
    if share.shape != d.shape or ((share <= 0) | (share >= 1)).any():
        raise ValueError("expected_share_b: одно число или по доле на день, строго между 0 и 1.")
    share = share[order] if np.ndim(expected_share_b) else share
    if (events_a is None) != (events_b is None):
        raise ValueError("Передайте оба ряда событий или опустите оба.")
    has_events = events_a is not None
    if has_events:
        ea = daily_counts(events_a, "events_a")[order]
        eb = daily_counts(events_b, "events_b")[order]
    start = d[0] if expected_start is None else np.datetime64(expected_start, "D")
    end = d[-1] if expected_end is None else np.datetime64(expected_end, "D")
    if np.isnat(start) or np.isnat(end) or not start <= d[0] <= d[-1] <= end:
        raise ValueError("Ожидаемый диапазон должен включать наблюдаемые даты.")
    full = np.arange(start, end + np.timedelta64(1, "D"), dtype="datetime64[D]")
    missing = sorted(set(full.tolist()) - set(d.tolist()))
    tot = na_ + nb_
    complete_assign = np.isfinite(tot)
    known_tot = tot[complete_assign]
    med = float(np.median(known_tot)) if len(known_tot) else 0.0
    overall_srm = {"srm": None, "p_value": None, "chi2": None}
    if not missing and complete_assign.all() and known_tot.sum() > 0:
        exp_b = float((share * tot).sum() / tot.sum())
        overall_srm = srm_check([na_.sum(), nb_.sum()], [1 - exp_b, exp_b])
    rate_ratio = None
    if has_events:
        complete_events = complete_assign & np.isfinite(ea) & np.isfinite(eb) & (na_ > 0) & (nb_ > 0)
        if ea[complete_events].sum() > 0 and eb[complete_events].sum() > 0:
            rate_ratio = (eb[complete_events].sum() / nb_[complete_events].sum()) / (
                ea[complete_events].sum() / na_[complete_events].sum())
    rows = []
    for i in range(len(d)):
        flags = []
        if not complete_assign[i]:
            flags.append("assignment_unknown")
        elif tot[i] < low_volume * med:
            flags.append("low_volume")
        p_srm = float("nan")
        if tot[i] > 0:
            p_srm = float(stats.binomtest(int(round(nb_[i])), int(round(tot[i])), share[i]).pvalue)
            if p_srm < alpha_day:
                flags.append("srm_day")
        row = {"date": str(d[i]), "n_a": float(na_[i]), "n_b": float(nb_[i]), "p_srm": p_srm}
        if has_events:
            row.update({"events_a": float(ea[i]), "events_b": float(eb[i])})
            e = ea[i] + eb[i]
            if not (np.isfinite(ea[i]) and np.isfinite(eb[i])):
                flags.append("events_unknown")
            elif complete_events[i] and rate_ratio is not None and e > 0:
                pi = rate_ratio * nb_[i] / (rate_ratio * nb_[i] + na_[i])
                p_ev = float(stats.binomtest(int(round(eb[i])), int(round(e)), pi).pvalue)
                row["p_event_asymmetry"] = p_ev
                if p_ev < alpha_day:
                    flags.append("event_asymmetry")
            elif e == 0 and tot[i] > 0 and tot[i] >= low_volume * med:
                flags.append("no_events")
        row["flags"] = flags
        rows.append(row)
    if has_events and rate_ratio is not None and window > 1 and len(d) >= window:
        for i in range(len(d) - window + 1):
            sl = slice(i, i + window)
            if d[i + window - 1] - d[i] != np.timedelta64(window - 1, "D") or not complete_events[sl].all():
                continue
            e, nbw, naw = ea[sl].sum() + eb[sl].sum(), nb_[sl].sum(), na_[sl].sum()
            if e == 0 or naw == 0 or nbw == 0:
                continue
            pi = rate_ratio * nbw / (rate_ratio * nbw + naw)
            if stats.binomtest(int(round(eb[sl].sum())), int(round(e)), pi).pvalue < alpha_day:
                for r in rows[sl]:
                    if "event_asymmetry" not in r["flags"] and "window_asymmetry" not in r["flags"]:
                        r["flags"].append("window_asymmetry")
    flagged = [r for r in rows if r["flags"]]
    asym = [r["date"] for r in rows if {"srm_day", "event_asymmetry", "window_asymmetry"} & set(r["flags"])]
    advice = []
    if overall_srm["srm"]:
        advice.append("SRM по всему тесту: результатам не верим, ищем причину.")
    if asym:
        advice.append(f"Несимметричные дни ({', '.join(asym)}): вероятен сбой назначения или трекинга в одной "
                      "группе. Сверьте независимые логи. Сначала восстановите данные; если это невозможно, "
                      "отдельная оценка по полным когортам допустима лишь при обосновании независимости "
                      "исключения от назначенного варианта и результата.")
    if missing:
        advice.append(f"Нет данных за {len(missing)} дн.: уточните, сбой выгрузки это или реально не было трафика. "
                      "Не заполняйте нулями.")
    low = [r["date"] for r in rows if "low_volume" in r["flags"]]
    if low:
        advice.append("Дни с низким объёмом: сверьте факт остановки с полнотой журнала назначения.")
    unknown = [r["date"] for r in rows if {"assignment_unknown", "events_unknown"} & set(r["flags"])]
    if unknown:
        advice.append("Есть неизвестные счётчики по группам: запросите повторную загрузку и не заменяйте NaN нулём.")
    if known_tot.sum() == 0:
        advice.append("Нет подтверждённых назначений для SRM и оценки эффекта.")
    if not advice:
        advice.append("Дневных аномалий не найдено.")
    return {"days": rows, "flagged_days": flagged, "missing_days": [str(x) for x in missing],
            "overall_srm": overall_srm, "rate_ratio_b_to_a": rate_ratio, "advice": advice,
            "coverage_status": "incomplete" if missing or unknown else "complete",
            "unknown_days": unknown}


def mature_units(assign_dates: Sequence, data_cutoff, window_days: int,
                 treat: Sequence[int] | None = None) -> dict:
    """Созревание когорт по дням. data_cutoff — последний полностью закрытый день источника."""
    a = np.asarray(assign_dates, dtype="datetime64[D]")
    cutoff = np.datetime64(data_cutoff, "D")
    if a.ndim != 1 or not len(a) or np.isnat(a).any() or np.isnat(cutoff):
        raise ValueError("Нужны валидные даты назначения и дата полного среза.")
    if not isinstance(window_days, (int, np.integer)) or window_days < 0:
        raise ValueError("Окно наблюдения задаётся целым неотрицательным числом дней.")
    last = cutoff - np.timedelta64(window_days, "D")
    mask = a <= last
    out = {"mask": mask, "share_mature": float(mask.mean()), "n_mature": int(mask.sum()),
           "last_assignment_date_to_include": str(last)}
    if treat is not None:
        t = np.asarray(treat)
        if t.shape != a.shape or not np.isin(t, [0, 1]).all():
            raise ValueError("treat: один код 0/1 на дату назначения.")
        for name, arm in (("a", 0), ("b", 1)):
            group = mask[t == arm]
            out[f"n_mature_{name}"] = int(group.sum())
            out[f"share_mature_{name}"] = float(group.mean()) if group.size else None
    return out


def binary_missing_bounds(n_a: int, success_a: int, unknown_a: int,
                          n_b: int, success_b: int, unknown_b: int) -> dict:
    """Границы разницы B−A при неизвестных 0/1 исходах и известном назначении.

    Это идентификационные границы для реализованной выборки, без выборочной неопределённости.
    """
    def interval(n, success, unknown):
        if not all(isinstance(x, (int, np.integer)) for x in (n, success, unknown)):
            raise ValueError("Нужны целые счётчики.")
        if n <= 0 or min(success, unknown) < 0 or success + unknown > n:
            raise ValueError("Известные покупки и неизвестные исходы не могут превышать назначения.")
        return success / n, (success + unknown) / n

    lo_a, hi_a = interval(n_a, success_a, unknown_a)
    lo_b, hi_b = interval(n_b, success_b, unknown_b)
    return {"rate_a_bounds": (lo_a, hi_a), "rate_b_bounds": (lo_b, hi_b),
            "difference_bounds": (lo_b - hi_a, hi_b - lo_a)}


def balance_check(covariates: Mapping[str, Sequence[float]], treat: Sequence[int],
                  smd_threshold: float = 0.1) -> dict:
    """Проверка баланса групп по признакам ДО назначения и по расходам на назначенную единицу.

    Возвращает стандартизированную разницу средних (SMD) и p Уэлча. Флаг: |SMD| > порога
    или p < 0.001. При честной рандомизации дисбаланс — случайность (1 из 20 признаков
    будет с p < 0.05); сильный дисбаланс — повод искать баг назначения.
    Расход на назначенного пользователя при сплите после клика должен совпадать: CPC
    не зависит от того, какую страницу человек увидит потом.
    """
    rows = []
    for name, v in covariates.items():
        v = _values(v, name)
        t = _treat(treat, len(v))
        a, b = v[~t], v[t]
        sd = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        smd = (b.mean() - a.mean()) / sd if sd > 0 else 0.0
        p = welch_test(a, b)["p_value"] if sd > 0 else 1.0
        rows.append({"covariate": name, "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                     "smd": float(smd), "p_value": float(p),
                     "flag": bool(abs(smd) > smd_threshold or (p == p and p < 0.001))})
    return {"rows": rows, "any_flag": any(r["flag"] for r in rows)}


def winsorize(values: Sequence[float], upper_q: float = 0.99, lower_q: float | None = None,
              reference: Sequence[float] | None = None) -> dict:
    """Ограничение выбросов (крупные B2B-сделки, оптовые заказы, боты с сотней заявок).

    Порог считается по reference (данные до теста) или по объединённым группам — никогда
    отдельно по группам. Квантиль фиксируется в дизайне до результатов. Показывайте
    результат и с ограничением, и без: если вывод держится на одном заказе — это вывод.
    Для метрик с большой долей нулей (выручка на посетителя) считайте квантиль по ненулевым:
    передайте reference=values[values > 0].
    """
    v = _values(values, "values", 1)
    ref = v if reference is None else _values(reference, "reference", 1)
    if len(ref) * (1 - upper_q) < 5:
        raise ValueError(
            f"Квантиль {upper_q} по {len(ref)} значениям опирается на < 5 наблюдений выше порога, "
            "и сам выброс попадает в расчёт порога. Возьмите квантиль ниже "
            f"(не выше {1 - 5 / len(ref):.3f}) или порог по данным до теста.")
    hi = float(np.quantile(ref, upper_q))
    lo = float(np.quantile(ref, lower_q)) if lower_q is not None else -math.inf
    capped = np.clip(v, lo, hi)
    return {"values": capped, "upper_cap": hi, "lower_cap": lo if lower_q is not None else None,
            "n_capped": int((v > hi).sum() + (v < lo).sum()),
            "share_of_total_removed": float((v.sum() - capped.sum()) / v.sum()) if v.sum() else 0.0}


# ======================================================================
# 7. Уменьшение дисперсии
# ======================================================================

def cuped(y: Sequence[float], x: Sequence[float]) -> dict:
    """CUPED: y_adj = y − θ(x − x̄), x — ковариата до теста. θ — по объединённым группам.

    Затем сравнивайте y_adj между группами (или сразу используйте cuped_test).
    """
    y, x = _values(y, "y"), _values(x, "x (до теста)")
    if len(x) != len(y):
        raise ValueError("y и x должны быть одной длины (одна строка = одна единица).")
    vx = np.var(x, ddof=1)
    if vx == 0:
        return {"y_adj": y.copy(), "theta": 0.0, "variance_reduction": 0.0,
                "note": "x без разброса: корректировка ничего не даёт."}
    theta = np.cov(x, y, ddof=1)[0, 1] / vx
    y_adj = y - theta * (x - x.mean())
    rho = np.corrcoef(x, y)[0, 1] if np.var(y) > 0 else 0.0
    return {"y_adj": y_adj, "theta": float(theta), "variance_reduction": float(rho**2)}


def cuped_test(y: Sequence[float], x: Sequence[float], treat: Sequence[int],
               conf: float = 0.95) -> dict:
    """CUPED-тест: y — метрика в тесте, x — та же или близкая метрика до теста,
    treat — 0 (контроль) / 1 (вариант). Возвращает Welch на скорректированной метрике
    и для сравнения — без корректировки.

    Пропуски в x (новые пользователи без истории) допустимы: тогда используется регрессия
    Лина с двумя ковариатами — x, заполненный средним, и индикатор «истории нет».
    Это стандартный способ не выбрасывать новых пользователей. Пропуски в y не допускаются.
    """
    y = _values(y, "y")
    t = _treat(treat, len(y))
    x = np.asarray(x, dtype=float).ravel()
    if len(x) != len(y):
        raise ValueError("y и x должны быть одной длины (одна строка = одна единица).")
    miss = ~np.isfinite(x)
    if miss.any():
        if miss.all():
            raise ValueError("x: истории нет ни у кого — CUPED невозможен, используйте cupac_test.")
        xf = np.where(miss, x[~miss].mean(), x)
        r = lin_test(y, t.astype(int), np.column_stack([xf, miss.astype(float)]), conf)
        r.update({"method": "lin+missing_indicator", "share_missing_x": float(miss.mean()),
                  "share_missing_x_a": float(miss[~t].mean()), "share_missing_x_b": float(miss[t].mean())})
        return r
    c = cuped(y, x)
    adj = welch_test(c["y_adj"][~t], c["y_adj"][t], conf)
    raw = welch_test(y[~t], y[t], conf)
    vr = 1 - (adj["se"] / raw["se"]) ** 2 if raw["se"] > 0 else 0.0
    adj.update({"theta": c["theta"], "variance_reduction": vr, "method": "cuped",
                "unadjusted": {k: raw[k] for k in ("diff", "ci", "se", "p_value")}})
    adj.update(_relative_to_control(adj["diff"], adj["se"], y[~t], conf, max(vr, 0.0)))
    return adj


def _relative_to_control(diff: float, se_diff: float, y_control: np.ndarray, conf: float,
                         variance_reduction: float = 0.0) -> dict:
    """Относительный эффект diff / mean_control с учётом неопределённости среднего контроля
    (дельта-метод; ковариацию diff и среднего контроля учитываем через −var(mean_a))."""
    ma = float(y_control.mean())
    nan = float("nan")
    if ma <= 0 or not math.isfinite(se_diff):
        return {"relative_lift": nan, "relative_ci": (nan, nan)}
    var_ma = y_control.var(ddof=1) / len(y_control)
    rel = diff / ma
    # Var(D/M) ≈ Var(D)/M² + D²Var(M)/M⁴ − 2D·Cov(D,M)/M³, D = Mb_adj − Ma_adj, M = Ma.
    # Cov(D, M) = −Cov(Ma_adj, Ma) ≈ −Var(M)·(1 − снятая доля дисперсии).
    c = var_ma * (1 - variance_reduction)
    var_rel = se_diff**2 / ma**2 + diff**2 * var_ma / ma**4 + 2 * diff * c / ma**3
    se_rel = math.sqrt(max(var_rel, 0.0))
    z = _z(conf)
    return {"relative_lift": rel, "relative_ci": (rel - z * se_rel, rel + z * se_rel)}


def _ols_hc2(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS с робастной ковариацией HC2. Возвращает (beta, cov)."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    w = resid**2 / np.clip(1 - h, 1e-12, None)
    meat = (X * w[:, None]).T @ X
    return beta, XtX_inv @ meat @ XtX_inv


def lin_test(y: Sequence[float], treat: Sequence[int], X: Sequence | np.ndarray,
             conf: float = 0.95) -> dict:
    """Регрессионная корректировка Лина (2013): y ~ T + Xc + T·Xc, Xc — центрированные
    ковариаты до теста, робастные ошибки HC2. Несколько ковариат сразу (история, источник
    трафика, страна, размер компании). Не хуже простого сравнения даже при плохой модели.
    """
    y = _values(y, "y")
    t = _treat(treat, len(y)).astype(float)
    X = _arr(X)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] != len(y):
        raise ValueError("X: число строк не совпадает с метрикой.")
    if not np.isfinite(X).all():
        raise ValueError("X: есть пропуски. Заполните их и добавьте индикатор пропуска отдельной колонкой "
                         "(так делает cuped_test), или используйте cupac_test — бустинг понимает пропуски.")
    if X.shape[1] * 2 + 2 > len(y) / 10:
        raise ValueError("Слишком много ковариат для такой выборки (нужно ≥ 10 наблюдений на параметр).")
    Xc = X - X.mean(axis=0)
    D = np.column_stack([np.ones_like(y), t, Xc, Xc * t[:, None]])
    beta, cov = _ols_hc2(D, y)
    est, se = float(beta[1]), float(math.sqrt(cov[1, 1]))
    df = len(y) - D.shape[1]
    tc = stats.t.ppf(1 - (1 - conf) / 2, df)
    p = 2 * stats.t.sf(abs(est / se), df)
    raw = welch_test(y[t == 0], y[t == 1], conf)
    vr = 1 - (se / raw["se"]) ** 2 if raw["se"] > 0 else 0.0
    out = {"diff": est, "ci": (est - tc * se, est + tc * se), "se": se, "p_value": float(p),
           "variance_reduction": vr, "method": "lin",
           "unadjusted": {k: raw[k] for k in ("diff", "ci", "se", "p_value")}}
    out.update(_relative_to_control(est, se, y[t == 0], conf, max(vr, 0.0)))
    return out


def post_stratification_test(y: Sequence[float], treat: Sequence[int], strata: Sequence,
                             conf: float = 0.95) -> dict:
    """Пост-стратификация: эффект в каждой страте (страна, источник трафика, сегмент
    компании), взвешенный по доле страты во всей выборке. Страты — признаки ДО теста.
    """
    y = _values(y, "y")
    t = _treat(treat, len(y))
    s = _labels(strata, len(y), "strata")
    n = len(y)
    est, var = 0.0, 0.0
    rows = []
    for lvl in np.unique(s):
        m = s == lvl
        ya, yb = y[m & ~t], y[m & t]
        if len(ya) < 2 or len(yb) < 2:
            raise ValueError(f"В страте {lvl!r} меньше 2 наблюдений в группе — объедините мелкие страты "
                             "(например, в «прочее») до анализа.")
        w = m.sum() / n
        d = yb.mean() - ya.mean()
        v = ya.var(ddof=1) / len(ya) + yb.var(ddof=1) / len(yb)
        est += w * d
        var += w**2 * v
        rows.append({"stratum": lvl, "weight": float(w), "diff": float(d), "n_a": len(ya), "n_b": len(yb)})
    se = math.sqrt(var)
    z = _z(conf)
    raw = welch_test(y[~t], y[t], conf)
    if se == 0:
        raise ValueError("Внутри всех страт нет разброса: интервал не определён.")
    vr = 1 - (se / raw["se"]) ** 2 if raw["se"] > 0 else 0.0
    out = {"diff": float(est), "ci": (est - z * se, est + z * se), "se": se,
           "p_value": float(2 * stats.norm.sf(abs(est / se))), "method": "post_stratification",
           "variance_reduction": vr, "strata": rows,
           "unadjusted": {k: raw[k] for k in ("diff", "ci", "se", "p_value")}}
    out.update(_relative_to_control(float(est), se, y[~t], conf, max(vr, 0.0)))
    return out


def cupac_test(y: Sequence[float], X_pre: Sequence | np.ndarray, treat: Sequence[int],
               n_folds: int = 5, model: str = "auto", seed: int = 0, conf: float = 0.95) -> dict:
    """CUPAC: ML-прогноз метрики по признакам ДО теста используется как ковариата CUPED.

    Прогноз строится кросс-фиттингом (модель не видит наблюдение, для которого прогнозирует),
    признак treat в модель не передаётся. model: "auto" (градиентный бустинг sklearn, если есть,
    иначе линейная), "gbm", "linear". Полезен, когда история метрики слабая или её нет
    (новые лиды), но есть много признаков: источник, кампания, устройство, отрасль, размер.
    """
    y = _values(y, "y")
    X = _arr(X_pre)
    if X.ndim == 1:
        X = X[:, None]
    if X.shape[0] != len(y):
        raise ValueError("X_pre: число строк не совпадает с метрикой.")
    t = _treat(treat, len(y)).astype(int)
    if len(y) < 50 * n_folds:
        raise ValueError(f"CUPAC на {len(y)} наблюдениях ненадёжен (нужно ≥ {50 * n_folds}); "
                         "используйте cuped_test, lin_test или без корректировки.")
    if np.isinf(X).any():
        raise ValueError("X_pre: бесконечные значения.")
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(y)) % n_folds
    pred = np.empty_like(y)

    use_gbm = model in ("auto", "gbm")
    if use_gbm:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError:
            if model == "gbm":
                raise
            use_gbm = False
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        if use_gbm:
            m = HistGradientBoostingRegressor(random_state=seed, max_iter=200)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        else:
            # линейная модель: пропуски признаков → среднее обучающей части + индикаторы пропуска
            mu = np.nanmean(X[tr], axis=0)
            mu = np.where(np.isfinite(mu), mu, 0.0)

            def prep(Z):
                miss = ~np.isfinite(Z)
                return np.column_stack([np.ones(len(Z)), np.where(miss, mu, Z), miss.astype(float)])
            beta = np.linalg.lstsq(prep(X[tr]), y[tr], rcond=None)[0]
            pred[te] = prep(X[te]) @ beta
    r = cuped_test(y, pred, t, conf)
    r["model"] = "gbm" if use_gbm else "linear"
    r["prediction_r2"] = float(1 - np.var(y - pred) / np.var(y))
    return r


def compare_adjustments(y: Sequence[float], treat: Sequence[int],
                        x_pre: Sequence[float] | None = None,
                        X: Sequence | np.ndarray | None = None,
                        strata: Sequence | None = None,
                        include_cupac: bool = True) -> dict:
    """Считает все доступные корректировки и рекомендует одну.

    Возвращает таблицу (метод → эффект, интервал, SE, снятая дисперсия) и рекомендацию.
    Выбор метода фиксируйте в дизайне ДО результатов; эта функция — для дизайна на
    исторических данных (A/A) или для прозрачного отчёта, а не для поиска «значимого» метода.
    """
    y = _values(y, "y")
    t = _treat(treat, len(y)).astype(int)
    out = {"naive": welch_test(y[t == 0], y[t == 1])}
    skipped = {}

    def attempt(name, fn):
        try:
            out[name] = fn()
        except ValueError as e:  # метод неприменим к этим данным — сообщаем, а не падаем
            skipped[name] = str(e)

    if x_pre is not None:
        attempt("cuped", lambda: cuped_test(y, x_pre, t))
    covs = []
    if x_pre is not None:
        xp = _arr(x_pre).ravel()
        miss = ~np.isfinite(xp)
        if not miss.all():
            covs.append(np.where(miss, xp[~miss].mean(), xp)[:, None])
            if miss.any():
                covs.append(miss.astype(float)[:, None])
    if X is not None:
        Xa = _arr(X)
        covs.append(Xa[:, None] if Xa.ndim == 1 else Xa)
    if covs:
        C = np.column_stack(covs)
        attempt("lin", lambda: lin_test(y, t, C))
        if include_cupac and X is not None:
            attempt("cupac", lambda: cupac_test(y, C, t))
    if strata is not None:
        attempt("post_stratification", lambda: post_stratification_test(y, t, strata))
    table = []
    base_se = out["naive"]["se"]
    for k, r in out.items():
        table.append({"method": k, "diff": r["diff"], "ci": r["ci"], "se": r["se"],
                      "variance_reduction": 1 - (r["se"] / base_se) ** 2, "p_value": r["p_value"]})
    best = min(table, key=lambda r: r["se"])
    if best["variance_reduction"] < 0.05:
        rec = "naive: корректировки снимают < 5% дисперсии, проще сравнивать как есть."
    else:
        rec = (f"{best['method']}: снимает {best['variance_reduction']:.0%} дисперсии "
               f"(нужная выборка меньше примерно на столько же процентов). Зафиксируйте метод в дизайне.")
    return {"table": table, "recommendation": rec, "skipped": skipped}


# ======================================================================
# 8. Множественные сравнения
# ======================================================================

def bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Бонферрони (FWER). True = отвергаем нулевую гипотезу."""
    m = len(p_values)
    return [p <= alpha / m for p in p_values]


def holm(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Поправка Холма (контроль FWER). True = отвергаем нулевую гипотезу."""
    m = len(p_values)
    order = np.argsort(p_values)
    reject = [False] * m
    for rank, idx in enumerate(order):
        if p_values[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject


def benjamini_hochberg(p_values: Sequence[float], q: float = 0.05) -> list[bool]:
    """Поправка Бенджамини–Хохберга (контроль FDR). True = отвергаем нулевую гипотезу."""
    m = len(p_values)
    order = np.argsort(p_values)
    max_rank = -1
    for rank, idx in enumerate(order, start=1):
        if p_values[idx] <= rank / m * q:
            max_rank = rank
    reject = [False] * m
    for rank, idx in enumerate(order, start=1):
        if rank <= max_rank:
            reject[idx] = True
    return reject


def adjust_pvalues(p_values: Sequence[float], method: str = "holm") -> list[float]:
    """Скорректированные p-value: "bonferroni", "holm", "bh" (Бенджамини–Хохберг), "by"
    (Бенджамини–Иекутиели, при произвольной зависимости метрик). Сравнивайте с α как обычно.
    """
    p = _arr(p_values).ravel()
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("p-value должны быть числами от 0 до 1 без пропусков (неоценённые метрики уберите явно).")
    m = len(p)
    order = np.argsort(p)
    ps = p[order]
    if method == "bonferroni":
        adj = np.minimum(ps * m, 1)
    elif method == "holm":
        adj = np.minimum(np.maximum.accumulate(ps * (m - np.arange(m))), 1)
    elif method in ("bh", "by"):
        c = np.sum(1 / np.arange(1, m + 1)) if method == "by" else 1.0
        raw = ps * m * c / np.arange(1, m + 1)
        adj = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1)
    else:
        raise ValueError("method: bonferroni | holm | bh | by")
    out = np.empty(m)
    out[order] = adj
    return out.tolist()


def segment_effects(y: Sequence[float], treat: Sequence[int], segment: Sequence,
                    method: str = "holm", conf: float = 0.95, min_n: int = 30) -> dict:
    """Эффект по сегментам с поправкой на множественность и тест неоднородности.

    Тест неоднородности (Q Кокрена): различаются ли эффекты между сегментами сильнее,
    чем позволяет случай. Если p_heterogeneity большой — «эффект в одном сегменте» скорее шум.
    y — непрерывная или 0/1 метрика на пользователя. Сегменты, где в какой-то группе
    меньше min_n единиц или нет разброса, не оцениваются (попадают в skipped): их «эффект» — шум.
    Сегмент — признак ДО назначения (источник, страна, размер компании), не поведение в тесте.
    """
    y = _values(y, "y")
    t = _treat(treat, len(y))
    s = _labels(segment, len(y), "segment")
    rows, skipped = [], []
    for lvl in np.unique(s):
        m = s == lvl
        na, nb = int((m & ~t).sum()), int((m & t).sum())
        if min(na, nb) < max(min_n, 2):
            skipped.append({"segment": lvl, "n_a": na, "n_b": nb, "reason": f"меньше {min_n} в группе"})
            continue
        r = welch_test(y[m & ~t], y[m & t], conf)
        if not r["se"] > 0:
            skipped.append({"segment": lvl, "n_a": na, "n_b": nb, "reason": "нет разброса"})
            continue
        rows.append({"segment": lvl, "n_a": r["n_a"], "n_b": r["n_b"], "diff": r["diff"],
                     "ci": r["ci"], "se": r["se"], "p_value": r["p_value"]})
    if not rows:
        return {"segments": [], "skipped": skipped, "method": method,
                "q_statistic": float("nan"), "p_heterogeneity": float("nan")}
    adj = adjust_pvalues([r["p_value"] for r in rows], method)
    for r, a in zip(rows, adj):
        r["p_adjusted"] = a
    w = np.array([1 / r["se"] ** 2 for r in rows])
    d = np.array([r["diff"] for r in rows])
    pooled = (w * d).sum() / w.sum()
    q = float((w * (d - pooled) ** 2).sum())
    p_het = float(stats.chi2.sf(q, len(rows) - 1)) if len(rows) > 1 else float("nan")
    return {"segments": rows, "skipped": skipped, "method": method, "q_statistic": q,
            "p_heterogeneity": p_het}


# ======================================================================
# 9. Последовательные тесты
# ======================================================================

def msprt_test(diff: float, var: float, tau: float, alpha: float = 0.05) -> dict:
    """Одна проверка mSPRT (Johari et al., 2017), нормальная смесь N(0, τ²) по эффекту.

    diff — текущая оценка эффекта (B − A), var — её дисперсия (se²), tau — масштаб
    ожидаемого эффекта (разумно: MDE в тех же единицах). Возвращает отношение
    правдоподобия Λ, «мгновенный» always-valid p = min(1, 1/Λ) и anytime-valid интервал.
    Для серии проверок используйте msprt_sequence: p-value берётся как минимум по времени.
    """
    if not (var > 0 and math.isfinite(var) and tau > 0 and math.isfinite(diff)):
        raise ValueError("mSPRT: нужны конечная оценка, дисперсия > 0 и tau > 0.")
    t2 = tau**2
    log_lam = 0.5 * math.log(var / (var + t2)) + t2 * diff**2 / (2 * var * (var + t2))
    p = min(1.0, math.exp(-log_lam)) if log_lam < 700 else 0.0
    half = math.sqrt(var * (var + t2) / t2 * (2 * math.log(1 / alpha) + math.log((var + t2) / var)))
    return {"lambda": math.exp(min(log_lam, 700)), "p_value": p,
            "ci": (diff - half, diff + half), "reject": p <= alpha}


def msprt_sequence(diffs: Sequence[float], variances: Sequence[float], tau: float,
                   alpha: float = 0.05, n_per_arm: Sequence[float] | None = None,
                   min_n: int = 200) -> list[dict]:
    """Серия проверок mSPRT (например, ежедневно, накопительно с начала теста).

    p_value — always-valid (неубывающая уверенность: минимум по всем прошлым проверкам);
    ci — пересечение всех прошлых anytime-valid интервалов. Останавливаться можно в любой
    момент, когда p ≤ α, и ошибка первого рода остаётся ≤ α.

    n_per_arm — размер меньшей группы на каждой проверке. Проверки, где он меньше min_n,
    показываются, но не учитываются: на малых n оценка дисперсии шумная и гарантия mSPRT
    (она выведена для корректно заданной модели накопленной информации) нарушается.
    Минимальный n сам по себе не доказывает применимость данного процесса к подстановочным
    дисперсиям конверсии, CPA или выручки. Пропуск повреждённых дней требует проверки
    протокола и независимости пропуска от результата.
    """
    diffs, variances = list(diffs), list(variances)
    if len(diffs) != len(variances) or (n_per_arm is not None and len(n_per_arm) != len(diffs)):
        raise ValueError("diffs, variances и n_per_arm должны быть одной длины.")
    out, p_run = [], 1.0
    lo, hi = -math.inf, math.inf
    for i, (d, v) in enumerate(zip(diffs, variances), start=1):
        if n_per_arm is not None and n_per_arm[i - 1] < min_n:
            out.append({"look": i, "diff": d, "se": math.sqrt(v) if v > 0 else float("nan"),
                        "p_value": p_run, "ci": (lo, hi), "reject": False,
                        "note": f"меньше {min_n} в группе: проверка не учитывается"})
            continue
        r = msprt_test(d, v, tau, alpha)
        p_run = min(p_run, r["p_value"])
        lo, hi = max(lo, r["ci"][0]), min(hi, r["ci"][1])
        out.append({"look": i, "diff": d, "se": math.sqrt(v), "p_value": p_run,
                    "ci": (lo, hi), "reject": p_run <= alpha})
    return out


def _alpha_spent(t: float, alpha: float, spending: str) -> float:
    # Двусторонний симметричный дизайн: α/2 на каждую сторону (как test.type=2 в gsDesign/rpact).
    if spending == "obf":  # Lan–DeMets, тип O'Brien–Fleming
        a1 = alpha / 2
        return float(2 * (2 - 2 * stats.norm.cdf(stats.norm.ppf(1 - a1 / 2) / math.sqrt(t))))
    if spending == "pocock":  # Lan–DeMets, тип Pocock
        return float(alpha * math.log(1 + (math.e - 1) * t))
    raise ValueError("spending: obf | pocock")


def _gsd_crossing(bounds_z: Sequence[float], t: Sequence[float], drift: float = 0.0,
                  grid: int = 2001) -> list[float]:
    """Вероятности первого пересечения двусторонних границ на каждой проверке
    (численное интегрирование рекурсии Армитиджа–Макферсона–Роу)."""
    probs = []
    s_grid, dens = None, None
    t_prev = 0.0
    for k, (c, tk) in enumerate(zip(bounds_z, t)):
        b = c * math.sqrt(tk)  # граница на шкале S = Z·√t
        dt = tk - t_prev
        sd = math.sqrt(dt)
        if k == 0:
            cross = 2 * stats.norm.sf(b / sd) if drift == 0 else (
                stats.norm.sf((b - drift * dt) / sd) + stats.norm.cdf((-b - drift * dt) / sd))
            s_new = np.linspace(-b, b, grid)
            dens_new = stats.norm.pdf((s_new - drift * dt) / sd) / sd
        else:
            w = np.full(len(s_grid), s_grid[1] - s_grid[0])
            w[0] = w[-1] = w[0] / 2
            fw = dens * w
            mu = s_grid + drift * dt
            stay = stats.norm.cdf((b - mu) / sd) - stats.norm.cdf((-b - mu) / sd)
            cross = float(np.sum(fw * (1 - stay)))
            s_new = np.linspace(-b, b, grid)
            dens_new = (stats.norm.pdf((s_new[:, None] - mu[None, :]) / sd) / sd) @ fw
        probs.append(float(cross))
        s_grid, dens, t_prev = s_new, dens_new, tk
    return probs


def gsd_boundaries(looks: int | Sequence[float] = 3, alpha: float = 0.05,
                   spending: str = "obf") -> dict:
    """Границы группового последовательного дизайна (Lan–DeMets alpha spending), двусторонние.

    looks — число равных проверок или доли информации (например [0.33, 0.66, 1.0]).
    spending — "obf" (строгие ранние границы, почти без потерь в конце) или "pocock".
    Возвращает z-границы и номинальные p-value: на проверке k останавливаемся,
    если |z| ≥ z_k (p ≤ nominal_p_k).
    """
    if isinstance(looks, int):
        if looks < 1:
            raise ValueError("looks ≥ 1")
        t = [i / looks for i in range(1, looks + 1)]
    else:
        t = [float(x) for x in looks]
    if not t or abs(t[-1] - 1) > 1e-9 or any(b <= a for a, b in zip(t, t[1:])) or t[0] <= 0:
        raise ValueError("Доли информации должны строго возрастать в (0, 1] и заканчиваться 1.0. "
                         "Если фактическая проверка пришлась не на плановую долю, пересчитайте границы "
                         "с фактическими долями (alpha spending это допускает).")
    bounds: list[float] = []
    spent_prev = 0.0
    for k, tk in enumerate(t):
        target = _alpha_spent(tk, alpha, spending) - spent_prev
        if k == 0:
            c = float(stats.norm.isf(target / 2))
        else:
            def f(c):
                return _gsd_crossing(bounds + [c], t[: k + 1])[-1] - target
            c = optimize.brentq(f, 0.5, 12)
        bounds.append(c)
        spent_prev += target
    return {"info_fractions": t, "z_bounds": bounds,
            "nominal_p": [float(2 * stats.norm.sf(c)) for c in bounds],
            "cumulative_alpha": [_alpha_spent(x, alpha, spending) for x in t]}


def gsd_sample_inflation(looks: int | Sequence[float] = 3, alpha: float = 0.05,
                         power: float = 0.8, spending: str = "obf") -> float:
    """Во сколько раз максимальная выборка GSD больше выборки фиксированного теста
    при той же мощности (умножьте sample_size_* на это число)."""
    g = gsd_boundaries(looks, alpha, spending)
    t, c = g["info_fractions"], g["z_bounds"]

    def pw(theta):
        return sum(_gsd_crossing(c, t, drift=theta)) - power
    theta = optimize.brentq(pw, 0.5, 10)
    fixed = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float((theta / fixed) ** 2)


# ======================================================================
# 10. Сплит, проверка критерия на симуляциях, непараметрика, бакеты
#     (дополнения после сверки с курсом ШАД A/B Week, github.com/dakhakimova/YSDA_ABweek)
# ======================================================================

def false_positive_risk(alpha: float = 0.05, power: float = 0.8, prior: float = 0.1) -> dict:
    """Какая доля «значимых» результатов окажется ложной при данной доле работающих идей.

    prior — доля гипотез, которые на самом деле работают (в зрелом продукте часто 10–30%).
    При alpha 5%, мощности 80% и prior 10% каждый третий «прокрас» — ложный.
    Считается для двустороннего теста без подглядываний; с подглядываниями доля выше.
    """
    if not (0 < alpha < 1 and 0 < power < 1 and 0 < prior < 1):
        raise ValueError("alpha, power и prior должны быть в (0, 1).")
    true_pos = power * prior
    false_pos = alpha * (1 - prior)
    ppv = true_pos / (true_pos + false_pos)
    return {"prob_effect_real": float(ppv), "false_positive_risk": float(1 - ppv),
            "share_significant": float(true_pos + false_pos)}


def hash_split(ids: Sequence, salt: str, share_b: float = 0.5, n_buckets: int = 100) -> dict:
    """Детерминированный сплит по хешу sha1(salt:id): пользователь всегда попадает в одну группу,
    на любом устройстве и сервере, без хранения таблицы назначений.

    - salt — новая для каждого эксперимента (например, «banner_quiz_2026_12»). С одной солью
      группы разных тестов совпадают, и эффект прошлого теста переносится в новый.
    - id — тот, что стабилен на всём пути до метрики (user_id, а не cookie, если заявка
      привязывается к пользователю).
    - bucket (0..n_buckets−1) нужен для постепенной раскатки: B = бакеты < share_b·n_buckets,
      при увеличении доли пользователи из B остаются в B.
    Возвращает group (0 — A, 1 — B), bucket и проверку SRM на полученном сплите.
    """
    import hashlib
    if not salt:
        raise ValueError("Нужна непустая соль эксперимента.")
    if not (0 < share_b < 1) or n_buckets < 2:
        raise ValueError("Нужно 0 < share_b < 1 и n_buckets ≥ 2.")
    ids = list(ids)
    if not ids:
        raise ValueError("Пустой список id.")
    u = np.array([int(hashlib.sha1(f"{salt}:{i}".encode("utf-8")).hexdigest()[:15], 16) / 16**15
                  for i in ids])
    group = (u < share_b).astype(int)
    bucket = np.floor(u * n_buckets).astype(int)
    out = {"group": group, "bucket": bucket, "share_b_observed": float(group.mean())}
    if 0 < group.sum() < len(group):
        out["srm"] = srm_check([int(len(group) - group.sum()), int(group.sum())], [1 - share_b, share_b])
    if abs(share_b * n_buckets - round(share_b * n_buckets)) > 1e-9:
        out["note"] = "share_b·n_buckets не целое: граница групп проходит внутри бакета."
    return out


def pvalue_uniformity(p_values: Sequence[float], alpha: float = 0.05) -> dict:
    """Проверка, что критерий честный: на A/A p-value должны быть равномерны на [0, 1],
    а доля p < alpha — около alpha.

    Возвращает долю ложных срабатываний с интервалом Уилсона и тест Колмогорова–Смирнова
    на равномерность. Дискретные критерии (Фишер, малые доли) дают неравномерные p
    «по построению»: для них смотрите только на долю срабатываний (она должна быть ≤ alpha).
    """
    p = _values(p_values, "p_values", 20)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("p-value должны лежать в [0, 1].")
    k, n = int((p < alpha).sum()), len(p)
    lo, hi = wilson_ci(k, n)
    ks = stats.kstest(p, "uniform")
    fpr = k / n
    if lo > alpha:
        verdict = "Критерий ошибается чаще заявленного alpha: на таких данных им пользоваться нельзя."
    elif hi < alpha:
        verdict = "Критерий консервативен: ошибается реже alpha, но теряет мощность."
    else:
        verdict = "Доля ложных срабатываний согласуется с alpha."
    return {"false_positive_rate": fpr, "fpr_ci": (lo, hi), "n_sims": n,
            "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "valid": bool(lo <= alpha), "verdict": verdict}


def aa_simulation(data, test: Callable, n_sims: int = 1000, share_b: float = 0.5,
                  alpha: float = 0.05, effect: float = 0.0,
                  inject: Callable | None = None, seed: int = 0) -> dict:
    """Синтетические A/A- и A/B-тесты на исторических данных: проверка критерия до запуска.

    data — массив (n,) или (n, k): одна строка = одна единица рандомизации за период,
        похожий на тест (например, столбцы num и den для метрики-отношения).
    test — функция test(data_a, data_b) → p-value (или dict с ключом p_value).
    effect — относительный эффект, который умножает первый столбец группы B (выручка, сумма).
        Для 0/1-метрик умножение не годится: передайте inject(data_b, rng) → data_b.
    effect = 0 и inject = None → A/A: ответ — честен ли критерий (pvalue_uniformity).
    Иначе → A/B: ответ — мощность критерия на ваших данных при таком эффекте.

    Так проверяют, что выбранный критерий не врёт на тяжёлых хвостах, повторных событиях
    и выбросах именно ваших данных, а также сравнивают мощность двух критериев.
    """
    d = np.asarray(data, dtype=float)
    if d.ndim not in (1, 2) or len(d) < 20:
        raise ValueError("data: массив (n,) или (n, k), n ≥ 20.")
    if not np.isfinite(d).all():
        raise ValueError("data: есть пропуски или бесконечности — решите их до симуляции.")
    if not 0 < share_b < 1 or n_sims < 20:
        raise ValueError("Нужно 0 < share_b < 1 и n_sims ≥ 20.")
    if effect and inject is None:
        first = d if d.ndim == 1 else d[:, 0]
        if set(np.unique(first).tolist()) <= {0.0, 1.0}:
            raise ValueError("Первый столбец 0/1: умножение на (1 + effect) бессмысленно, передайте inject.")
    rng = np.random.default_rng(seed)
    n = len(d)
    n_b = int(round(n * share_b))
    pvals = np.empty(n_sims)
    for i in range(n_sims):
        perm = rng.permutation(n)
        da, db = d[perm[n_b:]].copy(), d[perm[:n_b]].copy()
        if inject is not None:
            db = inject(db, rng)
        elif effect:
            if db.ndim == 1:
                db = db * (1 + effect)
            else:
                db[:, 0] = db[:, 0] * (1 + effect)
        r = test(da, db)
        pvals[i] = r["p_value"] if isinstance(r, Mapping) else float(r)
    if not np.isfinite(pvals).all():
        raise ValueError(f"Критерий вернул NaN в {int((~np.isfinite(pvals)).sum())} симуляциях.")
    if effect == 0 and inject is None:
        out = pvalue_uniformity(pvals, alpha)
        out["mode"] = "A/A"
    else:
        k = int((pvals < alpha).sum())
        out = {"mode": "A/B", "power": k / n_sims, "power_ci": wilson_ci(k, n_sims), "n_sims": n_sims}
    out["p_values"] = pvals
    return out


def mann_whitney_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """Манн–Уитни и Колмогоров–Смирнов: «сдвинулось ли распределение», а не «изменилось ли среднее».

    prob_b_greater = P(B > A) + ½·P(B = A): 0.5 — нет сдвига. Манн–Уитни может быть значим
    при неизменной выручке на пользователя и незначим при её росте (рост дают редкие крупные
    сделки). Поэтому решения о деньгах принимайте по welch_test / bootstrap_test, а этот тест —
    как дополнительный взгляд на форму распределения (время до заявки, глубина просмотра).
    При большой доле нулей (выручка на посетителя) тест в основном сравнивает конверсию.
    """
    a, b = _values(a, "группа A"), _values(b, "группа B")
    mw = stats.mannwhitneyu(b, a, alternative="two-sided")
    ks = stats.ks_2samp(b, a)
    return {"prob_b_greater": float(mw.statistic / (len(a) * len(b))), "p_value": float(mw.pvalue),
            "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "median_a": float(np.median(a)), "median_b": float(np.median(b)),
            "share_zeros_a": float((a == 0).mean()), "share_zeros_b": float((b == 0).mean()),
            "note": "Тест о сдвиге распределения, не о среднем."}


def linearize(num: Sequence[float], den: Sequence[float], treat: Sequence[int]) -> dict:
    """Линеаризация метрики-отношения (Budylin et al., 2018): L = num − R_A·den,
    R_A = Σnum/Σden в контроле. После неё отношение — обычная метрика на пользователя:
    её можно подать в cuped_test, lin_test, post_stratification_test, segment_effects.

    Знак эффекта по L совпадает со знаком R_B − R_A, а mean(L_B) − mean(L_A) = mean(den_B)·(R_B − R_A).
    Для ковариаты CUPED линеаризуйте метрику до теста тем же R_A (передайте ratio_ref).
    Сам эффект в единицах отношения и его интервал берите из ratio_delta_test.
    """
    num, den = _arr(num), _arr(den)
    t = _treat(treat, len(num))
    _ratio_inputs(num[~t], den[~t])
    _ratio_inputs(num[t], den[t])
    r_a = float(num[~t].sum() / den[~t].sum())
    return {"values": num - r_a * den, "ratio_ref": r_a, "mean_den_b": float(den[t].mean())}


def bucket_test(num_a: Sequence[float], num_b: Sequence[float],
                den_a: Sequence[float] | None = None, den_b: Sequence[float] | None = None,
                n_buckets: int = 100, conf: float = 0.95, seed: int = 0) -> dict:
    """Бакетный тест: единицы случайно делятся на n_buckets бакетов в каждой группе, в бакете
    считается метрика (Σnum/Σden или среднее), затем t-тест Уэлча по бакетам.

    Нужен, когда данные приходят уже агрегированными по бакетам (платформа экспериментов,
    BigQuery-таблица по hash_split bucket) или пользовательских строк слишком много.
    Цена — немного меньшая мощность, чем у дельта-метода на пользователях; смещение мало,
    когда в бакете сотни единиц. Нужно хотя бы 20 единиц на бакет в среднем.
    """
    na_, nb_ = _arr(num_a), _arr(num_b)
    da = np.ones_like(na_) if den_a is None else _arr(den_a)
    db = np.ones_like(nb_) if den_b is None else _arr(den_b)
    _ratio_inputs(na_, da)
    _ratio_inputs(nb_, db)
    if n_buckets < 10:
        raise ValueError("Нужно хотя бы 10 бакетов.")
    if min(len(na_), len(nb_)) < 20 * n_buckets:
        raise ValueError(f"Меньше 20 единиц на бакет: уменьшите n_buckets (до {min(len(na_), len(nb_)) // 20}) "
                         "или используйте ratio_delta_test.")
    rng = np.random.default_rng(seed)

    def buckets(num, den):
        b = rng.permutation(len(num)) % n_buckets
        s_num = np.bincount(b, weights=num, minlength=n_buckets)
        s_den = np.bincount(b, weights=den, minlength=n_buckets)
        if (s_den <= 0).any():
            raise ValueError("В бакете нулевой знаменатель: уменьшите n_buckets.")
        return s_num / s_den
    ba, bb = buckets(na_, da), buckets(nb_, db)
    r = welch_test(ba, bb, conf)
    r.update({"n_buckets": n_buckets, "ratio_a": float(na_.sum() / da.sum()),
              "ratio_b": float(nb_.sum() / db.sum()), "method": "buckets"})
    return r


def poisson_bootstrap_test(num_a: Sequence[float], num_b: Sequence[float],
                           den_a: Sequence[float] | None = None, den_b: Sequence[float] | None = None,
                           n_boot: int = 2000, conf: float = 0.95, seed: int = 0) -> dict:
    """Пуассоновский бутстреп: каждая единица входит в реплику с весом Poisson(1).

    Результат как у bootstrap_ratio_test, но веса единиц независимы. Поэтому его легко
    считать по частям и прямо в SQL (BigQuery): вес = Poisson(1) от хеша (user_id, номер реплики),
    затем SUM(w·num)/SUM(w·den) по группе и реплике. Без den — среднее на единицу.
    """
    na_, nb_ = _arr(num_a), _arr(num_b)
    da = np.ones_like(na_) if den_a is None else _arr(den_a)
    db = np.ones_like(nb_) if den_b is None else _arr(den_b)
    _ratio_inputs(na_, da)
    _ratio_inputs(nb_, db)
    if n_boot < 100:
        raise ValueError("Нужно хотя бы 100 реплик.")
    rng = np.random.default_rng(seed)
    r_a, r_b = na_.sum() / da.sum(), nb_.sum() / db.sum()
    draws = {}
    for key, num, den in (("a", na_, da), ("b", nb_, db)):
        out = np.empty(n_boot)
        batch = max(1, min(n_boot, 2_000_000 // len(num)))
        for s in range(0, n_boot, batch):
            e = min(s + batch, n_boot)
            w = rng.poisson(1.0, (e - s, len(num)))
            sd = w @ den
            out[s:e] = np.where(sd > 0, (w @ num) / np.where(sd > 0, sd, 1), np.nan)
        draws[key] = out
    ok = np.isfinite(draws["a"]) & np.isfinite(draws["b"])
    d = (draws["b"] - draws["a"])[ok]
    est = float(r_b - r_a)
    q = [(1 - conf) / 2, 1 - (1 - conf) / 2]
    p = float((1 + (np.abs(d - est) >= abs(est)).sum()) / (len(d) + 1)) if np.ptp(d) > 0 else 1.0
    out = {"ratio_a": float(r_a), "ratio_b": float(r_b), "diff": est,
           "ci": tuple(float(v) for v in np.quantile(d, q)), "se": float(d.std(ddof=1)),
           "p_value": p, "undefined_draws": int((~ok).sum()),
           "relative_lift": float(r_b / r_a - 1) if r_a > 0 else float("nan")}
    if r_a > 0 and np.all(draws["a"][ok] > 0):
        out["relative_ci"] = tuple(float(v) for v in np.quantile(draws["b"][ok] / draws["a"][ok] - 1, q))
    return out


def _quantile_se(x: np.ndarray, q: float, clusters, z: float) -> tuple[float, float, tuple[float, float]]:
    n = len(x)
    xs = np.sort(x)
    est = float(np.quantile(x, q))
    if clusters is None:
        sd_p = math.sqrt(q * (1 - q) / n)
    else:
        c = np.asarray(clusters).ravel()
        if len(c) != n:
            raise ValueError("clusters: длина не совпадает со значениями.")
        _, idx = np.unique(c, return_inverse=True)
        ind = np.bincount(idx, weights=(x <= est).astype(float))
        cnt = np.bincount(idx).astype(float)
        if len(cnt) < 30:
            raise ValueError("Меньше 30 кластеров (пользователей): интервал квантиля ненадёжен.")
        _, var_p = _ratio_var(ind, cnt)
        sd_p = math.sqrt(var_p)
    lo = xs[max(0, int(math.floor(n * (q - z * sd_p))))]
    hi = xs[min(n - 1, int(math.ceil(n * (q + z * sd_p))))]
    return est, (hi - lo) / (2 * z), (float(lo), float(hi))


def quantile_test(a: Sequence[float], b: Sequence[float], q: float = 0.5,
                  clusters_a: Sequence | None = None, clusters_b: Sequence | None = None,
                  conf: float = 0.95) -> dict:
    """Разница квантилей B − A (медиана времени до заявки, p90 суммы сделки, p95 загрузки).

    Интервал квантиля — по порядковым статистикам, стандартная ошибка доли F(Q) —
    биномиальная, а если строки — события пользователей (clusters = user_id), то по
    дельта-методу на пользователях (Deng, Knoblich, Lu, 2018). Без clusters при повторных
    событиях интервал будет слишком узким. Нужно ≥ 20 наблюдений по каждую сторону квантиля;
    для маленьких выборок используйте bootstrap_test со своей статистикой.
    """
    a, b = _values(a, "группа A"), _values(b, "группа B")
    if not 0 < q < 1:
        raise ValueError("q в (0, 1).")
    if min(len(a), len(b)) * min(q, 1 - q) < 20:
        raise ValueError("Меньше 20 наблюдений за квантилем: используйте bootstrap_test.")
    z = _z(conf)
    qa, se_a, ci_a = _quantile_se(a, q, clusters_a, z)
    qb, se_b, ci_b = _quantile_se(b, q, clusters_b, z)
    diff = qb - qa
    se = math.sqrt(se_a**2 + se_b**2)
    p = float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else float("nan")
    out = {"q": q, "quantile_a": qa, "quantile_b": qb, "ci_a": ci_a, "ci_b": ci_b,
           "diff": float(diff), "ci": (diff - z * se, diff + z * se), "se": float(se), "p_value": p}
    if qa > 0:
        out["relative_lift"] = float(qb / qa - 1)
    return out
