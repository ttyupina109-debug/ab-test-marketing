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
    "ratio_delta_test", "bootstrap_ratio_test", "cpa_test",
    # выборка и MDE
    "sample_size_two_props", "mde_two_props", "sample_size_means", "mde_means",
    "sample_size_ratio", "design_effect", "duration_weeks",
    # экономика
    "break_even_lift",
    # проверки
    "srm_check", "cluster_level_test",
    # уменьшение дисперсии
    "cuped", "cuped_test", "cupac_test", "lin_test", "post_stratification_test",
    "compare_adjustments",
    # множественные сравнения
    "bonferroni", "holm", "benjamini_hochberg", "adjust_pvalues", "segment_effects",
    # последовательные тесты
    "msprt_test", "msprt_sequence", "gsd_boundaries", "gsd_sample_inflation",
]


def _z(conf: float) -> float:
    return float(stats.norm.ppf(1 - (1 - conf) / 2))


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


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
    (на логарифме отношения, поэтому интервал несимметричный).
    """
    a, b = _arr(a), _arr(b)
    na, nb = len(a), len(b)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
    diff = mb - ma
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(1 - (1 - conf) / 2, df)
    rel, rel_ci = float("nan"), (float("nan"), float("nan"))
    if ma > 0 and mb > 0:
        rel = mb / ma - 1
        se_log = math.sqrt(va / ma**2 + vb / mb**2)
        lr = math.log(mb / ma)
        z = _z(conf)
        rel_ci = _rel_ci(lr, se_log, z)
    return {"mean_a": float(ma), "mean_b": float(mb), "n_a": na, "n_b": nb,
            "diff": float(diff), "ci": (float(diff - tc * se), float(diff + tc * se)),
            "se": float(se), "df": float(df), "t": float(t), "p_value": float(p),
            "relative_lift": rel, "relative_ci": rel_ci}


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
    a, b = _arr(a), _arr(b)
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
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    est = float(f(b) - f(a))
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


# ======================================================================
# 4. Выборка, MDE, срок
# ======================================================================


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return float(stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha))


def sample_size_two_props(p_a: float, p_b: float, alpha: float = 0.05, power: float = 0.8,
                          two_sided: bool = True) -> int:
    """Размер выборки на группу (1:1), чтобы заметить переход p_a -> p_b."""
    z_a = _z_alpha(alpha, two_sided)
    z_b = stats.norm.ppf(power)
    p_bar = (p_a + p_b) / 2
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar))
           + z_b * math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b))) ** 2
    return math.ceil(num / (p_b - p_a) ** 2)


def mde_two_props(p_a: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8,
                  two_sided: bool = True) -> float:
    """Минимальный абсолютный рост доли, который тест заметит при данной выборке."""
    def gap(d: float) -> float:
        return sample_size_two_props(p_a, p_a + d, alpha, power, two_sided) - n_per_group
    upper = 1 - p_a - 1e-9
    if gap(upper) > 0:
        return float("nan")
    return optimize.brentq(gap, 1e-6, upper)


def sample_size_means(sd: float, mde_abs: float, alpha: float = 0.05, power: float = 0.8,
                      two_sided: bool = True, variance_reduction: float = 0.0) -> int:
    """Выборка на группу для непрерывной метрики (нормальное приближение).

    sd — стандартное отклонение метрики на единицу (из истории); mde_abs — эффект в единицах.
    variance_reduction — ожидаемая доля снятой дисперсии (CUPED: ρ²), например 0.3.
    """
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    return math.ceil(2 * (z * sd) ** 2 * (1 - variance_reduction) / mde_abs**2)


def mde_means(sd: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8,
              two_sided: bool = True, variance_reduction: float = 0.0) -> float:
    """MDE в единицах метрики для непрерывной метрики."""
    z = _z_alpha(alpha, two_sided) + stats.norm.ppf(power)
    return z * sd * math.sqrt(2 * (1 - variance_reduction) / n_per_group)


def sample_size_ratio(num: Sequence[float], den: Sequence[float], mde_rel: float,
                      alpha: float = 0.05, power: float = 0.8, two_sided: bool = True,
                      variance_reduction: float = 0.0) -> dict:
    """Выборка на группу для метрики-отношения (ROAS, средний чек, CTR) по историческим данным.

    num, den — значения на единицу рандомизации за период, похожий на тест.
    mde_rel — относительный эффект (0.05 = +5%).
    """
    num, den = _arr(num), _arr(den)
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


def duration_weeks(n_per_group: int, units_per_week: float, groups: int = 2) -> float:
    """Сколько недель набирать выборку при данном потоке."""
    return n_per_group * groups / units_per_week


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
    obs = _arr(observed)
    share = np.full(len(obs), 1 / len(obs)) if expected_share is None else _arr(expected_share)
    exp = share / share.sum() * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    return {"chi2": float(chi2), "p_value": float(p), "srm": bool(p < 0.001)}


def cluster_level_test(cluster_values_a: Sequence[float], cluster_values_b: Sequence[float]) -> dict:
    """Сравнение групп при рандомизации по кластерам: t-тест Уэлча по средним кластеров.

    Если кластеры сильно разного размера — лучше ratio_delta_test(сумма метрики, размер кластера).
    """
    r = welch_test(cluster_values_a, cluster_values_b)
    return {"diff": r["diff"], "ci": r["ci"], "t": r["t"], "p_value": r["p_value"]}


# ======================================================================
# 7. Уменьшение дисперсии
# ======================================================================

def cuped(y: Sequence[float], x: Sequence[float]) -> dict:
    """CUPED: y_adj = y − θ(x − x̄), x — ковариата до теста. θ — по объединённым группам.

    Затем сравнивайте y_adj между группами (или сразу используйте cuped_test).
    """
    y, x = _arr(y), _arr(x)
    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    rho = np.corrcoef(x, y)[0, 1]
    return {"y_adj": y_adj, "theta": float(theta), "variance_reduction": float(rho**2)}


def cuped_test(y: Sequence[float], x: Sequence[float], treat: Sequence[int],
               conf: float = 0.95) -> dict:
    """CUPED-тест: y — метрика в тесте, x — та же или близкая метрика до теста,
    treat — 0 (контроль) / 1 (вариант). Возвращает Welch на скорректированной метрике
    и для сравнения — без корректировки.
    """
    y, x, t = _arr(y), _arr(x), np.asarray(treat).astype(bool)
    c = cuped(y, x)
    adj = welch_test(c["y_adj"][~t], c["y_adj"][t], conf)
    raw = welch_test(y[~t], y[t], conf)
    adj.update({"theta": c["theta"], "variance_reduction": 1 - (adj["se"] / raw["se"]) ** 2,
                "unadjusted": {k: raw[k] for k in ("diff", "ci", "se", "p_value")}})
    # относительный эффект — к среднему контроля без корректировки
    adj["relative_lift"] = adj["diff"] / raw["mean_a"] if raw["mean_a"] else float("nan")
    adj["relative_ci"] = tuple(v / raw["mean_a"] for v in adj["ci"]) if raw["mean_a"] else (float("nan"),) * 2
    return adj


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
    y = _arr(y)
    t = np.asarray(treat).astype(float)
    X = _arr(X)
    if X.ndim == 1:
        X = X[:, None]
    Xc = X - X.mean(axis=0)
    D = np.column_stack([np.ones_like(y), t, Xc, Xc * t[:, None]])
    beta, cov = _ols_hc2(D, y)
    est, se = float(beta[1]), float(math.sqrt(cov[1, 1]))
    df = len(y) - D.shape[1]
    tc = stats.t.ppf(1 - (1 - conf) / 2, df)
    p = 2 * stats.t.sf(abs(est / se), df)
    raw = welch_test(y[t == 0], y[t == 1], conf)
    return {"diff": est, "ci": (est - tc * se, est + tc * se), "se": se, "p_value": float(p),
            "variance_reduction": 1 - (se / raw["se"]) ** 2,
            "relative_lift": est / raw["mean_a"] if raw["mean_a"] else float("nan"),
            "unadjusted": {k: raw[k] for k in ("diff", "ci", "se", "p_value")}}


def post_stratification_test(y: Sequence[float], treat: Sequence[int], strata: Sequence,
                             conf: float = 0.95) -> dict:
    """Пост-стратификация: эффект в каждой страте (страна, источник трафика, сегмент
    компании), взвешенный по доле страты во всей выборке. Страты — признаки ДО теста.
    """
    y = _arr(y)
    t = np.asarray(treat).astype(bool)
    s = np.asarray(strata)
    n = len(y)
    est, var = 0.0, 0.0
    rows = []
    for lvl in np.unique(s):
        m = s == lvl
        ya, yb = y[m & ~t], y[m & t]
        if len(ya) < 2 or len(yb) < 2:
            raise ValueError(f"В страте {lvl!r} меньше 2 наблюдений в группе — объедините страты.")
        w = m.sum() / n
        d = yb.mean() - ya.mean()
        v = ya.var(ddof=1) / len(ya) + yb.var(ddof=1) / len(yb)
        est += w * d
        var += w**2 * v
        rows.append({"stratum": lvl, "weight": float(w), "diff": float(d), "n_a": len(ya), "n_b": len(yb)})
    se = math.sqrt(var)
    z = _z(conf)
    raw = welch_test(y[~t], y[t], conf)
    return {"diff": float(est), "ci": (est - z * se, est + z * se), "se": se,
            "p_value": float(2 * stats.norm.sf(abs(est / se))),
            "variance_reduction": 1 - (se / raw["se"]) ** 2, "strata": rows,
            "unadjusted": {k: raw[k] for k in ("diff", "ci", "se", "p_value")}}


def cupac_test(y: Sequence[float], X_pre: Sequence | np.ndarray, treat: Sequence[int],
               n_folds: int = 5, model: str = "auto", seed: int = 0, conf: float = 0.95) -> dict:
    """CUPAC: ML-прогноз метрики по признакам ДО теста используется как ковариата CUPED.

    Прогноз строится кросс-фиттингом (модель не видит наблюдение, для которого прогнозирует),
    признак treat в модель не передаётся. model: "auto" (градиентный бустинг sklearn, если есть,
    иначе линейная), "gbm", "linear". Полезен, когда история метрики слабая или её нет
    (новые лиды), но есть много признаков: источник, кампания, устройство, отрасль, размер.
    """
    y = _arr(y)
    X = _arr(X_pre)
    if X.ndim == 1:
        X = X[:, None]
    t = np.asarray(treat).astype(int)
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
            D = np.column_stack([np.ones(tr.sum()), X[tr]])
            beta = np.linalg.lstsq(D, y[tr], rcond=None)[0]
            pred[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ beta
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
    y = _arr(y)
    t = np.asarray(treat).astype(int)
    out = {"naive": welch_test(y[t == 0], y[t == 1])}
    if x_pre is not None:
        out["cuped"] = cuped_test(y, x_pre, t)
    covs = []
    if x_pre is not None:
        covs.append(_arr(x_pre)[:, None])
    if X is not None:
        Xa = _arr(X)
        covs.append(Xa[:, None] if Xa.ndim == 1 else Xa)
    if covs:
        out["lin"] = lin_test(y, t, np.column_stack(covs))
        if include_cupac and X is not None:
            out["cupac"] = cupac_test(y, np.column_stack(covs), t)
    if strata is not None:
        out["post_stratification"] = post_stratification_test(y, t, strata)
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
    return {"table": table, "recommendation": rec}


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
    p = _arr(p_values)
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
                    method: str = "holm", conf: float = 0.95) -> dict:
    """Эффект по сегментам с поправкой на множественность и тест неоднородности.

    Тест неоднородности (Q Кокрена): различаются ли эффекты между сегментами сильнее,
    чем позволяет случай. Если p_heterogeneity большой — «эффект в одном сегменте» скорее шум.
    y — непрерывная или 0/1 метрика на пользователя.
    """
    y = _arr(y)
    t = np.asarray(treat).astype(bool)
    s = np.asarray(segment)
    rows = []
    for lvl in np.unique(s):
        m = s == lvl
        r = welch_test(y[m & ~t], y[m & t], conf)
        rows.append({"segment": lvl, "n_a": r["n_a"], "n_b": r["n_b"], "diff": r["diff"],
                     "ci": r["ci"], "se": r["se"], "p_value": r["p_value"]})
    adj = adjust_pvalues([r["p_value"] for r in rows], method)
    for r, a in zip(rows, adj):
        r["p_adjusted"] = a
    w = np.array([1 / r["se"] ** 2 for r in rows])
    d = np.array([r["diff"] for r in rows])
    pooled = (w * d).sum() / w.sum()
    q = float((w * (d - pooled) ** 2).sum())
    p_het = float(stats.chi2.sf(q, len(rows) - 1)) if len(rows) > 1 else float("nan")
    return {"segments": rows, "method": method, "q_statistic": q, "p_heterogeneity": p_het}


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
    t2 = tau**2
    log_lam = 0.5 * math.log(var / (var + t2)) + t2 * diff**2 / (2 * var * (var + t2))
    p = min(1.0, math.exp(-log_lam)) if log_lam < 700 else 0.0
    half = math.sqrt(var * (var + t2) / t2 * (2 * math.log(1 / alpha) + math.log((var + t2) / var)))
    return {"lambda": math.exp(min(log_lam, 700)), "p_value": p,
            "ci": (diff - half, diff + half), "reject": p <= alpha}


def msprt_sequence(diffs: Sequence[float], variances: Sequence[float], tau: float,
                   alpha: float = 0.05) -> list[dict]:
    """Серия проверок mSPRT (например, ежедневно, накопительно с начала теста).

    p_value — always-valid (неубывающая уверенность: минимум по всем прошлым проверкам);
    ci — пересечение всех прошлых anytime-valid интервалов. Останавливаться можно в любой
    момент, когда p ≤ α, и ошибка первого рода остаётся ≤ α.
    """
    out, p_run = [], 1.0
    lo, hi = -math.inf, math.inf
    for i, (d, v) in enumerate(zip(diffs, variances), start=1):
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
    t = [i / looks for i in range(1, looks + 1)] if isinstance(looks, int) else list(looks)
    if abs(t[-1] - 1) > 1e-9:
        raise ValueError("последняя доля информации должна быть 1.0")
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
