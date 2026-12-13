"""Проверка формул stats_tools.py: сверка со scipy/statsmodels и симуляции.

Запуск:  pip install numpy scipy statsmodels scikit-learn pytest
         pytest -q tests/            (или: python tests/test_stats_tools.py — печатает сводку)
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/ab-test-marketing/scripts"))
import stats_tools as st  # noqa: E402

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, ok, detail))
    assert ok, f"{name}: {detail}"


# ---------------- сверка с библиотеками ----------------

def test_welch_vs_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.lognormal(3, 1, 800), rng.lognormal(3.1, 1.2, 700)
    r = st.welch_test(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    ci = ref.confidence_interval()
    ok = abs(r["p_value"] - ref.pvalue) < 1e-10 and abs(r["ci"][0] - ci.low) < 1e-8 and abs(r["ci"][1] - ci.high) < 1e-8
    report("Welch = scipy.ttest_ind", ok, f"p {r['p_value']:.6f} vs {ref.pvalue:.6f}")


def test_two_prop_vs_statsmodels():
    from statsmodels.stats.proportion import proportions_ztest
    r = st.two_prop_test(450, 1000, 500, 1000)
    z, p = proportions_ztest([500, 450], [1000, 1000])
    report("z-тест долей = statsmodels", abs(r["p_value"] - p) < 1e-10, f"p {r['p_value']:.6f} vs {p:.6f}")


def test_sample_size_means_vs_statsmodels():
    from statsmodels.stats.power import NormalIndPower
    n = st.sample_size_means(sd=120, mde_abs=10)
    ref = NormalIndPower().solve_power(effect_size=10 / 120, alpha=0.05, power=0.8)
    report("Выборка для средних = statsmodels", abs(n - math.ceil(ref)) <= 1, f"{n} vs {ref:.1f}")


def test_sample_size_props_known():
    n = st.sample_size_two_props(0.45, 0.50)
    report("Выборка для долей (пример ab-test-guide 45→50%)", 1560 <= n <= 1570, f"{n}")


def test_adjust_pvalues_vs_statsmodels():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(0, 0.01, 4), rng.uniform(0, 1, 16)])
    ok = True
    for m_ours, m_sm in [("bonferroni", "bonferroni"), ("holm", "holm"), ("bh", "fdr_bh"), ("by", "fdr_by")]:
        ours = np.array(st.adjust_pvalues(p, m_ours))
        ref = multipletests(p, method=m_sm)[1]
        ok &= np.allclose(ours, ref)
    ok &= st.holm(list(p)) == list(multipletests(p, method="holm")[0])
    ok &= st.benjamini_hochberg(list(p)) == list(multipletests(p, method="fdr_bh")[0])
    ok &= st.bonferroni(list(p)) == list(multipletests(p, method="bonferroni")[0])
    report("Бонферрони/Холм/BH/BY = statsmodels", ok, "20 p-value")


def test_lin_vs_statsmodels():
    import statsmodels.api as sm
    rng = np.random.default_rng(4)
    n = 3000
    X = rng.normal(size=(n, 2))
    t = rng.integers(0, 2, n)
    y = 5 + 0.3 * t + X @ [2, -1] + 0.5 * t * X[:, 0] + rng.normal(size=n)
    r = st.lin_test(y, t, X)
    Xc = X - X.mean(0)
    D = sm.add_constant(np.column_stack([t, Xc, Xc * t[:, None]]))
    fit = sm.OLS(y, D).fit(cov_type="HC2")
    ok = abs(r["diff"] - fit.params[1]) < 1e-10 and abs(r["se"] - fit.bse[1]) < 1e-10
    report("Лин (HC2) = statsmodels OLS", ok, f"se {r['se']:.6f} vs {fit.bse[1]:.6f}")


def test_post_strat_equals_lin_dummies():
    rng = np.random.default_rng(5)
    n = 4000
    s = rng.choice(["google", "meta", "linkedin", "organic"], n, p=[.4, .3, .1, .2])
    base = {"google": 10, "meta": 6, "linkedin": 20, "organic": 3}
    t = rng.integers(0, 2, n)
    y = np.array([base[k] for k in s]) + 1.0 * t + rng.normal(0, 4, n)
    ps = st.post_stratification_test(y, t, s)
    dummies = np.column_stack([(s == k).astype(float) for k in ["meta", "linkedin", "organic"]])
    lin = st.lin_test(y, t, dummies)
    ok = abs(ps["diff"] - lin["diff"]) < 1e-9 and abs(ps["se"] / lin["se"] - 1) < 0.02
    report("Пост-стратификация = Лин с дамми страт", ok,
           f"{ps['diff']:.4f} vs {lin['diff']:.4f}; снято дисперсии {ps['variance_reduction']:.0%}")


def test_cuped_vs_ancova():
    import statsmodels.api as sm
    rng = np.random.default_rng(6)
    n = 5000
    x = rng.gamma(2, 50, n)
    t = rng.integers(0, 2, n)
    y = 0.8 * x + 5 * t + rng.normal(0, 30, n)
    r = st.cuped_test(y, x, t)
    fit = sm.OLS(y, sm.add_constant(np.column_stack([t, x]))).fit()
    ok = abs(r["diff"] - fit.params[1]) < 0.05 * abs(fit.params[1]) and abs(r["se"] / fit.bse[1] - 1) < 0.03
    report("CUPED ≈ ANCOVA (statsmodels)", ok,
           f"{r['diff']:.3f} vs {fit.params[1]:.3f}; снято дисперсии {r['variance_reduction']:.0%}")


# ---------------- симуляции ----------------

def _aa_sessions(rng, n_users, lift=1.0):
    """Пользователи с разным числом сессий и своей склонностью к заявке (кластеризация)."""
    sessions = rng.geometric(0.3, n_users)
    p_user = np.minimum(rng.beta(0.5, 10, n_users) * lift, 1)
    leads = rng.binomial(sessions, p_user)
    return leads.astype(float), sessions.astype(float)


def test_ratio_delta_coverage():
    rng = np.random.default_rng(7)
    sims, cover_delta, cover_naive = 2000, 0, 0
    for _ in range(sims):
        la, sa = _aa_sessions(rng, 1500)
        lb, sb = _aa_sessions(rng, 1500)
        r = st.ratio_delta_test(la, sa, lb, sb)
        cover_delta += r["ci"][0] <= 0 <= r["ci"][1]
        # наивно: каждая сессия — независимое наблюдение
        x_a, n_a, x_b, n_b = la.sum(), sa.sum(), lb.sum(), sb.sum()
        pa, pb = x_a / n_a, x_b / n_b
        se = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
        cover_naive += abs(pb - pa) <= 1.96 * se
    cd, cn = cover_delta / sims, cover_naive / sims
    report("Дельта-метод: покрытие 95% ДИ в A/A", 0.935 <= cd <= 0.965,
           f"дельта {cd:.3f}, наивный по сессиям {cn:.3f}")


def test_bootstrap_matches_delta():
    rng = np.random.default_rng(8)
    rev_a = rng.lognormal(4, 1.5, 3000) * rng.binomial(1, 0.2, 3000)
    rev_b = rng.lognormal(4.05, 1.5, 3000) * rng.binomial(1, 0.2, 3000)
    cost_a, cost_b = rng.gamma(2, 5, 3000), rng.gamma(2, 5, 3000)
    d = st.ratio_delta_test(rev_a, cost_a, rev_b, cost_b)
    b = st.bootstrap_ratio_test(rev_a, cost_a, rev_b, cost_b, n_boot=5000)
    ok = abs(b["se"] / d["se"] - 1) < 0.08
    report("Бутстреп ROAS ≈ дельта-метод", ok, f"SE бутстреп {b['se']:.4f} vs дельта {d['se']:.4f}")


def test_sample_size_ratio_power():
    rng = np.random.default_rng(9)
    hist_l, hist_s = _aa_sessions(rng, 20000)
    plan = st.sample_size_ratio(hist_l, hist_s, mde_rel=0.10)
    n = plan["n_per_group"]
    sims, rej = 1000, 0
    for _ in range(sims):
        la, sa = _aa_sessions(rng, n)
        lb, sb = _aa_sessions(rng, n, lift=1.10)  # +10% к склонности оставить заявку
        rej += st.ratio_delta_test(la, sa, lb, sb)["p_value"] < 0.05
    pw = rej / sims
    report("Выборка для отношения даёт мощность ≈80%", 0.74 <= pw <= 0.86, f"n={n}, мощность {pw:.2f}")


def test_cpa_coverage():
    rng = np.random.default_rng(10)
    sims, cover = 4000, 0
    true_ratio = 1.0
    for _ in range(sims):
        ca, cb = rng.poisson(120), rng.poisson(120)
        r = st.cpa_test(5000, max(ca, 1), 5000, max(cb, 1))
        cover += r["relative_ci"][0] <= true_ratio - 1 <= r["relative_ci"][1]
    c = cover / sims
    report("CPA-тест: покрытие при пуассоновских конверсиях", 0.935 <= c <= 0.965, f"{c:.3f}")


def test_msprt_type1_and_naive_peeking():
    rng = np.random.default_rng(11)
    sims, looks, per_look = 2000, 30, 200
    rej_m, rej_naive = 0, 0
    for _ in range(sims):
        a = rng.normal(0, 1, looks * per_look)
        b = rng.normal(0, 1, looks * per_look)
        ca, cb = np.cumsum(a), np.cumsum(b)
        ca2, cb2 = np.cumsum(a**2), np.cumsum(b**2)
        diffs, vars_ = [], []
        for k in range(1, looks + 1):
            n = k * per_look
            ma, mb = ca[n - 1] / n, cb[n - 1] / n
            va = (ca2[n - 1] / n - ma**2) / n
            vb = (cb2[n - 1] / n - mb**2) / n
            diffs.append(mb - ma)
            vars_.append(va + vb)
        seq = st.msprt_sequence(diffs, vars_, tau=0.1)
        rej_m += seq[-1]["reject"]
        rej_naive += any(abs(d) / math.sqrt(v) > 1.96 for d, v in zip(diffs, vars_))
    pm, pn = rej_m / sims, rej_naive / sims
    report("mSPRT: ошибка I рода ≤ 5% при 30 подглядываниях", pm <= 0.055,
           f"mSPRT {pm:.3f}, наивное подглядывание {pn:.3f}")


def test_msprt_power():
    rng = np.random.default_rng(12)
    sims, rej = 500, 0
    for _ in range(sims):
        a = rng.normal(0, 1, 6000)
        b = rng.normal(0.1, 1, 6000)
        diffs, vars_ = [], []
        for n in range(200, 6001, 200):
            diffs.append(b[:n].mean() - a[:n].mean())
            vars_.append(a[:n].var() / n + b[:n].var() / n)
        rej += st.msprt_sequence(diffs, vars_, tau=0.1)[-1]["reject"]
    pw = rej / sims
    report("mSPRT: мощность на эффекте 0.1σ, n=6000", pw > 0.6, f"{pw:.2f} (фикс. тест ≈ 0.99)")


def test_gsd_boundaries_known():
    g = st.gsd_boundaries(5, 0.05, "obf")
    ref = [4.877, 3.357, 2.680, 2.290, 2.031]  # gsDesign sfLDOF / rpact asOF, K=5, двусторонний α=0.05
    ok = all(abs(a - b) < 0.01 for a, b in zip(g["z_bounds"], ref))
    report("GSD O'Brien–Fleming (K=5) = опубликованные границы", ok,
           ", ".join(f"{z:.3f}" for z in g["z_bounds"]))


def test_gsd_alpha_simulation():
    rng = np.random.default_rng(13)
    for spending in ("obf", "pocock"):
        g = st.gsd_boundaries(4, 0.05, spending)
        sims = 200_000
        inc = rng.normal(size=(sims, 4)) * math.sqrt(0.25)
        s = np.cumsum(inc, axis=1)
        z = s / np.sqrt(np.array(g["info_fractions"]))
        rej = (np.abs(z) >= np.array(g["z_bounds"])).any(axis=1).mean()
        report(f"GSD {spending}: общий α по симуляции", abs(rej - 0.05) < 0.003, f"{rej:.4f}")


def test_gsd_inflation():
    obf = st.gsd_sample_inflation(3, spending="obf")
    poc = st.gsd_sample_inflation(5, spending="pocock")
    report("GSD: рост максимальной выборки", 1.0 < obf < 1.05 and 1.15 < poc < 1.30,
           f"OBF K=3 ×{obf:.3f}, Pocock K=5 ×{poc:.3f}")


def test_cupac_nonlinear():
    rng = np.random.default_rng(14)
    n = 4000
    X = rng.normal(size=(n, 4))
    t = rng.integers(0, 2, n)
    y = 50 + 20 * np.sin(X[:, 0]) * (X[:, 1] > 0) + 10 * X[:, 2] ** 2 + 2 * t + rng.normal(0, 5, n)
    cu = st.cupac_test(y, X, t)
    li = st.lin_test(y, t, X)
    ok = cu["variance_reduction"] > li["variance_reduction"] + 0.2
    report("CUPAC снимает больше дисперсии, чем линейная модель (нелинейные данные)", ok,
           f"CUPAC {cu['variance_reduction']:.0%} vs Лин {li['variance_reduction']:.0%}")


def test_cupac_aa_coverage():
    rng = np.random.default_rng(15)
    sims, cover = 150, 0
    for _ in range(sims):
        n = 1500
        X = rng.normal(size=(n, 3))
        t = rng.integers(0, 2, n)
        y = 10 * np.sin(X[:, 0]) + 5 * X[:, 1] ** 2 + rng.normal(0, 3, n)
        r = st.cupac_test(y, X, t)
        cover += r["ci"][0] <= 0 <= r["ci"][1]
    c = cover / sims
    report("CUPAC: покрытие в A/A (150 симуляций)", 0.90 <= c <= 0.99, f"{c:.3f}")


def test_compare_adjustments_runs():
    rng = np.random.default_rng(16)
    n = 3000
    x = rng.gamma(2, 50, n)
    s = rng.choice(["smb", "mid", "ent"], n)
    t = rng.integers(0, 2, n)
    y = 0.7 * x + 3 * t + rng.normal(0, 30, n)
    r = st.compare_adjustments(y, t, x_pre=x, strata=s, include_cupac=False)
    report("compare_adjustments выбирает CUPED/Лин при сильной истории",
           r["recommendation"].startswith(("cuped", "lin")), r["recommendation"])


def test_segment_effects_null():
    rng = np.random.default_rng(17)
    sims, small = 300, 0
    for _ in range(sims):
        n = 4000
        seg = rng.choice(list("ABCDEF"), n)
        t = rng.integers(0, 2, n)
        y = rng.normal(0, 1, n)
        small += st.segment_effects(y, t, seg)["p_heterogeneity"] < 0.05
    r = small / sims
    report("Тест неоднородности: ложные срабатывания ≈5%", r < 0.08, f"{r:.3f}")


def test_landing_conversion_newcombe_and_sparse():
    from statsmodels.stats.proportion import confint_proportions_2indep
    normal = st.two_prop_test(300, 10000, 360, 10000)
    reference = confint_proportions_2indep(360, 10000, 300, 10000, method="newcomb")
    sparse = st.two_prop_test(0, 100, 0, 100)
    report("Лендинг: интервал Ньюкомба и редкие события",
           np.allclose(normal["ci"], reference) and sparse["p_value_method"] == "fisher_exact"
           and sparse["p_value"] == 1 and sparse["ci"][0] < 0 < sparse["ci"][1], str(sparse))


def test_landing_cpa_undefined():
    result = st.cpa_test(6000, 0, 6600, 360)
    report("CPA без покупок: оценка только для группы с покупками",
           np.isnan(result["cpa_a"]) and np.isclose(result["cpa_b"], 6600 / 360)
           and np.isnan(result["p_value"]), str(result))


def test_ratio_sparse_bootstrap():
    result = st.bootstrap_ratio_test([1, 1], [1, 0], [1, 1], [1, 0], n_boot=100, seed=42)
    report("Бутстреп: нулевые знаменатели блокируют интервал",
           result["undefined_draws"] > 0 and result["ratio_a"] == 2
           and np.isnan(result["ci"][0]) and np.isnan(result["p_value"]), str(result))


# ---------------- стресс-сценарии: грязные данные ----------------

def _daily(rng, days=28, n_day=1000, p_a=0.03, lift=1.0, outage=None, outage_keep=0.3):
    """Дневные агрегаты теста. outage=(start, end, 'b'|'both') — потеря событий трекинга."""
    import datetime as dt
    d0 = dt.date(2026, 11, 1)
    dates, na, nb, ea, eb = [], [], [], [], []
    for k in range(days):
        a = rng.binomial(2 * n_day, 0.5)
        b = 2 * n_day - a
        xa, xb = rng.binomial(a, p_a), rng.binomial(b, p_a * lift)
        if outage and outage[0] <= k <= outage[1]:
            xb = rng.binomial(xb, outage_keep)
            if outage[2] == "both":
                xa = rng.binomial(xa, outage_keep)
        dates.append(d0 + dt.timedelta(days=k)); na.append(a); nb.append(b); ea.append(xa); eb.append(xb)
    return dates, np.array(na), np.array(nb), np.array(ea), np.array(eb)


def test_dq_asymmetric_outage_flagged_and_fixed():
    rng = np.random.default_rng(21)
    dates, na, nb, ea, eb = _daily(rng, n_day=3000, outage=(10, 12, "b"), outage_keep=0.2)
    rep = st.data_quality_report(dates, na, nb, ea, eb)
    flagged = {r["date"] for r in rep["flagged_days"] if {"event_asymmetry", "window_asymmetry"} & set(r["flags"])}
    expected = {str(dates[k]) for k in (10, 11, 12)}
    naive = st.two_prop_test(ea.sum(), na.sum(), eb.sum(), nb.sum())
    keep = np.array([str(x) not in flagged for x in dates])
    fixed = st.two_prop_test(ea[keep].sum(), na[keep].sum(), eb[keep].sum(), nb[keep].sum())
    ok = expected <= flagged and len(flagged) <= 5 and naive["ci"][1] < 0 and fixed["ci"][0] < 0 < fixed["ci"][1]
    report("Сбой трекинга в B на 3 дня: найден и исправлен", ok,
           f"флаги {sorted(flagged)}; эффект до {naive['diff']:+.4f}, после {fixed['diff']:+.4f}")


def test_dq_no_false_alarm_with_real_effect():
    rng = np.random.default_rng(22)
    sims, alarms = 200, 0
    for _ in range(sims):
        dates, na, nb, ea, eb = _daily(rng, lift=1.25)
        rep = st.data_quality_report(dates, na, nb, ea, eb)
        alarms += any({"event_asymmetry", "srm_day"} & set(r["flags"]) for r in rep["days"])
    rate = alarms / sims
    report("Постоянный эффект +25% не принимается за сбой", rate < 0.12,
           f"тестов с ложным флагом {rate:.1%} (28 дней, дневные и 3-дневные проверки, p<0.001)")


def test_dq_symmetric_gap_and_missing_day():
    rng = np.random.default_rng(23)
    dates, na, nb, ea, eb = _daily(rng)
    na[5], nb[5] = na[5] // 10, nb[5] // 10   # провал трафика в обеих группах
    keep = [i for i in range(len(dates)) if i != 9]  # день 9 не выгрузился
    rep = st.data_quality_report([dates[i] for i in keep], na[keep], nb[keep], ea[keep], eb[keep])
    low = [r["date"] for r in rep["flagged_days"] if "low_volume" in r["flags"]]
    ok = rep["missing_days"] == [str(dates[9])] and low == [str(dates[5])]
    report("Пропавший день и общий провал объёма видны", ok, f"нет дня {rep['missing_days']}, провал {low}")


def test_winsorize_whale_and_aa_validity():
    rng = np.random.default_rng(24)
    n = 4000
    a = rng.lognormal(3, 1, n) * rng.binomial(1, 0.05, n)
    b = rng.lognormal(3, 1, n) * rng.binomial(1, 0.05, n)
    b[0] = 250_000.0  # одна оптовая сделка
    raw = st.welch_test(a, b)
    pooled = np.concatenate([a, b])
    cap = st.winsorize(pooled, 0.98, reference=pooled[pooled > 0])["upper_cap"]
    w = st.welch_test(np.minimum(a, cap), np.minimum(b, cap))
    sims, cover = 600, 0
    for _ in range(sims):
        a = rng.lognormal(3, 1.5, 3000) * rng.binomial(1, 0.05, 3000)
        b = rng.lognormal(3, 1.5, 3000) * rng.binomial(1, 0.05, 3000)
        pool = np.concatenate([a, b])
        c = st.winsorize(pool, 0.97, reference=pool[pool > 0])["upper_cap"]
        r = st.welch_test(np.minimum(a, c), np.minimum(b, c))
        cover += r["ci"][0] <= 0 <= r["ci"][1]
    c = cover / sims
    ok = abs(raw["relative_lift"]) > 0.5 and abs(w["relative_lift"]) < 0.25 and 0.93 <= c <= 0.97
    report("Одна крупная сделка: winsorize по общим данным, A/A покрытие", ok,
           f"эффект без ограничения {raw['relative_lift']:+.0%}, с ограничением {w['relative_lift']:+.0%}; покрытие {c:.3f}")


def test_cuped_missing_history():
    rng = np.random.default_rng(25)
    sims, cover, vr = 400, 0, []
    for _ in range(sims):
        n = 3000
        x = rng.gamma(2, 50, n)
        t = rng.integers(0, 2, n)
        y = 0.8 * x + rng.normal(0, 30, n)
        x_obs = np.where(rng.random(n) < 0.4, np.nan, x)  # 40% новых без истории
        r = st.cuped_test(y, x_obs, t)
        cover += r["ci"][0] <= 0 <= r["ci"][1]
        vr.append(r["variance_reduction"])
    c = cover / sims
    report("CUPED при 40% пользователей без истории", 0.93 <= c <= 0.97 and np.mean(vr) > 0.3,
           f"покрытие {c:.3f}, снято дисперсии {np.mean(vr):.0%}, метод {r['method']}")


def test_cuped_relative_ci_coverage():
    rng = np.random.default_rng(26)
    sims, cover = 600, 0
    for _ in range(sims):
        n = 4000
        x = rng.gamma(2, 50, n)
        t = rng.integers(0, 2, n)
        base = 0.8 * x + 20 + rng.normal(0, 30, n)
        y = base * np.where(t == 1, 1.05, 1.0)
        r = st.cuped_test(y, x, t)
        cover += r["relative_ci"][0] <= 0.05 <= r["relative_ci"][1]
    c = cover / sims
    report("CUPED: интервал относительного эффекта (+5%)", 0.93 <= c <= 0.97, f"покрытие {c:.3f}")


def test_mature_units():
    import datetime as dt
    d = [dt.date(2026, 11, 1) + dt.timedelta(days=k) for k in range(30)]
    r = st.mature_units(d, "2026-11-30", 14, treat=[k % 2 for k in range(30)])
    ok = r["n_mature"] == 16 and r["last_assignment_date_to_include"] == "2026-11-16"
    report("Созревание: только единицы с закрытым окном 14 дней", ok, f"{r['n_mature']} из 30")


def test_balance_spend_post_click():
    rng = np.random.default_rng(27)
    n = 20000
    t = rng.integers(0, 2, n)
    cpc = rng.gamma(2, 0.3, n)
    ok_case = st.balance_check({"spend": cpc}, t)
    biased = st.balance_check({"spend": cpc * np.where(t == 1, 1.1, 1.0)}, t)
    report("Баланс расходов при сплите после клика", (not ok_case["any_flag"]) and biased["any_flag"],
           f"честный сплит SMD {ok_case['rows'][0]['smd']:+.3f}; B дороже на 10%: p {biased['rows'][0]['p_value']:.1e}")


def test_msprt_rare_conversions_min_n():
    rng = np.random.default_rng(28)
    sims, rej = 1000, 0
    for _ in range(sims):
        diffs, vars_, ns = [], [], []
        xa = xb = na = nb = 0
        for day in range(30):
            a, b = 150, 150
            xa += rng.binomial(a, 0.02); xb += rng.binomial(b, 0.02); na += a; nb += b
            pa, pb = xa / na, xb / nb
            v = pa * (1 - pa) / na + pb * (1 - pb) / nb
            if v <= 0:
                v = 1e-12
            diffs.append(pb - pa); vars_.append(v); ns.append(min(na, nb))
        rej += st.msprt_sequence(diffs, vars_, tau=0.01, n_per_arm=ns, min_n=1000)[-1]["reject"]
    r = rej / sims
    report("mSPRT на редких конверсиях (2%) с отсечкой ранних проверок", r <= 0.05, f"ошибка I рода {r:.3f}")


def test_edge_inputs_fail_loudly():
    import warnings
    nan = float("nan")
    cases = [
        lambda: st.welch_test([1, nan, 3], [2, 3, 4]),
        lambda: st.welch_test([1], [2, 3]),
        lambda: st.cuped_test([1, 2, 3, 4], [1, 2, 3, 4], [1, 1, 1, 1]),
        lambda: st.adjust_pvalues([0.01, nan]),
        lambda: st.msprt_test(0.1, 0.0, 0.1),
        lambda: st.gsd_boundaries([0.5, 0.3, 1.0]),
        lambda: st.srm_check([0, 0]),
        lambda: st.mde_means(1, 0),
        lambda: st.lin_test([1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 1, 1], [1, 2, nan, 4, 5, 6]),
        lambda: st.winsorize(list(range(100)) + [10_000], 0.999),
    ]
    bad = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for i, f in enumerate(cases):
            try:
                f()
                bad.append(f"{i}: нет ошибки")
            except ValueError:
                pass
            except Exception as e:  # падение без понятного сообщения
                bad.append(f"{i}: {type(e).__name__}")
    report("Плохие входные данные дают понятную ошибку, а не NaN или падение", not bad, "; ".join(bad) or "10 случаев")


def test_post_click_cpa_readme_example():
    r = st.post_click_cpa(6000, 10000, 300, 6600, 10000, 360)
    ok = r["cpc_flag"] and abs(r["cpa_relative_change"] + 1 / 6) < 1e-9 and r["cpa_relative_ci"][1] < 0
    report("CPA после клика: пример из README", ok,
           f"расход на пользователя различается на {r['cpc_gap']:+.0%} → флаг; CPA по общему CPC "
           f"{r['cpa_relative_change']:+.1%} (ДИ {r['cpa_relative_ci'][0]:+.1%}…{r['cpa_relative_ci'][1]:+.1%})")


def test_post_click_cpa_coverage():
    rng = np.random.default_rng(29)
    sims, cover, flags = 2000, 0, 0
    true_change = 0.03 / 0.036 - 1
    for _ in range(sims):
        n = 10000
        xa, xb = rng.binomial(n, 0.03), rng.binomial(n, 0.036)
        sa, sb = rng.gamma(2, 0.3, n).sum(), rng.gamma(2, 0.3, n).sum()
        r = st.post_click_cpa(sa, n, xa, sb, n, xb)
        cover += r["cpa_relative_ci"][0] <= true_change <= r["cpa_relative_ci"][1]
        flags += r["cpc_flag"]
    report("CPA после клика: покрытие интервала, ложные флаги CPC", 0.935 <= cover / sims <= 0.965 and flags / sims < 0.01,
           f"покрытие {cover / sims:.3f}, ложных флагов {flags / sims:.1%}")


def test_unequal_split_vs_statsmodels():
    from statsmodels.stats.power import NormalIndPower
    n = st.sample_size_means(sd=120, mde_abs=10, ratio=9)
    ref = NormalIndPower().solve_power(effect_size=10 / 120, alpha=0.05, power=0.8, ratio=9)
    rng = np.random.default_rng(30)
    na = st.sample_size_two_props(0.03, 0.036, ratio=9)
    nb = math.ceil(9 * na)
    sims, rej = 2000, 0
    for _ in range(sims):
        rej += st.two_prop_test(rng.binomial(na, 0.03), na, rng.binomial(nb, 0.036), nb)["p_value"] < 0.05
    pw = rej / sims
    report("Неравный сплит (холдаут 10%): выборка и мощность", abs(n - math.ceil(ref)) <= 1 and 0.77 <= pw <= 0.83,
           f"средние {n} vs statsmodels {ref:.1f}; доли: контроль {na}, вариант {nb}, мощность {pw:.2f}")


def test_noninferiority_power_and_alpha():
    rng = np.random.default_rng(31)
    plan = st.sample_size_noninferiority_props(0.08, 0.15, ratio=1 / 9)
    na, nb = plan["n_a"], plan["n_b"]
    sims = 3000

    def share_ok(p_b):
        return np.mean([st.noninferiority_two_props(rng.binomial(na, 0.08), na, rng.binomial(nb, p_b), nb,
                                                    plan["margin_abs"], relative=False)["noninferior"]
                        for _ in range(sims)])
    pw, a = share_ok(0.08), share_ok(0.068)
    report("Не хуже (−15%, вариант 10%): мощность и ложный «зелёный свет»", 0.77 <= pw <= 0.85 and a <= 0.06,
           f"вариант {nb}, контроль {na}; мощность {pw:.2f}, ложный вывод на границе {a:.3f}")


def test_noninferiority_lower_is_better():
    r = st.noninferiority_test(diff=0.5, se=0.4, margin_abs=2.0, higher_is_better=False)
    r2 = st.noninferiority_test(diff=1.8, se=0.4, margin_abs=2.0, higher_is_better=False)
    report("Не хуже для CPA (дешевле — лучше)", r["noninferior"] and not r2["noninferior"],
           f"{r['verdict']} / {r2['verdict']}")


def test_dq_ramp_shares():
    import datetime as dt
    rng = np.random.default_rng(32)
    days = [dt.date(2026, 12, 1) + dt.timedelta(days=k) for k in range(21)]
    share = [0.1] * 7 + [0.2] * 7 + [0.5] * 7
    tot = rng.poisson(5000, 21)
    nb = rng.binomial(tot, share)
    na = tot - nb
    ea, eb = rng.binomial(na, 0.08), rng.binomial(nb, 0.08)
    ok_rep = st.data_quality_report(days, na, nb, ea, eb, expected_share_b=share)
    bad_rep = st.data_quality_report(days, na, nb, ea, eb, expected_share_b=0.1)
    ok = (not any("srm_day" in r["flags"] for r in ok_rep["days"]) and not ok_rep["overall_srm"]["srm"]
          and sum("srm_day" in r["flags"] for r in bad_rep["days"]) >= 14)
    report("Постепенная раскатка 10→20→50%: план по дням, без ложного SRM", ok,
           f"с планом по дням флагов SRM {sum('srm_day' in r['flags'] for r in ok_rep['days'])}, "
           f"с одной долей 10% — {sum('srm_day' in r['flags'] for r in bad_rep['days'])}")


def test_mde_both_directions_unequal_split():
    baseline, n_a, ratio = 0.035, 8000, 3
    ok = True
    for direction, sign in (("increase", 1), ("decrease", -1)):
        mde = st.mde_two_props(baseline, n_a, ratio=ratio, direction=direction)
        below = st.sample_size_two_props(baseline, baseline + sign * 0.999 * mde, ratio=ratio)
        above = st.sample_size_two_props(baseline, baseline + sign * 1.001 * mde, ratio=ratio)
        ok &= below > n_a >= above
    report("MDE: прямой и обратный расчёт для неравного сплита", ok, str(n_a))


def test_calendar_coverage_and_unknown_counts():
    r = st.data_quality_report(["2026-01-02", "2026-01-04"], [40, 40], [40, np.nan],
                               [4, 3], [4, np.nan], expected_start="2026-01-01",
                               expected_end="2026-01-05")
    ok = (r["missing_days"] == ["2026-01-01", "2026-01-03", "2026-01-05"]
          and r["unknown_days"] == ["2026-01-04"] and r["overall_srm"]["srm"] is None
          and r["coverage_status"] == "incomplete")
    report("Аудит: пропуски на границах и неизвестный вариант", ok, str(r["missing_days"]))


def test_binary_missing_outcome_bounds():
    r = st.binary_missing_bounds(500, 30, 5, 500, 34, 12)
    expected = (-0.002, 0.032)
    report("Пропуски покупок: границы чувствительности", np.allclose(r["difference_bounds"], expected), str(r))


def test_closed_day_maturity_boundaries():
    r = st.mature_units(["2026-01-02", "2026-01-03"], "2026-01-05", 3, [0, 1])
    ok = (r["mask"].tolist() == [True, False] and r["n_mature_a"] == 1 and r["n_mature_b"] == 0)
    report("Созревание: закрытая дата и граница горизонта", ok, str(r))


def test_documented_purchase_workflow_blocks_incomplete_sources():
    import pandas as pd
    path = Path(__file__).resolve().parents[1] / "skills/ab-test-marketing/references/pipeline.md"
    code = path.read_text(encoding="utf-8").split('```python\n', 1)[1].split('\n```', 1)[0]
    namespace = {}
    exec(compile(code, str(path), "exec"), namespace)
    review = namespace["purchase_review"]
    daily = pd.DataFrame({"date": ["2026-01-02"], "n_a": [1], "n_b": [1]})
    units = pd.DataFrame({"unit_id": ["a", "b"], "assign_date": ["2026-01-02"] * 2,
                          "variant": [0, 1], "purchase": [1, np.nan]})
    inputs = {"start": "2026-01-02", "end": "2026-01-02", "closed_through": "2026-01-06",
              "window_days": 3, "share_b": 0.5}
    complete = units.fillna({"purchase": 0})
    statuses = [review(daily, units, **inputs)["status"],
                review(daily, units.iloc[:1], **inputs)["status"],
                review(daily, complete, **{**inputs, "end": "2026-01-03"})["status"],
                review(daily, complete, **inputs)["status"]]
    expected = ["missing_outcomes", "assignment_reconciliation_failed", "audit_blocked", "estimate_ready"]
    report("Сквозной пример: четыре состояния полноты", statuses == expected, str(statuses))


# ---------------- дополнения после сверки с ШАД A/B Week ----------------

def _ratio_users(rng, n, effect=0.0, events=2):
    """Пользователи с несколькими заказами: num — выручка, den — число заказов (как в курсе ШАД)."""
    mu = rng.uniform(300, 1000, n)
    k = rng.poisson(events - 1, n) + 1
    num = np.array([rng.exponential(m, c).sum() for m, c in zip(mu, k)]) * (1 + effect)
    return num, k.astype(float)


def test_false_positive_risk_known():
    r = st.false_positive_risk(0.05, 0.8, 0.1)
    report("Риск ложного открытия: задача ШАД (α 5%, мощность 80%, 10% идей)",
           abs(r["prob_effect_real"] - 0.64) < 1e-12, f"{r['prob_effect_real']:.3f}")


def test_hash_split_properties():
    ids = [f"u{i}" for i in range(40000)]
    a = st.hash_split(ids, "exp1", 0.1)
    b = st.hash_split(ids, "exp1", 0.1)
    c = st.hash_split(ids, "exp2", 0.5)
    wider = st.hash_split(ids, "exp1", 0.3)
    same = (a["group"] == b["group"]).all()
    nested = (wider["group"][a["group"] == 1] == 1).all()
    share_ok = abs(a["share_b_observed"] - 0.1) < 0.006
    # независимость солей: доля B второго теста одинакова внутри A и B первого
    indep = abs(c["group"][a["group"] == 1].mean() - c["group"][a["group"] == 0].mean()) < 0.03
    ok = same and nested and share_ok and indep and not a["srm"]["srm"]
    report("Хеш-сплит: стабилен, вложен при раскатке, соли независимы", ok,
           f"доля {a['share_b_observed']:.4f}, вложенность {nested}, независимость {indep}")


def test_aa_simulation_catches_event_level_mistake():
    """A/A на данных с повторными заказами: t-тест по заказам (а не по пользователям)
    ложно срабатывает чаще 5%, дельта-метод — нет."""
    rng = np.random.default_rng(11)
    mu = rng.uniform(200, 2000, 3000)
    k = rng.poisson(4, 3000) + 1
    users = np.column_stack([[rng.exponential(m, c).sum() for m, c in zip(mu, k)], k])
    # «плохой» критерий: восстановить заказы и сравнить их как независимые
    def order_level(da, db):
        oa = np.repeat(da[:, 0] / da[:, 1], da[:, 1].astype(int))
        ob = np.repeat(db[:, 0] / db[:, 1], db[:, 1].astype(int))
        return stats.ttest_ind(ob, oa, equal_var=False).pvalue
    good = st.aa_simulation(users, lambda da, db: st.ratio_delta_test(da[:, 0], da[:, 1], db[:, 0], db[:, 1]),
                            n_sims=500, seed=1)
    bad = st.aa_simulation(users, order_level, n_sims=500, seed=1)
    ok = good["valid"] and not bad["valid"]
    report("Синтетический A/A ловит анализ по заказам вместо пользователей", ok,
           f"дельта-метод {good['false_positive_rate']:.3f}, по заказам {bad['false_positive_rate']:.3f}")


def test_aa_simulation_power_matches_formula():
    rng = np.random.default_rng(12)
    x = rng.lognormal(4, 1, 8000)
    sd = x.std(ddof=1)
    mde = st.mde_means(sd, 4000)
    r = st.aa_simulation(x, lambda a, b: st.welch_test(a, b)["p_value"], n_sims=600,
                         effect=mde / x.mean(), seed=2)
    ok = r["power_ci"][0] <= 0.8 <= r["power_ci"][1] or abs(r["power"] - 0.8) < 0.05
    report("Синтетический A/B: мощность на MDE ≈ 80%", ok, f"{r['power']:.3f} {r['power_ci']}")


def test_mde_means_unequal_split_matches_course():
    # формула курса: e = z·σ·sqrt((1+k)/m), k = m/n, m — контроль
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    m, k = 66667, 2.0
    course = z * 500 * math.sqrt((1 + k) / m)
    ours = st.mde_means(500, m, ratio=1 / k)
    report("MDE при неравном сплите = формула курса ШАД", abs(ours - course) < 1e-9, f"{ours:.4f} vs {course:.4f}")


def test_mann_whitney_prob_bruteforce():
    rng = np.random.default_rng(13)
    a, b = rng.exponential(1, 300), rng.exponential(1.2, 250)
    r = st.mann_whitney_test(a, b)
    brute = ((b[:, None] > a[None, :]).mean() + 0.5 * (b[:, None] == a[None, :]).mean())
    ref = stats.mannwhitneyu(b, a).pvalue
    ok = abs(r["prob_b_greater"] - brute) < 1e-12 and abs(r["p_value"] - ref) < 1e-12
    report("Манн–Уитни: P(B>A) и p = прямой расчёт и scipy", ok, f"{r['prob_b_greater']:.4f}")


def test_linearization_agrees_with_delta():
    rng = np.random.default_rng(14)
    na_, da = _ratio_users(rng, 6000)
    nb_, db = _ratio_users(rng, 6000, effect=0.04)
    num, den = np.concatenate([na_, nb_]), np.concatenate([da, db])
    t = np.r_[np.zeros(6000), np.ones(6000)].astype(int)
    lin = st.linearize(num, den, t)
    w = st.welch_test(lin["values"][t == 0], lin["values"][t == 1])
    d = st.ratio_delta_test(na_, da, nb_, db)
    scaled = w["diff"] / lin["mean_den_b"]
    ok = abs(w["p_value"] - d["p_value"]) < 0.02 and abs(scaled - d["diff"]) < 1e-6 * abs(d["diff"]) + 1e-9
    report("Линеаризация: тот же вывод, что дельта-метод", ok,
           f"p {w['p_value']:.4f} vs {d['p_value']:.4f}; эффект {scaled:.3f} vs {d['diff']:.3f}")


def test_bucket_and_poisson_bootstrap_valid():
    rng = np.random.default_rng(99)
    p_b = []
    for _ in range(800):
        na_, da = _ratio_users(rng, 3000)
        nb_, db = _ratio_users(rng, 3000)
        p_b.append(st.bucket_test(na_, nb_, da, db, n_buckets=100)["p_value"])
    u = st.pvalue_uniformity(p_b)
    na_, da = _ratio_users(rng, 5000)
    nb_, db = _ratio_users(rng, 5000, effect=0.03)
    pb = st.poisson_bootstrap_test(na_, nb_, da, db, n_boot=2000)
    d = st.ratio_delta_test(na_, da, nb_, db)
    close = abs(pb["se"] / d["se"] - 1) < 0.08
    report("Бакеты: A/A честный; пуассоновский бутстреп ≈ дельта-метод", u["valid"] and close,
           f"FPR бакетов {u['false_positive_rate']:.3f}; se бутстрепа/дельты {pb['se'] / d['se']:.3f}")


def test_quantile_test_needs_clusters():
    """Медиана суммы заказа, у пользователя несколько заказов с общим уровнем:
    без учёта пользователей интервал узкий (FPR > 5%), с clusters — честный."""
    rng = np.random.default_rng(16)

    def orders(n):
        lvl = rng.lognormal(6, 0.8, n)
        k = rng.poisson(3, n) + 1
        uid = np.repeat(np.arange(n), k)
        return rng.exponential(np.repeat(lvl, k)), uid
    p_iid, p_cl = [], []
    for _ in range(300):
        xa, ua = orders(1500)
        xb, ub = orders(1500)
        p_iid.append(st.quantile_test(xa, xb, 0.5)["p_value"])
        p_cl.append(st.quantile_test(xa, xb, 0.5, ua, ub)["p_value"])
    iid, cl = st.pvalue_uniformity(p_iid), st.pvalue_uniformity(p_cl)
    ok = cl["valid"] and not iid["valid"]
    report("Квантили событий: нужен учёт пользователей", ok,
           f"FPR без clusters {iid['false_positive_rate']:.3f}, с clusters {cl['false_positive_rate']:.3f}")


def test_mde_from_data_power():
    rng = np.random.default_rng(17)
    base = rng.lognormal(3, 0.5, 4000)
    r = st.mde_from_data(base[:2000], base[2000:])
    hits = 0
    for _ in range(500):
        a = rng.lognormal(3, 0.5, 2000)
        b = rng.lognormal(3, 0.5, 2000) + r["mde_abs"]
        hits += st.welch_test(a, b)["p_value"] < 0.05
    report("MDE задним числом: мощность на нём ≈ 80%", abs(hits / 500 - 0.8) < 0.06, f"{hits / 500:.3f}")


def test_simplified_obf_formula_inflates_alpha():
    """Упрощённая формула OBF из учебных ноутбуков против точных границ gsd_boundaries."""
    rng = np.random.default_rng(18)
    K = 5
    naive = np.array([stats.norm.ppf(1 - 0.05 / (2 * math.sqrt(K / k))) for k in range(1, K + 1)])
    exact = np.array(st.gsd_boundaries(K)["z_bounds"])
    z = np.cumsum(rng.normal(size=(200_000, K)), axis=1) / np.sqrt(np.arange(1, K + 1))
    f_naive = (np.abs(z) > naive).any(axis=1).mean()
    f_exact = (np.abs(z) > exact).any(axis=1).mean()
    ok = f_naive > 0.09 and abs(f_exact - 0.05) < 0.003
    report("OBF: упрощённая формула ≈ 10% ложных, точные границы 5%", ok,
           f"упрощённая {f_naive:.3f}, gsd_boundaries {f_exact:.3f}")


if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for f in fns:
        try:
            f()
        except AssertionError:
            failed += 1
    w = max(len(n) for n, _, _ in RESULTS)
    for name, ok, detail in RESULTS:
        print(f"{'OK ' if ok else 'FAIL'} {name:<{w}}  {detail}")
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} проверок пройдено")
    sys.exit(1 if failed else 0)
