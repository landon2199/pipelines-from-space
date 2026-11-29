"""The estimators: the weighted median and the stratified bootstrap.

Statewide results are weighted medians: each segment counts with its sampling weight (or the km of pipe it stands
for). Their 95% intervals come from a bootstrap that resamples segments within their sampling strata.
"""

import numpy as np
import pandas as pd


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    """Weighted median of the values v with weights w (NumPy arrays): going up from the smallest value, the first
    value at which the running total of the weights reaches half of all the weight."""
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


# ---- Other location estimators, for comparing statistics (Oct 21: "a better, more inclusive statistic") -------------
def wmean(v: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean."""
    return float(np.sum(v * w) / np.sum(w))


def wtrimmed(v: np.ndarray, w: np.ndarray, cut: float = 0.10) -> float:
    """Weighted trimmed mean: the weighted mean of the values whose share of the weight lies between the cut and 1 - cut
    quantiles (each tail loses `cut` of the weight)."""
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w) / w.sum()
    keep = (c > cut) & (c - w / w.sum() < 1 - cut)
    return float(np.sum(v[keep] * w[keep]) / np.sum(w[keep]))


def whuber(v: np.ndarray, w: np.ndarray, k: float = 1.345, iters: int = 100) -> float:
    """Weighted Huber M-estimate of location (Huber 1964): values within k robust scales of the estimate count fully,
    farther ones with weight k/distance. Starts at the weighted median, scale = 1.4826 x the weighted median absolute
    deviation, iterated (reweighted means) to convergence. k = 1.345 keeps 95% efficiency for normal data."""
    mu = wmedian(v, w)
    s = 1.4826 * wmedian(np.abs(v - mu), w)
    if s == 0:
        return mu
    for _ in range(iters):
        u = w * np.minimum(1.0, k / np.maximum(np.abs(v - mu) / s, 1e-12))
        new = float(np.sum(u * v) / np.sum(u))
        if abs(new - mu) < 1e-9 * s:
            return new
        mu = new
    return mu


def row_trimmed(m: np.ndarray, cut: float = 0.20) -> np.ndarray:
    """Each row's trimmed mean over its finite values (NaN ignored): floor(cut x n) values dropped from each end."""
    s = np.sort(m, axis=1)  # NaN sort last
    n = np.isfinite(m).sum(1)
    k = np.floor(cut * n).astype(int)
    j = np.arange(m.shape[1])[None, :]
    keep = (j >= k[:, None]) & (j < (n - k)[:, None])
    cnt = keep.sum(1)
    return np.where(cnt > 0, np.where(keep, s, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)


def strata_groups(strata, sort: bool = True) -> list[np.ndarray]:
    """The row positions of each stratum: strata in sorted order, or with sort=False in order of first appearance.
    Rows with no stratum are left out. The order decides which random draws go to which stratum, so a script that
    must repeat its earlier intervals keeps its own order."""
    codes, uniques = pd.factorize(np.asarray(strata, dtype=object), sort=sort)
    return [np.flatnonzero(codes == k) for k in range(len(uniques))]


def resample(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One stratified bootstrap draw: from each stratum, as many rows as it has, drawn with replacement. Returns row
    positions, stratum by stratum."""
    return np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])


def bootstrap(stat, groups: list[np.ndarray], draws: int, rng: np.random.Generator) -> list:
    """stat(rows) for each of `draws` stratified bootstrap draws, rows being the drawn row positions."""
    return [stat(resample(groups, rng)) for _ in range(draws)]


# ---- H3: does a spill's effect fade with distance? (analysis plan 7.5, D47) ------------------------------------------
# A ring's distance is the area-weighted mean distance of its pixels from the spill point, 2/3 (r2^3 - r1^3) / (r2^2 - r1^2)
RING_DISTANCE_M = {
    r: 2 / 3 * (b**3 - a**3) / (b**2 - a**2)
    for r, (a, b) in {"0-25": (0, 25), "25-50": (25, 50), "50-100": (50, 100), "100-200": (100, 200)}.items()
}


def unit_slopes(wide: pd.DataFrame) -> pd.Series:
    """Each unit's least-squares slope of its effect on log10 ring distance (rings as columns, from the spill point
    out): positive when the effect weakens (rises towards zero) outward. Units missing a ring are left out."""
    w = wide.dropna()
    x = np.log10([RING_DISTANCE_M[str(r)] for r in w.columns])
    xc = x - x.mean()
    return pd.Series(w.to_numpy(float) @ xc / (xc @ xc), index=w.index, name="slope")


def slope_test(slopes, rng: np.random.Generator, boot: int = 4000, alternative: str = "greater") -> dict:
    """The two-stage summary-measures test (Matthews et al. 1990): one slope per unit, then across units a t test and a
    Wilcoxon signed-rank test (Wilcoxon 1945) that the mean slope is positive (alternative "greater", H3's direction;
    "two-sided" for the time placebo), with a two-sided t interval and a bias-corrected and accelerated bootstrap interval
    (Efron and Tibshirani 1993). Valid when a unit's rings are correlated and units fade at different rates, because each
    unit contributes one independent number."""
    from scipy import stats

    s = np.asarray(slopes, float)
    s = s[np.isfinite(s)]
    if len(s) < 5:
        return {"n": len(s)}
    t = stats.ttest_1samp(s, 0.0, alternative=alternative)
    ci = stats.ttest_1samp(s, 0.0).confidence_interval(0.95)
    bca = stats.bootstrap((s,), np.mean, n_resamples=boot, method="BCa", rng=rng).confidence_interval
    return {
        "n": len(s),
        "mean_slope": float(s.mean()),
        "t_lo95": float(ci.low),
        "t_hi95": float(ci.high),
        "bca_lo95": float(bca.low),
        "bca_hi95": float(bca.high),
        "t_p": float(t.pvalue),
        "alternative": alternative,
        "wilcoxon_p": float(stats.wilcoxon(s, alternative=alternative).pvalue) if np.any(s != 0) else 1.0,
        "share_fading": float(np.mean(s > 0)),
    }


def placebo_in_space(
    real: pd.Series, fakes: pd.Series, rng: np.random.Generator, draws: int = 2000, alternative: str = "greater"
) -> dict:
    """Placebo-in-space inference (Abadie, Diamond and Hainmueller 2010): real holds each spill's slope, fakes each fake
    spill's slope indexed by (spill_id, site_id). The fakes of one spill are built from the same comparison spots and
    are not independent (two-spot fakes are exact mirror images), so each draw takes ONE fake per spill. Compared on the
    spills that have fakes: the real mean slope against the draws' mean slopes (p = share of draws at least as large),
    and how often a draw's own one-sided t test reaches p < 0.05 (about 5% if the control behaves). alternative
    "less" (H2: a spill lowers NDVI) asks instead how often a draw's mean is at least as negative as the real one."""
    from scipy import stats

    if alternative not in ("greater", "less"):
        raise ValueError(f"alternative must be greater or less, not {alternative}")
    fakes = fakes.dropna()
    pools = {s: g.to_numpy(float) for s, g in fakes.groupby(level=0)}
    spills = [s for s in real.dropna().index if s in pools]
    if len(spills) < 5:
        return {"n_spills": len(spills)}
    real_mean = float(real.loc[spills].mean())
    means, hits = np.empty(draws), 0
    for b in range(draws):
        pick = np.array([pools[s][rng.integers(len(pools[s]))] for s in spills])
        means[b] = pick.mean()
        hits += stats.ttest_1samp(pick, 0.0, alternative=alternative).pvalue < 0.05
    return {
        "n_spills": len(spills),
        "n_fakes": int(sum(len(pools[s]) for s in spills)),
        "real_mean_slope": real_mean,
        "fake_mean_slope": float(means.mean()),
        "fake_lo95": float(np.quantile(means, 0.025)),
        "fake_hi95": float(np.quantile(means, 0.975)),
        "p": float((1 + np.sum(means >= real_mean if alternative == "greater" else means <= real_mean)) / (draws + 1)),
        "fake_false_alarm_rate": hits / draws,
    }


def smallest_detectable(values, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest mean a one-sided one-sample t test on these units would detect with the given power (normal
    approximation with t quantiles: (t_(1-alpha) + t_power) x sd / sqrt(n)), for reporting a "no" against the effect
    the data could have found (plan Section 8, D48)."""
    from scipy import stats

    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return float("nan")
    df = len(v) - 1
    return float((stats.t.ppf(1 - alpha, df) + stats.t.ppf(power, df)) * v.std(ddof=1) / np.sqrt(len(v)))


def ordered_effect_tests(wide: pd.DataFrame, rng: np.random.Generator, boot: int = 4000) -> dict:
    """H3's tests on effects by distance: one unit (a spill) per row, its rings as columns from the spill point
    outward; only units with a value in every ring count (a paired design).
      - each ring's mean with a percentile bootstrap interval over units (Efron and Tibshirani 1993);
      - the main test (after the Oct 18 review): slope_test on unit_slopes, the two-stage summary-measures test;
      - each pair of neighboring rings: the inner minus the outer effect, its mean with a bootstrap interval, and a
        one-sided Wilcoxon signed-rank test that the inner one is the more negative, Holm-adjusted over the pairs
        (Holm 1979); each difference is one number per unit, so ring correlation does not bias it;
      - as specified first (D47), kept for the record: Page's L test (Page 1963) and a linear mixed model with a random
        intercept per unit (Laird and Ware 1982). The review found both too liberal here: neighboring rings are highly
        correlated, which breaks Page's exchangeability (about 13% false alarms at 5% in simulation), and a random
        intercept alone ignores that units fade at different rates (standard errors 1.5-1.8x too small).
    Columns must be ring names of RING_DISTANCE_M (e.g. "0-25"), in order from the spill point."""
    import warnings
    from scipy import stats
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests

    rings = [str(c) for c in wide.columns]
    w = wide.dropna()
    out = {"rings": rings, "n": len(w)}
    if len(w) < 5:
        return out
    x = w.to_numpy(float)
    n, k = x.shape
    draws = x[rng.integers(0, n, (boot, n))]  # boot x n x k
    means = draws.mean(axis=1)
    out["by_ring"] = [
        {
            "ring": r,
            "mean": float(x[:, j].mean()),
            "median": float(np.median(x[:, j])),
            "lo95": float(np.quantile(means[:, j], 0.025)),
            "hi95": float(np.quantile(means[:, j], 0.975)),
        }
        for j, r in enumerate(rings)
    ]
    out["slopes"] = slope_test(unit_slopes(w), rng, boot)
    pairs = []
    for j in range(k - 1):
        d = x[:, j] - x[:, j + 1]
        dm = draws[:, :, j].mean(axis=1) - draws[:, :, j + 1].mean(axis=1)
        p = float(stats.wilcoxon(d, alternative="less").pvalue) if np.any(d != 0) else 1.0
        pairs.append(
            {
                "inner": rings[j],
                "outer": rings[j + 1],
                "mean_difference": float(d.mean()),
                "lo95": float(np.quantile(dm, 0.025)),
                "hi95": float(np.quantile(dm, 0.975)),
                "share_inner_more_negative": float(np.mean(d < 0)),
                "wilcoxon_p": p,
            }
        )
    holm = multipletests([q["wilcoxon_p"] for q in pairs], method="holm")[1]
    for q, h in zip(pairs, holm):
        q["holm_p"] = float(h)
    out["pairs"] = pairs
    page = stats.page_trend_test(x, predicted_ranks=list(range(1, k + 1)))
    out["page"] = {"L": float(page.statistic), "p": float(page.pvalue), "method": page.method}
    long = pd.DataFrame(
        {
            "unit": np.repeat(np.arange(n), k),
            "effect": x.ravel(),
            "log10_distance": np.tile(np.log10([RING_DISTANCE_M[r] for r in rings]), n),
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = smf.mixedlm("effect ~ log10_distance", long, groups=long["unit"]).fit(reml=True)
    ci = fit.conf_int().loc["log10_distance"]
    out["mixed"] = {
        "slope": float(fit.params["log10_distance"]),
        "lo95": float(ci[0]),
        "hi95": float(ci[1]),
        "p": float(fit.pvalues["log10_distance"]),
        "converged": bool(fit.converged),
        "warnings": sorted({str(c.message)[:120] for c in caught}),
    }
    return out
