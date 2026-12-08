"""Sensitivity analysis (Sensitivity lecture): one-at-a-time, elasticities, Morris screening, Sobol indices.

Every model evaluation plays R nights with the Monte Carlo game and averages the outputs.
The 'dummy' input does not change the game, it only sets the random seed. So its indices measure pure
Monte Carlo noise (the noise floor), and two evaluations with the same dummy value use the same random
numbers (common random numbers), which makes the effects of the real inputs less noisy.
The board size (15 x 15), the taxi rate and the edge rule are not inputs: they stay at the baseline.
"""
from dataclasses import replace

import numpy as np

from board import city
from config import BASE
from simulate import run

INPUTS = {  # name: (low, high, integer)
    "b": (0.0, 0.4, False),
    "alpha": (1.0, 3.0, False),
    "n": (10, 500, True),
    "c": (1, 5, True),
    "dummy": (0.0, 1.0, False),
}
OUTPUTS = ["frac_home_100", "p_out", "mean_time_home", "t_half", "mean_queue", "max_queue", "mean_wait"]
BASELINE = {name: getattr(BASE, name, 0.5) for name in INPUTS}


def to_values(u):
    """Map a point of the unit cube to input values (integers spread evenly over their range)."""
    values = {}
    for (name, (lo, hi, integer)), ui in zip(INPUTS.items(), u):
        values[name] = min(int(lo + ui * (hi - lo + 1)), hi) if integer else lo + ui * (hi - lo)
    return values


def setup(values, seed=0):
    """Game parameters for these input values (missing inputs stay at the baseline) and the random seed."""
    p = replace(BASE, **{k: v for k, v in values.items() if k != "dummy"})
    dummy = values.get("dummy", BASELINE["dummy"])
    return p, seed * 10 ** 10 + int(round(dummy * 1e9))


def model(values, R, seed=0):
    """Mean outputs over R nights for the given input values."""
    p, s = setup(values, seed)
    res = run(city(p.N), p, R, s)
    return {k: np.nanmean(v) if np.isfinite(v).any() else np.nan for k, v in res.items()}


def oat(levels, R, seed=0):
    """One-at-a-time: vary each input over its range, others at the baseline.

    Returns {input: (values, mean[level, output], 95% half-width[level, output])}.
    """
    result = {}
    for name, (lo, hi, integer) in INPUTS.items():
        xs = np.linspace(lo, hi, levels)
        if integer:
            xs = np.unique(np.round(xs).astype(int))
        means, halfs = [], []
        for x in xs:
            p, s = setup({name: x}, seed)
            res = run(city(p.N), p, R, s)
            means.append([np.nanmean(res[o]) for o in OUTPUTS])
            halfs.append([1.96 * np.nanstd(res[o], ddof=1) / np.sqrt(R) for o in OUTPUTS])
        result[name] = (xs, np.array(means), np.array(halfs))
    return result


def elasticities(R, seed=0, rel=0.1):
    """E_i = dY/dX_i * X_i / Y at the baseline, by a central difference with the same random numbers.

    Integer inputs move by at least 1. An input with baseline 0 gets NaN (elasticity undefined).
    Night r of the low and the high run use the same seed, so the R differences are paired;
    their spread gives a 95% half-width for E (the band to report, not only the number).
    Returns {input: {output: (E, half_width)}}.
    """
    y0 = model({}, R, seed)
    result = {}
    for name, (lo, hi, integer) in INPUTS.items():
        x0 = BASELINE[name]
        if x0 == 0:
            result[name] = {o: (np.nan, np.nan) for o in OUTPUTS}
            continue
        step = max(1, round(rel * x0)) if integer else rel * x0
        lo_x, hi_x = max(lo, x0 - step), min(hi, x0 + step)
        y_lo, y_hi = [run(city(p.N), p, R, s) for p, s in (setup({name: lo_x}, seed), setup({name: hi_x}, seed))]
        result[name] = {}
        for o in OUTPUTS:
            d = y_hi[o] - y_lo[o]                     # one difference per night
            d = d[np.isfinite(d)]
            scale = x0 / ((hi_x - lo_x) * y0[o])
            half = 1.96 * np.std(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            result[name][o] = (np.mean(d) * scale, abs(half * scale))
    return result


def morris(r, R, seed=0, levels=4):
    """Morris screening with r trajectories on a grid of `levels` levels, jump delta = levels / (2(levels-1)).

    Each trajectory steps every input once (k+1 runs). Elementary effects are in output units per
    unit of the scaled [0, 1] input. Returns {output: (mu_star[k], sigma[k])}.
    """
    k = len(INPUTS)
    delta = levels / (2 * (levels - 1))
    grid = np.arange(levels) / (levels - 1)
    starts = grid[grid <= 1 - delta + 1e-9]
    ee = np.zeros((r, k, len(OUTPUTS)))
    for j in range(r):
        rng = np.random.default_rng([seed, j])
        u = rng.choice(starts, size=k)
        y = model(to_values(u), R, seed)
        for i in rng.permutation(k):
            u = u.copy()
            u[i] += delta
            y_new = model(to_values(u), R, seed)
            ee[j, i] = [(y_new[o] - y[o]) / delta for o in OUTPUTS]
            y = y_new
    return {o: (np.nanmean(np.abs(ee[:, :, m]), axis=0), np.nanstd(ee[:, :, m], axis=0, ddof=1))
            for m, o in enumerate(OUTPUTS)}


def sobol(N, R, seed=0, n_boot=500):
    """First-order and total Sobol indices with the A / B / A_B tables (N(k+2) model runs).

    S_i  = mean( f(B) * (f(A_B^i) - f(A)) ) / Var(Y)
    S_Ti = mean( (f(A) - f(A_B^i))^2 ) / (2 Var(Y))
    The outputs are centred (their mean subtracted) first. That does not change what S_i estimates, because
    f(A_B^i) - f(A) has mean zero, but it removes a lot of noise when the mean is large compared to the spread.
    Row j of A_B^i has the same dummy (seed) as row j of A, except for i = dummy. Bands: bootstrap over rows (95%).
    Returns S1, ST with shape (k, outputs) and their bands with shape (2, k, outputs).
    """
    k = len(INPUTS)
    rng = np.random.default_rng(seed)
    A, B = rng.random((N, k)), rng.random((N, k))

    def evaluate(U):
        ys = [model(to_values(u), R, seed) for u in U]
        return np.array([[y[o] for o in OUTPUTS] for y in ys])

    fA, fB = evaluate(A), evaluate(B)
    fAB = np.empty((k, N, len(OUTPUTS)))
    for i in range(k):
        AB = A.copy()
        AB[:, i] = B[:, i]
        fAB[i] = evaluate(AB)

    def indices(rows):
        S1, ST = np.full((k, len(OUTPUTS)), np.nan), np.full((k, len(OUTPUTS)), np.nan)
        for m in range(len(OUTPUTS)):  # skip rows where this output is undefined (e.g. nobody got home)
            ok = rows[np.isfinite(fA[rows, m]) & np.isfinite(fB[rows, m]) & np.isfinite(fAB[:, rows, m]).all(axis=0)]
            f0 = np.mean(np.concatenate([fA[ok, m], fB[ok, m]]))
            a, b, ab = fA[ok, m] - f0, fB[ok, m] - f0, fAB[:, ok, m] - f0  # centred
            var = np.var(np.concatenate([a, b]), ddof=1)
            S1[:, m] = np.mean(b * (ab - a), axis=1) / var
            ST[:, m] = 0.5 * np.mean((a - ab) ** 2, axis=1) / var
        return S1, ST

    S1, ST = indices(np.arange(N))
    boot = [indices(rng.integers(0, N, N)) for _ in range(n_boot)]
    S1_band = np.percentile([b[0] for b in boot], [2.5, 97.5], axis=0)
    ST_band = np.percentile([b[1] for b in boot], [2.5, 97.5], axis=0)
    return S1, ST, S1_band, ST_band
