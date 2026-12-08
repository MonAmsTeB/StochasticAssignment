"""Hypothesis tests A and B, both chi-square goodness of fit.

Test A: are bar arrivals Poisson?
H0: the number of arrivals at a bar in turn t follows Poisson(lambda_b(t)), with lambda_b(t) = n * q_t
    from the exact one-person chain (exact.bar_arrival_rate).
H1: it does not.
Data: the arrival count at one fixed bar and turn, one count per independent game.

Test B: do the simulated times home match the exact chain?
H0: the turn in which a person gets home, given home by t_max, follows f_home(t) / P(home by t_max)
    from the master equation (exact.time_pmf).
H1: it does not.
Data: the turn in which person 1 gets home, one per independent game (games in which person 1 is not home by
    t_max are left out).
"""
from dataclasses import replace

import numpy as np
from scipy import stats

from exact import bar_arrival_rate, time_pmf
from simulate import HOME, play


def chi2_gof(observed, expected, min_expected=5.0):
    """Chi-square goodness-of-fit test.

    Neighbouring categories are merged from left to right until every expected count is at least
    `min_expected`; a leftover tail is added to the last category. `first` is the index of the first
    original category in each merged category.
    """
    O, E, first = [], [], []
    o = e = 0.0
    start = 0
    for i, (oi, ei) in enumerate(zip(observed, expected)):
        o, e = o + oi, e + ei
        if e >= min_expected:
            O.append(o)
            E.append(e)
            first.append(start)
            o = e = 0.0
            start = i + 1
    if e > 0 or o > 0:
        if O:
            O[-1] += o
            E[-1] += e
        else:
            O.append(o)
            E.append(e)
            first.append(0)
    O, E = np.array(O), np.array(E)
    stat = float(np.sum((O - E) ** 2 / E))
    df = len(O) - 1
    return dict(stat=stat, df=df, p=float(stats.chi2.sf(stat, df)), observed=O, expected=E, first=np.array(first))


def poisson_test(counts, lam, alpha=0.05):
    """H0: counts ~ Poisson(lam). lam is not estimated from the data, so df = categories - 1."""
    counts = np.asarray(counts)
    K = int(max(counts.max(), stats.poisson.ppf(0.9999, lam))) + 1
    observed = np.bincount(np.minimum(counts, K), minlength=K + 1)  # last category: K or more
    expected = len(counts) * np.append(stats.poisson.pmf(np.arange(K), lam), stats.poisson.sf(K - 1, lam))
    result = chi2_gof(observed, expected)
    result["reject"] = result["p"] < alpha
    return result


def busiest_bar(board, p, turns=200):
    """The bar with the most expected arrivals over the night."""
    return int(np.argmax(bar_arrival_rate(board, p, turns).sum(axis=1)))


def arrival_test(board, p, bar, turn, R, seed=0):
    """Play R games until `turn` and test the arrivals at `bar` in that turn against Poisson(lambda)."""
    lam = bar_arrival_rate(board, p, turn)[bar, turn]
    q = replace(p, t_max=turn)
    counts = [play(board, q, np.random.default_rng([seed, r]))["arrivals"][bar, turn] for r in range(R)]
    result = poisson_test(counts, lam)
    result.update(lam=lam, counts=np.array(counts))
    return result


def time_test(board, p, R, width=20, seed=0, alpha=0.05):
    """Test B: play R games and test the turn in which person 1 gets home against the exact chain.

    Turns are first grouped in bins of `width` turns (1-20, 21-40, ...); chi2_gof then merges bins with small
    expected counts. The exact distribution is not estimated from the data, so df = categories - 1.
    """
    f_home, _ = time_pmf(board, p, p.t_max)
    times = []
    for r in range(R):
        res = play(board, p, np.random.default_rng([seed, r]))
        if res["status"][0] == HOME:
            times.append(res["t_end"][0])
    times = np.array(times)
    edges = np.arange(1, p.t_max + width + 1, width)  # bin k holds turns edges[k] .. edges[k+1] - 1
    observed = np.histogram(times, bins=edges)[0]
    expected = len(times) * np.add.reduceat(f_home[1:], edges[:-1] - 1) / f_home[1:].sum()
    result = chi2_gof(observed, expected)
    result["reject"] = result["p"] < alpha
    lo = edges[result["first"]]
    result.update(times=times, lo=lo, hi=np.append(lo[1:] - 1, p.t_max), p_home=f_home[1:].sum(),
                  mean_exact=(np.arange(p.t_max + 1) * f_home).sum() / f_home[1:].sum())
    return result
