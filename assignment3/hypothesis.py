"""Hypothesis test A: are bar arrivals Poisson?

H0: the number of arrivals at a bar in turn t follows Poisson(lambda_b(t)), with lambda_b(t) = n * q_t
    from the exact one-person chain (exact.bar_arrival_rate).
H1: it does not.
Data: the arrival count at one fixed bar and turn, one count per independent game.
"""
from dataclasses import replace

import numpy as np
from scipy import stats

from exact import bar_arrival_rate
from simulate import play


def chi2_gof(observed, expected, min_expected=5.0):
    """Chi-square goodness-of-fit test.

    Neighbouring categories are merged from left to right until every expected count is at least
    `min_expected`; a leftover tail is added to the last category.
    """
    O, E = [], []
    o = e = 0.0
    for oi, ei in zip(observed, expected):
        o, e = o + oi, e + ei
        if e >= min_expected:
            O.append(o)
            E.append(e)
            o = e = 0.0
    if e > 0 or o > 0:
        if O:
            O[-1] += o
            E[-1] += e
        else:
            O.append(o)
            E.append(e)
    O, E = np.array(O), np.array(E)
    stat = float(np.sum((O - E) ** 2 / E))
    df = len(O) - 1
    return dict(stat=stat, df=df, p=float(stats.chi2.sf(stat, df)), observed=O, expected=E)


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
