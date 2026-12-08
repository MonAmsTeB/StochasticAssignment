"""Validation: the code against exact answers."""
from dataclasses import replace

import numpy as np

from board import alley
from config import BASE
from exact import absorption, time_pmf, transition_matrix
from hypothesis import chi2_gof
from sampling import envelope_constant, taxi_lengths, taxi_lengths_inverse, taxi_pmf
from simulate import HOME, play


def gamblers_ruin(L, b, k):
    """Gambler's ruin in the alley (canal at 0, home at L-1, start k, mirror edges, no taxis).

    In a turn where the person moves, the step goes toward home with prob. p and away with q = 1 - p.
    Returns P(home) and the expected number of turns.
    """
    up, down = b + (1 - b) / 4, (1 - b) / 4
    p, q = up / (up + down), down / (up + down)
    n, k = L - 1, np.asarray(k, dtype=float)
    if b == 0:
        p_home, moves = k / n, k * (n - k)
    else:
        r = q / p
        p_home = (1 - r ** k) / (1 - r ** n)
        moves = (n * p_home - k) / (p - q)
    return p_home, moves / (up + down)


def ruin_check(L=11, b=0.2, people=2000, seed=0):
    """Formula vs exact chain vs Monte Carlo for every start square of the alley."""
    starts = np.arange(1, L - 1)
    p = replace(BASE, b=b, tau=0.0, loop=False, p_edge=0.0, n=people, c=people, t_max=100_000)
    formula, formula_turns = gamblers_ruin(L, b, starts)
    P, ch = transition_matrix(alley(L, 1), p)
    p_home, _, turns = absorption(P)
    exact = np.array([p_home[ch["idx"][(k, 0)]] for k in starts])
    exact_turns = np.array([turns[ch["idx"][(k, 0)]] for k in starts])
    mc = np.array([np.mean(play(alley(L, k), p, np.random.default_rng([seed, k]))["status"] == HOME)
                   for k in starts])
    ci = 1.96 * np.sqrt(mc * (1 - mc) / people)
    return dict(starts=starts, formula=formula, exact=exact, mc=mc, ci=ci,
                formula_turns=formula_turns, exact_turns=exact_turns)


def mc_convergence(board, sizes, games, seed=0):
    """Root-mean-square error of the Monte Carlo estimate of P(get home by turn 100) against the exact chain,
    per sample size.

    Bars never have a line here (c = n), so people are independent and the exact chain is exact.
    That also means every group of m people within one simulation is itself an independent simulation of
    m people, so each of the `games` simulations of max(sizes) people gives max(sizes) // m estimates for size m
    (batch means). Returns the number of estimates per size as `repeats`.
    """
    n = max(sizes)
    p = replace(BASE, n=n, c=n)
    exact = time_pmf(board, p, 100)[0].sum()
    homes = [home_by(play(board, p, np.random.default_rng([seed, g]))) for g in range(games)]
    rmse, repeats = [], []
    for m in sizes:
        estimates = np.concatenate([home[:n // m * m].reshape(-1, m).mean(axis=1) for home in homes])
        rmse.append(np.sqrt(np.mean((estimates - exact) ** 2)))
        repeats.append(len(estimates))
    return dict(sizes=np.array(sizes), rmse=np.array(rmse), repeats=np.array(repeats),
                theory=np.sqrt(exact * (1 - exact) / np.array(sizes)), exact=exact)


def home_by(res, turn=100):
    """Per person: home by this turn?"""
    return (res["status"] == HOME) & (res["t_end"] <= turn)


def sampler_check(alpha=BASE.alpha, lmax=BASE.N - 1, size=100_000, seed=0):
    """Rejection sampler vs the target power law: frequencies, acceptance rate vs 1/M, chi-square test."""
    rng = np.random.default_rng(seed)
    lengths, pmf = taxi_pmf(alpha, lmax)
    rejection, proposals = taxi_lengths(alpha, lmax, size, rng)
    inverse = taxi_lengths_inverse(alpha, lmax, size, rng)
    counts = np.bincount(rejection, minlength=lmax + 1)[1:]
    return dict(lengths=lengths, pmf=pmf, freq_rejection=counts / size,
                freq_inverse=np.bincount(inverse, minlength=lmax + 1)[1:] / size,
                acceptance=size / proposals, one_over_M=1 / envelope_constant(alpha, lmax),
                test=chi2_gof(counts, size * pmf))


def littles_law(res):
    """Per bar: time-average number in the bar L, arrival rate lambda and mean time in the bar W."""
    turns = res["turns"]
    L = res["in_bar"][:, 1:turns + 1].mean(axis=1)
    lam = res["arrivals"][:, 1:turns + 1].sum(axis=1) / turns
    stays = res["stays"]
    W = np.array([stays[stays[:, 0] == b, 1].mean() if np.any(stays[:, 0] == b) else 0.0
                  for b in range(len(L))])
    return L, lam, W
