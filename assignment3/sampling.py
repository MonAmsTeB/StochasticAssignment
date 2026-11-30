"""Taxi jump lengths: a truncated power law P(l) ~ l^-(1+alpha) for l = 1..lmax (a Lévy flight on the board)."""
import numpy as np


def taxi_pmf(alpha, lmax):
    """Jump lengths 1..lmax and their probabilities."""
    lengths = np.arange(1, lmax + 1)
    w = lengths ** -(1.0 + alpha)
    return lengths, w / w.sum()


def envelope_constant(alpha, lmax):
    """M such that P(l) <= M * (1/lmax) for every l, with a uniform proposal. Acceptance rate = 1/M."""
    _, pmf = taxi_pmf(alpha, lmax)
    return lmax * pmf[0]


def taxi_lengths(alpha, lmax, size, rng):
    """Rejection sampling with a uniform proposal on 1..lmax.

    A candidate l is accepted with probability P(l) / (M * 1/lmax) = l^-(1+alpha).
    Returns the sampled lengths and the number of proposals that were needed.
    """
    out = np.empty(size, dtype=int)
    filled = proposals = 0
    while filled < size:
        m = size - filled
        candidates = rng.integers(1, lmax + 1, m)
        accepted = candidates[rng.random(m) <= candidates ** -(1.0 + alpha)]
        out[filled:filled + len(accepted)] = accepted
        filled += len(accepted)
        proposals += m
    return out, proposals


def taxi_lengths_inverse(alpha, lmax, size, rng):
    """Inverse-transform sampling, used as a cross-check of the rejection sampler."""
    lengths, pmf = taxi_pmf(alpha, lmax)
    i = np.searchsorted(np.cumsum(pmf), rng.random(size), side="right")
    return lengths[np.minimum(i, lmax - 1)]
