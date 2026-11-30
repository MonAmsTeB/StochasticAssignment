"""Continuum limit: the board walk in a 1D alley versus the SDE dX = v dt + sqrt(2D) dW.

Alley: canal at x = 0, home at x = 1, cells of size l = 1/(L-1), mirror edges, no taxis.
Per turn a person steps toward home with prob. b + (1-b)/4, away with (1-b)/4 and stays put with (1-b)/2, so
    drift  v = b l / dt,    diffusion  D = ((1+b)/2 - b^2) l^2 / (2 dt).
Only the ratio gamma = v/D matters for P(home). For Brownian motion with drift:
    P(home | start x0) = (1 - exp(-gamma x0)) / (1 - exp(-gamma)).
"""
from dataclasses import replace

import numpy as np

from board import alley
from config import BASE
from exact import absorption, transition_matrix


def b_for_peclet(gamma, cell):
    """Memory b that gives v/D = gamma on cells of size `cell`: solves a b^2 + (2 - a/2) b - a/2 = 0, a = gamma*cell."""
    a = gamma * cell
    return (-(2 - a / 2) + np.sqrt((2 - a / 2) ** 2 + 2 * a ** 2)) / (2 * a)


def p_home_continuum(gamma, x0):
    return (1 - np.exp(-gamma * x0)) / (1 - np.exp(-gamma))


def p_home_board(gamma, x0, cells):
    """Exact P(home) on an alley of `cells` squares, with b chosen so the walk has the same v/D."""
    board = alley(cells, start=int(round(x0 * (cells - 1))))
    p = replace(BASE, b=b_for_peclet(gamma, 1 / (cells - 1)), tau=0.0, loop=False, p_edge=0.0)
    P, ch = transition_matrix(board, p)
    return absorption(P)[0][ch["start"]]


def p_home_em(gamma, x0, dt, n_paths, rng):
    """Euler–Maruyama for dX = gamma dt + sqrt(2) dW (D = 1, v = gamma) on [0, 1]; absorbed at 0 and 1."""
    x = np.full(n_paths, float(x0))
    alive = np.ones(n_paths, dtype=bool)
    home = np.zeros(n_paths, dtype=bool)
    while alive.any():
        x[alive] += gamma * dt + np.sqrt(2 * dt) * rng.standard_normal(alive.sum())
        home |= alive & (x >= 1)
        alive &= (x > 0) & (x < 1)
    return home.mean()
