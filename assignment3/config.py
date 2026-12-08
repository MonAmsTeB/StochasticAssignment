"""Baseline parameters of Drunkard's Way Home.

Change a value here to change the baseline everywhere, or make a variant in code with
    from dataclasses import replace
    p = replace(BASE, c=1, n=300)
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    N: int = 15          # board size: N x N squares
    n: int = 100         # people leaving the club at turn 0
    b: float = 0.2       # bias: probability that a walking step goes toward home
    tau: float = 0.1     # probability per turn that a taxi passes (Lévy jump): about 8 rides a night
    alpha: float = 1.5   # tail exponent of taxi jump lengths, P(l) ~ l^-(1+alpha)
    loop: bool = False   # True: board edges loop around (p_edge is then ignored)
    p_edge: float = 0.0  # probability of falling off when moving over an edge: 0 = mirror, 1 = sink
    c: int = 2           # bartenders per bar
    mu: float = 0.25     # probability per turn that a bartender finishes serving someone
    t_max: int = 400     # the night ends after this many turns


BASE = Params()
