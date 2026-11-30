"""Level 1: the exact one-person Markov chain (master equation).
Level 2: the bar-arrival prediction built on it, fed into a fluid queue model.

Both assume people never wait in line (as if every bar had c >= n bartenders),
so one person's chain is exact and people are independent.
"""
import numpy as np

from board import BAR, CANAL, DIRS, destination, home_dirs
from sampling import taxi_pmf


def transition_matrix(board, p):
    """Transition matrix of one person.

    States: every square a person can stand on, one 'being served' state per bar,
    then HOME and OUT (canal or fallen off the board) as the last two, absorbing states.
    """
    W, H = board.size
    hx, hy = board.home
    cells = [(x, y) for y in range(H) for x in range(W)
             if board.grid[y, x] != CANAL and (x, y) != board.home]
    idx = {cell: i for i, cell in enumerate(cells)}
    serve = {bar: len(cells) + k for k, bar in enumerate(board.bars)}
    HOME = len(cells) + len(board.bars)
    OUT = HOME + 1
    P = np.zeros((OUT + 1, OUT + 1))
    lengths, pmf = taxi_pmf(p.alpha, max(W, H) - 1)

    for (x, y), i in idx.items():
        moves = []  # (probability, dx, dy, length)
        if p.tau > 0:
            for dx, dy in DIRS:
                moves += [(p.tau / 4 * q, dx, dy, l) for l, q in zip(lengths, pmf)]
        towards = home_dirs(x, y, hx, hy)
        moves += [((1 - p.tau) * p.b / len(towards), dx, dy, 1) for dx, dy in towards]
        moves += [((1 - p.tau) * (1 - p.b) / 4, dx, dy, 1) for dx, dy in DIRS]

        for w, dx, dy, l in moves:
            x2, y2, off = destination(board, p.loop, x, y, dx, dy, l)
            if off:  # fall off, or stay put (mirror)
                P[i, OUT] += w * p.p_edge
                P[i, i] += w * (1 - p.p_edge)
                continue
            kind = board.grid[y2, x2]
            if kind == CANAL:
                P[i, OUT] += w
            elif (x2, y2) == board.home:
                P[i, HOME] += w
            elif kind == BAR and (x2, y2) != (x, y):
                P[i, serve[(x2, y2)]] += w
            else:
                P[i, idx[(x2, y2)]] += w

    for bar, s in serve.items():
        P[s, s] = 1 - p.mu
        P[s, idx[bar]] = p.mu
    P[HOME, HOME] = P[OUT, OUT] = 1
    return P, dict(idx=idx, serve=serve, HOME=HOME, OUT=OUT, start=idx[board.start])


def master_equation(P, start, turns):
    """p_{t+1} = p_t P, starting with certainty in `start`. Returns the distribution at turns 0..turns."""
    dist = np.zeros((turns + 1, len(P)))
    dist[0, start] = 1
    for t in range(turns):
        dist[t + 1] = dist[t] @ P
    return dist


def absorption(P):
    """From every non-absorbing state: P(end home), P(end out) and the expected number of turns.

    With Q the transient part and R the moves into HOME/OUT: B = (I - Q)^-1 R and t = (I - Q)^-1 1.
    """
    m = len(P) - 2
    Q, R = P[:m, :m], P[:m, m:]
    sol = np.linalg.solve(np.eye(m) - Q, np.column_stack([R, np.ones(m)]))
    return sol[:, 0], sol[:, 1], sol[:, 2]


def person_outcome(board, p):
    """P(home), P(out) and expected turns for one person starting at the club."""
    P, ch = transition_matrix(board, p)
    return np.array([a[ch["start"]] for a in absorption(P)])


def crowd_density(board, p, turns):
    """Expected number of people on each square at turns 0..turns, shape (turns+1, H, W)."""
    W, H = board.size
    P, ch = transition_matrix(board, p)
    dist = master_equation(P, ch["start"], turns)
    dens = np.zeros((turns + 1, H, W))
    for (x, y), i in ch["idx"].items():
        dens[:, y, x] += p.n * dist[:, i]
    for (x, y), s in ch["serve"].items():
        dens[:, y, x] += p.n * dist[:, s]
    return dens


def time_pmf(board, p, turns):
    """P(a person gets home in turn t) and P(... ends out in turn t), for t = 0..turns."""
    P, ch = transition_matrix(board, p)
    dist = master_equation(P, ch["start"], turns)
    f_home, f_out = np.zeros(turns + 1), np.zeros(turns + 1)
    f_home[1:] = np.diff(dist[:, ch["HOME"]])
    f_out[1:] = np.diff(dist[:, ch["OUT"]])
    return f_home, f_out


def bar_arrival_rate(board, p, turns):
    """Expected arrivals at each bar in each turn: lambda_b(t) = n * P(a person enters bar b in turn t).

    Shape (n_bars, turns+1). Staying in the bar is not a new arrival.
    """
    P, ch = transition_matrix(board, p)
    dist = master_equation(P, ch["start"], turns)
    lam = np.zeros((len(board.bars), turns + 1))
    for k, bar in enumerate(board.bars):
        s = ch["serve"][bar]
        inflow = P[:, s].copy()
        inflow[s] = 0
        lam[k, 1:] = p.n * (dist[:-1] @ inflow)
    return lam


def fluid_queue(lam, c, mu):
    """Fluid approximation of the number of people in each bar: L_t = L_{t-1} + lambda_t - mu * min(L_{t-1}, c)."""
    L = np.zeros_like(lam)
    for t in range(1, lam.shape[-1]):
        L[..., t] = L[..., t - 1] + lam[..., t] - mu * np.minimum(L[..., t - 1], c)
    return L
