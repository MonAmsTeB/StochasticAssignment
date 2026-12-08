"""Level 3: Monte Carlo of the full game with n people and real bar queues.

Order within each turn:
  1. bartenders finish serving (probability mu each); those people stand on the bar square and move next turn
  2. everyone else who is walking moves (taxi with probability tau, otherwise one step)
  3. people who land on a bar join its queue (first come, first served; same-turn ties in random order)
  4. free bartenders take the next people in line
"""
import numpy as np

from board import BAR, CANAL, DIRS, destination
from sampling import taxi_lengths

WALK, QUEUE, SERVE, HOME, OUT = range(5)
DX = np.array([d[0] for d in DIRS])
DY = np.array([d[1] for d in DIRS])


def play(board, p, rng, track=False):
    """Play one night. Returns per-person results and per-bar time series.

    With track=True it also returns path[t, person] = (x, y) after turn t and taxi[t, person] = took a taxi in turn t
    (used to draw example paths).
    """
    n, nb = p.n, len(board.bars)
    W, H = board.size
    lmax = max(W, H) - 1
    hx, hy = board.home
    bar_id = np.full((H, W), -1)
    for k, (bx, by) in enumerate(board.bars):
        bar_id[by, bx] = k

    x = np.full(n, board.start[0])
    y = np.full(n, board.start[1])
    status = np.full(n, WALK)
    bar = np.full(n, -1)
    t_join = np.zeros(n, dtype=int)
    order = np.zeros(n)
    t_end = np.full(n, p.t_max)
    arrivals = np.zeros((nb, p.t_max + 1), dtype=int)
    in_bar = np.zeros((nb, p.t_max + 1), dtype=int)   # people in the bar (in line + being served)
    in_line = np.zeros((nb, p.t_max + 1), dtype=int)  # people waiting in line
    waits, stays = [], []                             # per bar visit: (bar, turns in line), (bar, turns in bar)
    path, rides = [np.c_[x, y]], [np.zeros(n, dtype=bool)]

    for t in range(1, p.t_max + 1):
        # 1. service completions
        done = (status == SERVE) & (rng.random(n) < p.mu)
        stays += list(zip(bar[done], t - t_join[done]))
        status[done] = WALK
        bar[done] = -1

        # 2. movement
        m = np.flatnonzero((status == WALK) & ~done)
        k = len(m)
        taxi = rng.random(k) < p.tau
        d = rng.integers(0, 4, k)
        dx, dy = DX[d], DY[d]
        length = np.ones(k, dtype=int)
        length[taxi] = taxi_lengths(p.alpha, lmax, int(taxi.sum()), rng)[0]
        towards = ~taxi & (rng.random(k) < p.b)
        sx, sy = np.sign(hx - x[m]), np.sign(hy - y[m])
        use_x = (sx != 0) & ((sy == 0) | (rng.random(k) < 0.5))
        dx = np.where(towards, np.where(use_x, sx, 0), dx)
        dy = np.where(towards, np.where(use_x, 0, sy), dy)

        x2, y2, off = destination(board, p.loop, x[m], y[m], dx, dy, length)
        kind = board.grid[np.clip(y2, 0, H - 1), np.clip(x2, 0, W - 1)]
        fall = off & (rng.random(k) < p.p_edge)       # over the edge: fall off, otherwise stay put (mirror)
        land = ~off
        out = fall | (land & (kind == CANAL))
        reach_home = land & (x2 == hx) & (y2 == hy)
        enter = land & (kind == BAR) & ((x2 != x[m]) | (y2 != y[m]))
        move = land & ~out
        x[m[move]], y[m[move]] = x2[move], y2[move]
        status[m[out]], t_end[m[out]] = OUT, t
        status[m[reach_home]], t_end[m[reach_home]] = HOME, t
        if track:
            path.append(np.c_[x, y])
            rides.append(np.isin(np.arange(n), m[taxi]))

        # 3. join the queue
        e = m[enter]
        status[e] = QUEUE
        bar[e] = bar_id[y[e], x[e]]
        t_join[e] = t
        order[e] = t + rng.random(len(e))
        arrivals[:, t] = np.bincount(bar[e], minlength=nb)

        # 4. free bartenders take the next people in line
        for b in range(nb):
            free = p.c - np.count_nonzero((status == SERVE) & (bar == b))
            line = np.flatnonzero((status == QUEUE) & (bar == b))
            if free > 0 and len(line):
                nxt = line[np.argsort(order[line])[:free]]
                status[nxt] = SERVE
                waits += list(zip(bar[nxt], t - t_join[nxt]))

        inside = (status == QUEUE) | (status == SERVE)
        in_bar[:, t] = np.bincount(bar[inside], minlength=nb)
        in_line[:, t] = np.bincount(bar[status == QUEUE], minlength=nb)
        if not inside.any() and not (status == WALK).any():
            break

    return dict(status=status, t_end=t_end, turns=t, arrivals=arrivals,
                in_bar=in_bar, in_line=in_line, waits=np.array(waits).reshape(-1, 2),
                stays=np.array(stays).reshape(-1, 2),
                path=np.array(path) if track else None, taxi=np.array(rides) if track else None)


def summary(res):
    """The model outputs of one night.

    t_half is the turn by which half the people are home or out (the median of t_end). People who are still
    walking at t_max count as t_max, which does not change the median as long as at least half are done.
    (The turn at which *everyone* is done is often cut off by t_max, so it is not used as an output.)
    """
    home = res["status"] == HOME
    line = res["in_line"][:, 1:res["turns"] + 1]
    return dict(
        frac_home_100=np.mean(home & (res["t_end"] <= 100)),
        p_out=np.mean(res["status"] == OUT),
        mean_time_home=res["t_end"][home].mean() if home.any() else np.nan,
        t_half=np.median(res["t_end"]),
        mean_queue=line.mean(),
        max_queue=line.max(),
        mean_wait=res["waits"][:, 1].mean() if len(res["waits"]) else 0.0,
    )


def run(board, p, R, seed=0):
    """Play R independent nights. Returns {output: array of R values}."""
    rows = [summary(play(board, p, np.random.default_rng([seed, r]))) for r in range(R)]
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}
