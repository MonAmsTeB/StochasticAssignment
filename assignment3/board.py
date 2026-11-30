"""The board and the movement rules shared by the exact chain (exact.py) and the simulation (simulate.py).

Coordinates are (x, y) with x = column and y = row; y grows downward. The grid is indexed grid[y, x].
"""
from dataclasses import dataclass

import numpy as np

EMPTY, CANAL, BAR = 0, 1, 2
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # east, west, south, north as (dx, dy)


@dataclass
class Board:
    grid: np.ndarray  # cell type per square
    start: tuple      # the club, where everyone starts
    home: tuple       # the home everyone walks to
    bars: list        # bar squares; bar k is bars[k]

    @property
    def size(self):
        """(width, height)"""
        return self.grid.shape[1], self.grid.shape[0]


def city(N):
    """The baseline city on an N x N board. Positions are fractions of the board, so the layout scales with N.

    Club near the top-left, home near the bottom-right, a river across the middle with a passage at
    both ends, one bar near the club and one at each passage.
    """
    grid = np.zeros((N, N), dtype=int)

    def at(fx, fy):
        return int(fx * (N - 1) + 0.5), int(fy * (N - 1) + 0.5)

    def line(f0, f1):
        (x0, y0), (x1, y1) = at(*f0), at(*f1)
        grid[min(y0, y1):max(y0, y1) + 1, min(x0, x1):max(x0, x1) + 1] = CANAL

    line((0.40, 0.50), (0.65, 0.50))  # the river, passages on the left and right
    start = at(0.20, 0.20)
    home = at(0.85, 0.85)
    bars = [at(0.35, 0.30), at(0.80, 0.40), at(0.30, 0.70)]

    special = [start, home, *bars]
    assert len(set(special)) == len(special), f"special squares overlap for N={N}"
    for x, y in special:
        assert grid[y, x] == EMPTY, f"square {(x, y)} lies on a canal for N={N}"
    for x, y in bars:
        grid[y, x] = BAR
    return Board(grid, start, home, bars)


def alley(L, start):
    """A 1 x L corridor: canal at x = 0, home at x = L - 1. Used for the gambler's-ruin check and the SDE limit."""
    grid = np.zeros((1, L), dtype=int)
    grid[0, 0] = CANAL
    return Board(grid, (start, 0), (L - 1, 0), [])


def destination(board, loop, x, y, dx, dy, length):
    """Square reached by moving `length` squares in direction (dx, dy).

    Works on numbers and on numpy arrays. Returns (x2, y2, off_board).
    With loop=True the edges wrap around, so nobody is ever off the board.
    """
    W, H = board.size
    x2, y2 = x + dx * length, y + dy * length
    if loop:
        return x2 % W, y2 % H, np.zeros(np.shape(x2), dtype=bool)
    return x2, y2, (x2 < 0) | (x2 >= W) | (y2 < 0) | (y2 >= H)


def home_dirs(x, y, hx, hy):
    """Directions that bring (x, y) one square closer to home (hx, hy)."""
    dirs = []
    if hx > x:
        dirs.append((1, 0))
    if hx < x:
        dirs.append((-1, 0))
    if hy > y:
        dirs.append((0, 1))
    if hy < y:
        dirs.append((0, -1))
    return dirs
