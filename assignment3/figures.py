"""Make Table 1 (standard settings) and figures F1–F12, and print the key numbers.
Figures go to figures/, sensitivity tables to results/.

Usage:
    python figures.py            # everything, full sample sizes (about an hour, most of it for Sobol, F9)
    python figures.py --quick    # everything with small sample sizes (about 1-2 minutes), for testing
    python figures.py 3 9        # only figures 3 and 9 (combine with --quick if you like)
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from board import BAR, CANAL, alley, city
from checks import home_by, littles_law, mc_convergence, sampler_check
from config import BASE
from exact import absorption, bar_arrival_rate, crowd_density, time_pmf, transition_matrix
from hypothesis import arrival_test, busiest_bar, time_test
from sde import p_home_continuum
from sensitivity import BASELINE, INPUTS, OUTPUTS, elasticities, morris, oat, sobol
from simulate import HOME, play, run

FIG_DIR = Path(__file__).parent / "figures"
RES_DIR = Path(__file__).parent / "results"

FULL = dict(nights=50, people=20_000, conv_games=50, em_paths=20_000,
            oat_levels=21, morris_r=10, morris_R=4, sobol_N=256, sobol_R=4, test_R=400)
QUICK = dict(nights=10, people=4000, conv_games=10, em_paths=4000,
             oat_levels=5, morris_r=3, morris_R=2, sobol_N=8, sobol_R=2, test_R=150)

TEST_TURN = 20  # turn at which the bar arrivals are tested (test A)
HEADLINE = ["frac_home_100", "t_half", "mean_wait"]
P_HOME = "P(get home by turn 100)"  # the one measure of getting home, in every figure

# ---- style -----------------------------------------------------------------------------------
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
C_EMPTY, C_CANAL, C_BAR, C_HOME, C_CLUB = "#f2f2f2", "#9dc8f7", "#f47230", "#008a17", "#6a4ce2"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
    "ytick.color": TXT2, "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white",
})
INPUT_LABEL = {"b": "bias b (toward home)", "alpha": "taxi exponent α", "n": "people n"}
SHORT_LABEL = {"b": "b", "alpha": "α", "n": "n"}
SEED_NOTE = ("Random numbers: every model run uses a randomly generated seed; runs that are compared share their seed "
             "(common random numbers)")
OUTPUT_LABEL = {"frac_home_100": P_HOME, "p_out": "fraction ending out",
                "mean_time_home": "mean turns to get home", "t_half": "turn by which half are home or out",
                "mean_queue": "mean line length", "max_queue": "longest line",
                "mean_wait": "mean wait in line (turns)"}


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}.png")


def write_csv(name, header, rows):
    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"saved results/{name}.csv")


def draw_board(ax, board, show_cells=True):
    """Board squares (optional) plus club and home markers."""
    H, W = board.grid.shape
    if show_cells:
        ax.imshow(board.grid, cmap=ListedColormap([C_EMPTY, C_CANAL, C_BAR]), vmin=-0.5, vmax=2.5)
    else:  # only the canals (hatched) and the bars (outlined), drawn over a heatmap
        for y, x in zip(*np.nonzero(board.grid == CANAL)):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="white", edgecolor=TXT2, hatch="////",
                                   lw=0))
        for y, x in zip(*np.nonzero(board.grid == BAR)):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, edgecolor=C_BAR, lw=2, zorder=3))
    ax.plot(*board.start, marker="*", ms=13, color=C_CLUB, mec="white", mew=0.8, ls="")
    ax.plot(*board.home, marker="s", ms=9, color=C_HOME, mec="white", mew=0.8, ls="")
    ax.set_xticks(np.arange(-0.5, W), minor=True)
    ax.set_yticks(np.arange(-0.5, H), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)


def label_points(ax, x, y, labels, colors):
    """Label scatter points next to them. Labels that would overlap go in a column to the right of their points,
    in the same top-to-bottom order, with a thin line to each point. Call this when the layout is final."""
    to_pt = 72 / ax.figure.dpi
    pts = ax.transData.transform(np.column_stack([x, y])) * to_pt  # positions in points
    bottom = ax.transAxes.transform((0, 0))[1] * to_pt
    boxes, crowded = [], []  # boxes: (x, y, width) of the labels placed next to their point (12 points high)

    def hits(bx, by, w, i):
        on_label = any(bx < ox + ow and ox < bx + w and by < oy + 12 and oy < by + 12 for ox, oy, ow in boxes)
        on_point = any(bx < px + 4 and px - 4 < bx + w and by < py + 4 and py - 4 < by + 10
                       for k, (px, py) in enumerate(pts) if k != i)
        return on_label or on_point

    order = np.argsort(-pts[:, 1])  # top to bottom
    for i in order:
        bx, by, w = pts[i, 0] + 5, pts[i, 1] + 2, 7.5 * len(labels[i]) + 2
        if hits(bx, by, w, i):
            crowded.append(i)
        else:
            boxes.append((bx, by, w))
    if crowded:  # every point in the crowded area gets its label in the column, so the lines do not cross labels
        lo, hi = pts[crowded].min(axis=0) - 15, pts[crowded].max(axis=0) + 15
        crowded = [i for i in order if i in crowded or np.all((lo <= pts[i]) & (pts[i] <= hi))]
        boxes = [(pts[i, 0] + 5, pts[i, 1] + 2, 7.5 * len(labels[i]) + 2) for i in order if i not in crowded]
    for i in order:
        if i not in crowded:
            ax.annotate(labels[i], (x[i], y[i]), xytext=(5, 2), textcoords="offset points", fontsize=10,
                        color=colors[i])
    if crowded:
        col_top = pts[crowded, 1].mean() + 6 * (len(crowded) - 1)
        col_top = max(col_top, bottom + 8 + 12 * (len(crowded) - 1))  # keep the column above the x-axis
        col_bottom = col_top - 12 * (len(crowded) - 1)
        beside = [ox + ow for ox, oy, ow in boxes if col_bottom - 12 < oy < col_top + 6]  # labels at that height
        col_x = max([pts[crowded, 0].max() + 25] + [r + 8 for r in beside])
        for k, i in enumerate(crowded):
            ax.annotate(labels[i], (x[i], y[i]), xytext=(col_x - pts[i, 0], col_top - 12 * k - pts[i, 1]),
                        textcoords="offset points", fontsize=10, color=colors[i], va="center",
                        arrowprops=dict(arrowstyle="-", color=colors[i], lw=0.6, shrinkA=0, shrinkB=3))


# ---- F1: the board -----------------------------------------------------------------------------
def fig1(cfg):
    board = city(BASE.N)
    fig, ax = plt.subplots(figsize=(6, 6.4))
    draw_board(ax, board)
    for k, (x, y) in enumerate(board.bars):
        ax.text(x, y, str(k + 1), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.annotate("home", board.home, xytext=(0, -14), textcoords="offset points", ha="center",
                fontsize=9, color=C_HOME, fontweight="bold")
    ax.annotate("club (start)", board.start, xytext=(0, 12), textcoords="offset points", ha="center",
                fontsize=9, color=C_CLUB, fontweight="bold")
    H, W = board.grid.shape
    ax.add_patch(Rectangle((-0.5, -0.5), W, H, fill=False, edgecolor=TXT, lw=3, clip_on=False, zorder=4))
    handles = [Patch(color=C_EMPTY, label="street"), Patch(color=C_CANAL, label="canal (sink)"),
               Patch(color=C_BAR, label="bar (queue), numbered"),
               Patch(fill=False, edgecolor=TXT, lw=2, label="edge: mirror (a move over it is blocked)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9)
    ax.set_title("n people leave at turn 0")
    save(fig, "F1_board")
    table1()


# ---- Table 1: the standard settings (every figure names only what it changes) --------------------------------
def range_text(name):
    lo, hi, _ = INPUTS[name]
    return f"{lo:g} – {hi:g}"


def table1():
    rows = [
        ["Board", "", f"{BASE.N} × {BASE.N} squares: club, home, 3 bars, canal", "fixed"],
        ["Board edge", "", "mirror (a move over the edge is blocked)", "fixed"],
        ["People leaving the club at turn 0", "n", f"{BASE.n}", range_text("n")],
        ["Bias: chance that a step goes toward home", "b", f"{BASE.b:g}", range_text("b")],
        ["Taxi rate: chance per turn that a taxi comes", "τ", f"{BASE.tau:g}", "fixed"],
        [r"Taxi exponent: ride length $P(l) \propto l^{-(1+\alpha)}$", "α", f"{BASE.alpha:g}  (l = 1 … {BASE.N - 1})",
         range_text("alpha")],
        ["Bartenders per bar", "c", f"{BASE.c}", "fixed"],
        ["Service chance per bartender per turn", "μ", f"{BASE.mu:g}  (on average {1 / BASE.mu:.0f} turns)", "fixed"],
        ["Line at a bar", "", "first come, first served", "fixed"],
        ["The night ends after", "", f"{BASE.t_max} turns", "fixed"],
    ]
    header = ["Setting", "Symbol", "Standard value", "Range in F7–F9"]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.12)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=header, cellLoc="left", colLoc="left", loc="upper left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(range(len(header)))
    table.scale(1, 1.6)
    for (r, c), cell in table.get_celld().items():
        cell.visible_edges = "B"
        cell.set_edgecolor(GRID if r > 0 else TXT2)
        if r == 0:
            cell.set_text_props(fontweight="bold")
    ax.set_title("Table 1: standard settings, used in every figure unless the figure says what it changes", pad=4)
    fig.text(0.015, 0.02, f"Getting home is measured as {P_HOME}.  95% confidence intervals over nights use "
                         f"{FULL['nights']} nights.\n{SEED_NOTE}.", fontsize=9, color=TXT)
    save(fig, "T1_standard_settings")


def changed(fig, *items, **legend_kw):
    """Text under the figure: the settings that differ from Table 1, plus optional extra lines."""
    lines = [f"Changed from the standard settings (Table 1): {items[0]}", *items[1:]]
    fig.legend(handles=[Line2D([], [], ls="", label=s) for s in lines], loc="outside lower center", fontsize=9,
               handlelength=0, handletextpad=0, columnspacing=3, **legend_kw)


# ---- F2: crowd density, exact master equation --------------------------------------------------
def fig2(cfg):
    board = city(BASE.N)
    rules = [("Loop around (periodic)", replace(BASE, loop=True)), ("Mirror (reflecting)", replace(BASE, p_edge=0.0)),
             ("Sink (absorbing)", replace(BASE, p_edge=1.0))]
    turns = [20, 50, 100]
    dens = {name: crowd_density(board, p, max(turns)) for name, p in rules}
    street = board.grid != BAR  # the colour scale is set by the streets; bars (people being served) may saturate
    # one colour scale for all panels, so the same colour means the same number everywhere
    norm = PowerNorm(0.5, vmin=0, vmax=max(d[t][street].max() for d in dens.values() for t in turns))
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 10.5), constrained_layout=True)
    for j, t in enumerate(turns):
        for i, (name, _) in enumerate(rules):
            ax = axes[i, j]
            im = ax.imshow(dens[name][t], cmap=SEQ, norm=norm)
            draw_board(ax, board, show_cells=False)
            ax.set_title(f"{name}, turn {t}" if j == 0 else f"turn {t}", fontsize=10)
            ax.text(0.02, 0.02, f"still wandering: {dens[name][t].sum():.0f}", transform=ax.transAxes, fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    cb = fig.colorbar(im, ax=axes, location="bottom", shrink=0.6, aspect=40)
    cb.set_label("expected people per square (same scale in every panel)")
    cb.outline.set_visible(False)
    fig.suptitle(r"Master equation: $P_{t+1}(x) = \sum_{x'} P_t(x')\,W(x' \to x)$  (inflow from every square $x'$)"
                 "\ncolour: expected people per square, " + r"$n\,P_t(x)$" +
                 "\nChanged from the standard settings (Table 1): the board edge, one rule per row",
                 fontweight="bold", x=0.02, ha="left")
    symbols = [Line2D([], [], marker="*", ms=13, color=C_CLUB, mec="white", ls="", label="club (start)"),
               Line2D([], [], marker="s", ms=9, color=C_HOME, mec="white", ls="", label="home"),
               Patch(fill=False, edgecolor=C_BAR, lw=2, label="bar"),
               Patch(facecolor="white", edgecolor=TXT2, hatch="////", lw=0, label="canal")]
    fig.legend(handles=symbols, loc="outside lower center", ncol=4, fontsize=10)
    save(fig, "F2_crowd_density")


# ---- F3: Monte Carlo -----------------------------------------------------------------------------
def fig3(cfg):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)

    # The city with enough bartenders (c = n): nobody waits, people walk independently, so every person is one
    # independent run and the exact chain gives the true P(get home by turn 100).
    board = city(BASE.N)
    n = cfg["people"]
    p = replace(BASE, n=n, c=n)
    exact = time_pmf(board, p, 100)[0].sum()
    home = home_by(play(board, p, np.random.default_rng(3)))
    m = np.arange(1, n + 1)
    est = np.cumsum(home) / m
    half = 1.96 * np.sqrt(est * (1 - est) / m)
    ax = axes[0]
    ax.fill_between(m, est - half, est + half, color=SERIES[0], alpha=0.2, lw=0,
                    label="95% CI: p̂ ± 1.96·√(p̂(1−p̂)/n)")
    ax.plot(m, est, color=SERIES[0], lw=1.5, label="Monte Carlo estimate p̂")
    ax.axhline(exact, color=TXT, lw=1.2, ls="--", label=f"exact chain: {exact:.3f}")
    ax.set_xscale("log")
    ax.set(xlim=(10, n), ylim=(0, exact + 0.3), title="One simulation: the estimate settles down",
           xlabel="people simulated n (independent runs)", ylabel=P_HOME)
    ax.legend(fontsize=8.5, loc="upper right")

    sizes = [10, 30, 100, 300, 1000, 3000] if cfg is FULL else [10, 30, 100, 300, 1000]
    conv = mc_convergence(board, sizes, cfg["conv_games"])
    ax = axes[1]
    ax.loglog(conv["sizes"], conv["rmse"] ** 2, "o", color=SERIES[0], ms=7,
              label=f"measured over {conv['repeats'][-1]:,}–{conv['repeats'][0]:,} repeated simulations")
    ax.loglog(conv["sizes"], conv["theory"] ** 2, "--", color=TXT, lw=1.2, label="theory p(1−p)/n: slope −1")
    ax.set(title="Variance of the estimate ∝ 1/n", xlabel="people simulated n (independent runs)",
           ylabel=f"variance of the estimate of {P_HOME}")
    ax.legend(fontsize=8.5, loc="upper right")
    changed(fig, "bartenders c = n (nobody waits, so people are independent); n is on the x-axis")
    fig.suptitle("Monte Carlo: the estimate converges to the exact chain, its variance falls as 1/n "
                 "(standard error as 1/√n)", fontweight="bold", x=0.01, ha="left")
    save(fig, "F3_monte_carlo")


# ---- F4: time to get home ------------------------------------------------------------------------
def fig4(cfg):
    board = city(BASE.N)
    n = cfg["people"]
    p = replace(BASE, n=n, c=n)
    turns = 300
    f_home, _ = time_pmf(board, p, turns)
    res = play(board, p, np.random.default_rng(4))
    home = res["status"] == HOME
    edges = np.arange(0, turns + 1, 5)
    exact_bins = np.add.reduceat(f_home[1:], edges[:-1])
    mc_bins = np.histogram(res["t_end"][home], bins=edges + 0.5)[0] / n
    exact_100, mc_100 = f_home[:101].sum(), home_by(res).mean()

    fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
    ax.step(edges[:-1], exact_bins, where="post", color=SERIES[0], lw=2, label="exact chain")
    ax.plot(edges[:-1] + 2.5, mc_bins, "o", color=SERIES[1], ms=4, label=f"Monte Carlo, {n} people")
    ax.axvline(100, color=TXT2, lw=1, ls=":")
    ax.fill_between(edges[:21], exact_bins[:21], step="post", color=SERIES[0], alpha=0.15, lw=0)
    top = max(exact_bins.max(), mc_bins.max())
    ax.set_ylim(0, top * 1.3)
    ax.text(103, top * 1.27, f"← {P_HOME} = shaded area\n    exact {exact_100:.3f}, Monte Carlo {mc_100:.3f}",
            fontsize=9.5, color=TXT, ha="left", va="top")
    ax.set(title="When does a person get home?", xlabel="turn", ylabel="probability per 5 turns")
    ax.legend(loc="center right")
    changed(fig, "bartenders c = n (nobody waits)")
    save(fig, "F4_time_to_home")


# ---- F5: bars and queues -------------------------------------------------------------------------
def fig5(cfg):
    board = city(BASE.N)
    nb = len(board.bars)
    lam = bar_arrival_rate(board, BASE, BASE.t_max)  # lambda_b(t): expected arrivals per turn, from the exact chain
    L, lam_night, W = littles_law(play(board, BASE, np.random.default_rng([5, 0])))
    print("F5 Little's law (one night), per bar: L =", np.round(L, 3), " lambda*W =", np.round(lam_night * W, 3))

    # mean wait in line per bar: one mean per night (nights without visits to that bar are skipped), then the
    # mean over nights with a 95% CI
    cs = np.arange(1, 6)
    waits = np.full((len(cs), cfg["nights"], nb), np.nan)
    for i, c in enumerate(cs):
        for r in range(cfg["nights"]):
            w = play(board, replace(BASE, c=c), np.random.default_rng([50, r]))["waits"]
            for k in range(nb):
                if np.any(w[:, 0] == k):
                    waits[i, r, k] = w[w[:, 0] == k, 1].mean()
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for k in range(nb):
        x = waits[:, :, k]
        count = np.sum(np.isfinite(x), axis=1)
        mean, half = np.nanmean(x, axis=1), 1.96 * np.nanstd(x, axis=1, ddof=1) / np.sqrt(count)
        ax.errorbar(cs, mean, yerr=half, fmt="o-", color=SERIES[k], lw=2, capsize=3,
                    label=f"bar {k + 1}: λ up to {lam[k].max():.2f} per turn, {lam[k].sum():.0f} visits per night")
    ax.set(title=f"Mean wait in line per bar ({cfg['nights']} nights per point, 95% CI)",
           xlabel="bartenders per bar c", ylabel="mean wait in line (turns)")
    ax.set_xticks(cs)
    ax.legend(fontsize=9)

    changed(fig, "the bartenders per bar c (x-axis)",
            "λ = expected arrivals per turn at a bar, from the exact chain",
            f"max service per bar c·μ = {BASE.mu:g}·c people per turn;  a line builds when λ > c·μ")
    save(fig, "F5_bars")


# ---- F6: the effect of the noise term (ODE vs SDE) ------------------------------------------------
def fig6(cfg):
    """The board walk without taxis in a 1D alley of 15 squares (canal at square 0, home at square 14), as the SDE
    dX = v dt + sqrt(2D) dW in squares and turns, with the noise-free ODE dX = v dt as a dashed line.

    Per turn a step goes toward home with prob. b + (1-b)/4, away with (1-b)/4, and otherwise the person stays
    (the two sideways moves are blocked by the mirror edges). So per turn the mean step is v = b and the variance
    is (1+b)/2 - b^2 = 2D.
    """
    L, x0, b = 14, 3, BASE.b
    v, D = b, ((1 + b) / 2 - b ** 2) / 2
    dt = 0.05  # turns
    p_home = p_home_continuum(v / D * L, x0 / L)  # (1 - exp(-v x0 / D)) / (1 - exp(-v L / D))
    P, ch = transition_matrix(alley(L + 1, x0), replace(BASE, tau=0.0))
    p_board = absorption(P)[0][ch["start"]]  # the board walk itself, exact chain
    t_home = (L - x0) / v
    green, blue, grey = "#1fbf3a", "#1f7bff", "#cfcfcf"

    def em_path(rng):  # Euler-Maruyama, run until the canal (0) or home (L)
        xs, x = [x0], x0
        while 0 < x < L:
            x += v * dt + np.sqrt(2 * D * dt) * rng.standard_normal()
            xs.append(min(max(x, 0.0), L))
        return np.array(xs)

    # draw paths until there are 5 that get home (green), 5 that end in the canal (blue) and 20 more (grey)
    rng = np.random.default_rng(6)
    home, canal, other = [], [], []
    while len(home) < 5 or len(canal) < 5 or len(other) < 20:
        xs = em_path(rng)
        if xs[-1] >= L and len(home) < 5:
            home.append(xs)
        elif xs[-1] <= 0 and len(canal) < 5:
            canal.append(xs)
        elif len(other) < 20:
            other.append(xs)

    t_end = 1.1 * max(t_home, max(len(xs) * dt for xs in home + canal + other))  # end of the time axis
    fig, ax = plt.subplots(figsize=(10, 4.9), constrained_layout=True)
    ax.axhspan(-0.6, 0, color=C_CANAL, lw=0)
    ax.axhspan(L, L + 0.6, color=C_HOME, alpha=0.5, lw=0)
    ax.text(t_end * 0.99, -0.3, "canal", ha="right", va="center", fontsize=9, color=TXT)
    ax.text(t_end * 0.99, L + 0.3, "home", ha="right", va="center", fontsize=9, color=TXT)
    for xs in other:
        ax.plot(np.arange(len(xs)) * dt, xs, color=grey, lw=0.8, zorder=1)
    for paths, color in [(home, green), (canal, blue)]:
        for xs in paths:
            ax.plot(np.arange(len(xs)) * dt, xs, color=color, lw=1.3, zorder=2)
            ax.plot((len(xs) - 1) * dt, xs[-1], "o", color=color, ms=6, zorder=3)
    ax.plot([0, t_home], [x0, L], color=TXT, lw=1.8, ls="--", zorder=4)
    ax.set(xlim=(0, t_end), ylim=(-0.6, L + 0.6), xlabel="turn", yticks=range(0, L + 1, 2),
           ylabel=f"position (squares; 0 = canal, {L} = home)",
           title=r"With noise (SDE):  $dX = v\,dt + \sqrt{2D}\,dW$")

    handles = [Line2D([], [], color=green, lw=1.5, marker="o", ms=5, label="5 paths that get home"),
               Line2D([], [], color=blue, lw=1.5, marker="o", ms=5, label="5 paths that end in the canal"),
               Line2D([], [], color=grey, lw=1.5, label="20 more example paths"),
               Line2D([], [], color=TXT, lw=1.8, ls="--",
                      label=f"without noise (ODE dX = v dt):\neveryone is home at turn {t_home:.0f}")]
    ax.legend(handles=handles, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.text(1.03, 0.35, f"With noise:\n{p_home:.0%} get home,\nat different turns\n{1 - p_home:.0%} end in the canal",
            transform=ax.transAxes, ha="left", va="top", fontsize=10)

    changed(fig, f"a 1D alley of {L + 1} squares instead of the city (start at square {x0}; no taxis, no bars)",
            f"from the walk with bias b = {b:g}:  drift v = b = {v:g} squares per turn;  "
            f"noise D = ((1+b)/2 − b²)/2 = {D:g} squares² per turn",
            r"exact P(home) = $(1-e^{-v x_0/D})\,/\,(1-e^{-v L/D})$" + f" = {p_home:.2f}  (board walk, exact chain: "
            f"{p_board:.2f});  paths: Euler–Maruyama, Δt = {dt:g} turn")
    fig.suptitle("The effect of the noise: same start, same drift, but the outcome becomes random",
                 fontweight="bold", x=0.01, ha="left")
    save(fig, "F6_sde")


# ---- F7: one-at-a-time and elasticities -----------------------------------------------------------
def fig7(cfg):
    key = "frac_home_100"
    m = OUTPUTS.index(key)
    res = oat(cfg["oat_levels"], cfg["nights"], seed=7)
    el = elasticities(cfg["nights"], seed=7)
    write_csv("elasticities", ["output", "input", "E", "E_half_width_95"],
              [[o, name, *el[name][o]] for o in OUTPUTS for name in INPUTS])

    fig, axes = plt.subplots(1, len(INPUTS), figsize=(12, 4.4), sharey=True, constrained_layout=True)
    for ax, name in zip(axes, INPUTS):
        xs, mean, half = res[name]
        ax.fill_between(xs, mean[:, m] - half[:, m], mean[:, m] + half[:, m], color=SERIES[0], alpha=0.2, lw=0)
        ax.plot(xs, mean[:, m], "o-", color=SERIES[0], lw=2, ms=4)
        ax.axvline(BASELINE[name], color=TXT2, lw=1, ls=":")
        e, h = el[name][key]
        ax.set_title(f"{INPUT_LABEL[name]}\nE = {e:+.2f} ± {h:.2f}" if np.isfinite(e)
                     else f"{INPUT_LABEL[name]}\nE = n/a (baseline 0)", fontsize=10)
    axes[0].set_ylabel(OUTPUT_LABEL[key])
    fig.suptitle(f"One at a time: {OUTPUT_LABEL[key]} (band: 95% CI, {cfg['nights']} nights per point)\n"
                 f"E = elasticity (∂Y/∂X)·(X/Y) at the standard value, ± 95% CI from {cfg['nights']} paired nights",
                 fontweight="bold", x=0.01, ha="left")
    changed(fig, "each panel varies one input over its range in Table 1 (dotted line = standard value)")
    save(fig, "F7_one_at_a_time")


# ---- F8: Morris --------------------------------------------------------------------------------------
def fig8(cfg):
    res = morris(cfg["morris_r"], cfg["morris_R"], seed=8)
    write_csv("morris", ["output", "input", "mu_star", "sigma"],
              [[o, name, res[o][0][i], res[o][1][i]] for o in OUTPUTS for i, name in enumerate(INPUTS)])
    names = list(INPUTS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    for ax, key in zip(axes, HEADLINE):
        mu_star, sigma = res[key]
        ax.scatter(mu_star, sigma, s=40, color=SERIES[0], edgecolor="white", zorder=3)
        ax.set(title=OUTPUT_LABEL[key], xlabel="μ* (mean |elementary effect|, per full input range)",
               ylabel="σ (spread of the effects)", xlim=(0, 1.15 * mu_star.max()), ylim=(0, 1.15 * sigma.max()))
    fig.suptitle(f"Morris screening, {cfg['morris_r']} trajectories (large σ: the effect depends on the other "
                 f"inputs or is curved)", fontweight="bold", x=0.01, ha="left")
    changed(fig, "b, α and n varied over their ranges in Table 1")
    fig.draw_without_rendering()  # fix the layout first, so the labels can be placed without overlap
    for ax, key in zip(axes, HEADLINE):
        label_points(ax, *res[key], [SHORT_LABEL[name] for name in names],
                     [SERIES[0]] * len(names))
    save(fig, "F8_morris")


# ---- F9: Sobol -------------------------------------------------------------------------------------
def fig9(cfg):
    S1, ST, S1_band, ST_band = sobol(cfg["sobol_N"], cfg["sobol_R"], seed=9)
    write_csv("sobol", ["output", "input", "S1", "S1_low", "S1_high", "ST", "ST_low", "ST_high"],
              [[o, name, S1[i, m], S1_band[0, i, m], S1_band[1, i, m], ST[i, m], ST_band[0, i, m], ST_band[1, i, m]]
               for m, o in enumerate(OUTPUTS) for i, name in enumerate(INPUTS)])
    names = list(INPUTS)
    y = np.arange(len(names))
    panels = ["frac_home_100", "mean_wait"]
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 4.6), sharey=True, constrained_layout=True)
    for ax, key in zip(axes, panels):
        m = OUTPUTS.index(key)
        for shift, S, band, color, label in [(-0.18, S1, S1_band, SERIES[0], "first order S_i"),
                                             (0.18, ST, ST_band, SERIES[1], "total S_Ti")]:
            err = np.abs(band[:, :, m] - S[:, m])
            ax.barh(y + shift, S[:, m], height=0.34, color=color, label=label)
            ax.errorbar(S[:, m], y + shift, xerr=err, fmt="none", ecolor=TXT2, capsize=2, lw=1)
        ax.axvline(0, color=TXT2, lw=0.8)
        ax.set_title(f"{OUTPUT_LABEL[key]}   (ΣS_i = {np.nansum(S1[:, m]):.2f})")
        ax.set_xlabel("Sobol index (95% bootstrap band)")
    axes[0].set_yticks(y, [INPUT_LABEL[n] for n in names])
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=9, loc="center right")
    fig.suptitle(f"Sobol indices, N = {cfg['sobol_N']} ({cfg['sobol_N'] * (len(names) + 2)} model runs of "
                 f"{cfg['sobol_R']} nights)\nS_i: share of the spread from one input alone;  S_Ti: alone plus "
                 f"together with others\n1 − ΣS_i: share from interactions", fontweight="bold", x=0.01, ha="left")
    changed(fig, "b, α and n varied over their ranges in Table 1")
    save(fig, "F9_sobol")


# ---- F10: hypothesis test A -------------------------------------------------------------------------
def fig10(cfg):
    board = city(BASE.N)
    bar = busiest_bar(board, BASE)
    scenarios = [("Bartenders c = n (nobody waits)", replace(BASE, c=BASE.n)),
                 ("Bartenders c = 1", replace(BASE, c=1))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    for ax, (name, p) in zip(axes, scenarios):
        r = arrival_test(board, p, bar, TEST_TURN, cfg["test_R"], seed=10)
        x = np.arange(len(r["observed"]))
        ax.bar(x, r["observed"], color=SERIES[0], width=0.6, label="observed (simulated nights)")
        ax.plot(x, r["expected"], "o", color=SERIES[1], ms=8, label=f"expected under H0: Poisson({r['lam']:.2f})")
        ax.set_xticks(x, [str(i) for i in x[:-1]] + [f"{x[-1]}+"])
        verdict = "reject H0" if r["reject"] else "do not reject H0"
        ax.set(title=f"{name}\nχ² = {r['stat']:.1f}, df = {r['df']}, p = {r['p']:.3g} → {verdict}",
               xlabel=f"arrivals at bar {bar + 1} in turn {TEST_TURN} (merged categories)")
        mean, var = r["counts"].mean(), r["counts"].var(ddof=1)
        ax.text(0.97, 0.62, f"sample mean {mean:.2f}  (H0: λ = {r['lam']:.2f})\n"
                            f"variance / mean {var / mean:.2f}  (Poisson: 1)", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
        print(f"F10 {name}: lambda = {r['lam']:.3f}, mean = {r['counts'].mean():.3f}, chi2 = {r['stat']:.2f}, "
              f"df = {r['df']}, p = {r['p']:.4g}")
    axes[0].set_ylabel(f"number of nights (of {cfg['test_R']})")
    axes[0].legend(fontsize=9)
    changed(fig, "only the bartenders c, as in the panel titles")
    save(fig, "F10_hypothesis_test")


# ---- F11: taxis (Lévy flights) -------------------------------------------------------------------
def fig11(cfg):
    board = city(BASE.N)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), constrained_layout=True, width_ratios=[1, 1.1, 1.1])
    taxi_color, outline = SERIES[3], [patheffects.withStroke(linewidth=4.5, foreground=TXT)]

    # one person's night, drawn from the simulation (seed picked to show a few taxi rides)
    res = play(board, replace(BASE, n=1), np.random.default_rng([11, 195]), track=True)
    path, rides = res["path"][:, 0], res["taxi"][:, 0]
    ax = axes[0]
    draw_board(ax, board)
    for t in range(1, len(path)):
        (x0, y0), (x1, y1) = path[t - 1], path[t]
        if rides[t] and (x0, y0) != (x1, y1):
            ax.annotate("", (x1, y1), (x0, y0), zorder=5, arrowprops=dict(
                arrowstyle="-|>,head_width=0.35,head_length=0.6", color=taxi_color, lw=2.5, shrinkA=0, shrinkB=2,
                path_effects=outline))
            above = y0 == y1  # label above a horizontal ride, beside a vertical one
            ax.annotate(f"turn {t}", ((x0 + x1) / 2, (y0 + y1) / 2), xytext=(0, 7) if above else (7, 0),
                        textcoords="offset points", ha="center" if above else "left",
                        va="bottom" if above else "center", fontsize=8.5, fontweight="bold", color=TXT, zorder=6,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        elif not rides[t]:
            ax.plot([x0, x1], [y0, y1], color=TXT, lw=1.2, alpha=0.55, solid_capstyle="round", zorder=4)
    handles = [Line2D([], [], color=TXT, lw=1.2, alpha=0.55, label="walking: one square per turn"),
               Line2D([], [], color=taxi_color, lw=2.5, path_effects=outline, label="taxi ride")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8.5)
    end = "home" if res["status"][0] == HOME else "out"
    ax.set_title(f"One person's night ({end} after {res['t_end'][0]} turns)")

    # jump lengths: target power law vs the rejection sampler
    ax = axes[1]
    for a, color in zip([1.0, 1.5, 3.0], SERIES):
        s = sampler_check(alpha=a)
        ax.loglog(s["lengths"], s["pmf"], color=color, lw=1.5)
        ax.loglog(s["lengths"], s["freq_rejection"], "o", color=color, ms=5,
                  label=f"α = {a:g}: accepted {s['acceptance']:.3f}, 1/M = {s['one_over_M']:.3f}")
    handles, _ = ax.get_legend_handles_labels()
    handles = [Line2D([], [], color=TXT2, lw=1.5, label=r"line: target $P(l) \propto l^{-(1+\alpha)}$"),
               Line2D([], [], color=TXT2, marker="o", ls="", ms=5, label="dots: rejection sampled (10⁵ rides)")] + handles
    ax.legend(handles=handles, fontsize=8.5, loc="lower left")
    ax.set(title="Ride length: heavy tail, smaller α = more long rides", xlabel="ride length l (squares)",
           ylabel="probability")

    # effect of the exponent on getting home: exact chain (no lines at the bars)
    ax = axes[2]
    lo, hi, _ = INPUTS["alpha"]
    alphas = np.linspace(lo, hi, 21)

    def home(p):
        return time_pmf(board, p, 100)[0].sum()

    curve = [home(replace(BASE, alpha=a, c=BASE.n)) for a in alphas]
    ax.plot(alphas, curve, color=SERIES[0], lw=2, label="with taxis")
    ax.axhline(home(replace(BASE, tau=0.0, c=BASE.n)), color=SERIES[1], lw=1.5, ls="--", label="no taxis (τ = 0)")
    ax.axvline(BASE.alpha, color=TXT2, ls=":", lw=1.2)
    ax.text(BASE.alpha, 0.02, " standard", transform=ax.get_xaxis_transform(), fontsize=8.5, color=TXT2)
    ax.set_ylim(bottom=0)
    ax.set(title="Short rides (large α) slow you down", xlabel="taxi exponent α (range of the "
           "sensitivity analysis)", ylabel=f"{P_HOME}, exact chain")
    ax.legend(fontsize=8.5, loc="center right")
    fig.suptitle(r"Taxis are Lévy flights: a rare jump of $l$ squares in a random direction, "
                 r"$P(l) \propto l^{-(1+\alpha)}$", fontweight="bold", x=0.01, ha="left")
    changed(fig, "middle: α = 1, 1.5 and 3;  right: α over its range, nobody waits (c = n), and τ = 0 (dashed)")
    save(fig, "F11_taxi")


# ---- F12: hypothesis test B -------------------------------------------------------------------------
def fig12(cfg):
    board = city(BASE.N)
    R = cfg["test_R"]
    scenarios = [("Bartenders c = n (nobody waits)", replace(BASE, c=BASE.n)),
                 ("Bartenders c = 1", replace(BASE, c=1))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, constrained_layout=True)
    top = 0
    for ax, (name, p) in zip(axes, scenarios):
        r = time_test(board, p, R, seed=12)
        top = max(top, r["observed"].max(), r["expected"].max())
        x = np.arange(len(r["observed"]))
        ax.bar(x, r["observed"], color=SERIES[0], width=0.6, label="observed (simulated nights)")
        ax.plot(x, r["expected"], "o", color=SERIES[1], ms=8, label="expected under H0: exact chain")
        ax.set_xticks(x, [f"{a}–{b}" for a, b in zip(r["lo"], r["hi"])], rotation=45, ha="right")
        verdict = "reject H0" if r["reject"] else "do not reject H0"
        ax.set(title=f"{name}\nχ² = {r['stat']:.1f}, df = {r['df']}, p = {r['p']:.3g} → {verdict}",
               xlabel="turn in which person 1 gets home (merged categories)")
        ax.text(0.02, 0.8, f"home by turn {p.t_max}: {len(r['times'])} of {R} nights (exact: {r['p_home'] * R:.0f})\n"
                           f"mean turn home: {r['times'].mean():.0f} (exact: {r['mean_exact']:.0f})",
                transform=ax.transAxes, ha="left", va="top", fontsize=9)
        print(f"F12 {name}: home {len(r['times'])} of {R}, mean turn home {r['times'].mean():.1f} "
              f"(exact {r['mean_exact']:.1f}), chi2 = {r['stat']:.2f}, df = {r['df']}, p = {r['p']:.4g}")
    axes[0].set_ylim(0, top * 1.5)  # room for the legend and the numbers above the bars
    axes[0].set_ylabel("number of nights")
    axes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("Test B: does the time to get home follow the exact chain (master equation)?\n"
                 f"One person per night; nights in which that person is not home by turn {BASE.t_max} are left out",
                 fontweight="bold", x=0.01, ha="left")
    changed(fig, "only the bartenders c, as in the panel titles")
    save(fig, "F12_hypothesis2")


FIGURES = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12]

if __name__ == "__main__":
    cfg = QUICK if "--quick" in sys.argv else FULL
    chosen = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(1, len(FIGURES) + 1)
    for i in chosen:
        FIGURES[i - 1](cfg)
