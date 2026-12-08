"""Make Table 1 (standard settings) and figures F1–F9, and print the key numbers.
Figures go to figures/, sensitivity tables to results/.

Usage:
    python figures.py            # everything, full sample sizes (about an hour, most of it for Sobol, F8)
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
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from board import BAR, CANAL, alley, city
from checks import home_by, littles_law, mc_convergence
from config import BASE
from exact import absorption, bar_arrival_rate, crowd_density, time_pmf, transition_matrix
from hypothesis import time_test
from sde import p_home_continuum
from sensitivity import BASELINE, INPUTS, OUTPUTS, elasticities, oat, sobol
from simulate import HOME, play, run

FIG_DIR = Path(__file__).parent / "figures"
RES_DIR = Path(__file__).parent / "results"

FULL = dict(nights=50, people=20_000, conv_games=50, em_paths=20_000,
            oat_levels=21, sobol_N=256, sobol_R=4, test_R=400)
QUICK = dict(nights=10, people=4000, conv_games=10, em_paths=4000,
             oat_levels=5, sobol_N=8, sobol_R=2, test_R=150)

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
SEED_NOTE = ("Random numbers: every model run uses a randomly generated seed; runs that are compared share their seed "
             "(common random numbers)")
OUTPUT_LABEL = {"frac_home_100": P_HOME, "p_out": "fraction ending out",
                "mean_time_home": "mean turns to get home", "t_half": "turn by which half are home or out",
                "mean_queue": "mean line length", "max_queue": "longest line",
                "mean_wait": "mean wait in line (turns)"}


def save(fig, name):
    """Save as figures/<name>.png. A figure "F<k>_..." gets "Figure k: " in front of its main title: the figure
    title (suptitle) if it has one, otherwise the title of its only panel."""
    if name.startswith("F"):
        label = f"Figure {name[1:name.index('_')]}: "
        if fig._suptitle is not None:
            fig._suptitle.set_text(label + fig._suptitle.get_text())
        else:
            ax = fig.axes[0]
            ax.set_title(label + ax.get_title(loc="left"), loc="left")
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
    header = ["Setting", "Symbol", "Standard value", "Range in F7–F8"]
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
    fig.suptitle("Expected people per square, from the exact chain, for three edge rules", fontweight="bold",
                 x=0.02, ha="left")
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
    fig.suptitle("Monte Carlo simulation", fontweight="bold", x=0.01, ha="left")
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
    fig.suptitle("The effect of the noise", fontweight="bold", x=0.01, ha="left")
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
    changed(fig, "each panel varies one input over its range in Table 1 (dotted line = standard value)",
            "Variance reduction: common random numbers. In each paired night the low and the high run of the "
            "elasticity use the same seed, and all points use the same seeds")
    save(fig, "F7_one_at_a_time")


# ---- F8: Sobol -------------------------------------------------------------------------------------
def fig8(cfg):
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
    N = cfg["sobol_N"]
    fig.suptitle("Sobol indices: which share of the spread in the output comes from each input\n"
                 "S_i: from that input alone;  S_Ti: alone plus together with the other inputs;  "
                 "1 − ΣS_i: from interactions", fontweight="bold", x=0.01, ha="left")
    changed(fig, "b, α and n varied over their ranges in Table 1",
            f"{N * (len(names) + 2)} model runs of {cfg['sobol_R']} nights each: two sets A and B of {N} random "
            f"settings of (b, α, n), plus {N} runs per input with only that input taken from B")
    save(fig, "F8_sobol")


# ---- F9: hypothesis test -------------------------------------------------------------------------
def fig9(cfg):
    board = city(BASE.N)
    R = cfg["test_R"]
    scenarios = [(f"{BASE.n} bartenders per bar: nobody waits", replace(BASE, c=BASE.n)),
                 ("1 bartender per bar: people wait in line", replace(BASE, c=1))]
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
        print(f"F9 {name}: {len(r['times'])} of {R} nights used, chi2 = {r['stat']:.2f}, df = {r['df']}, "
              f"p = {r['p']:.4g}")
    axes[0].set_ylim(0, top * 1.25)  # room for the legend above the bars
    axes[0].set_ylabel("number of nights")
    axes[0].legend(fontsize=9, loc="upper left")
    fig.suptitle("Hypothesis test: does the turn in which a person gets home follow the exact chain (master equation)?",
                 fontweight="bold", x=0.01, ha="left")
    changed(fig, "only the bartenders c, as in the panel titles")
    save(fig, "F9_hypothesis2")


FIGURES = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9]

if __name__ == "__main__":
    cfg = QUICK if "--quick" in sys.argv else FULL
    chosen = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(1, len(FIGURES) + 1)
    for i in chosen:
        FIGURES[i - 1](cfg)
