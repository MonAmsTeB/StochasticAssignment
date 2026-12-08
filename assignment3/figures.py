"""Make figures F1–F10 and print the key numbers. Figures go to figures/, sensitivity tables to results/.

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

from board import BAR, CANAL, city
from checks import littles_law, mc_convergence, ruin_check, sampler_check
from config import BASE
from exact import bar_arrival_rate, crowd_density, fluid_queue, person_outcome, time_pmf
from hypothesis import arrival_test, busiest_bar
from sde import p_home_board, p_home_continuum, p_home_em
from sensitivity import BASELINE, INPUTS, OUTPUTS, elasticities, morris, oat, sobol
from simulate import HOME, OUT, play, run

FIG_DIR = Path(__file__).parent / "figures"
RES_DIR = Path(__file__).parent / "results"

FULL = dict(R=10, el_R=40, games=50, people=20_000, conv_games=50, ruin_people=2000, em_paths=20_000,
            oat_levels=5, morris_r=10, morris_R=4, sobol_N=256, sobol_R=4, test_R=400)
QUICK = dict(R=3, el_R=10, games=10, people=4000, conv_games=10, ruin_people=500, em_paths=4000,
             oat_levels=3, morris_r=3, morris_R=2, sobol_N=8, sobol_R=2, test_R=150)

TEST_TURN = 20  # turn at which the bar arrivals are tested (test A)
HEADLINE = ["frac_home_100", "t_half", "mean_wait"]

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
INPUT_LABEL = {"b": "bias b (toward home)", "alpha": "taxi exponent α", "n": "people n", "c": "bartenders c",
               "dummy": "dummy (noise floor)"}
SHORT_LABEL = {"b": "b", "alpha": "α", "n": "n", "c": "c", "dummy": "dummy"}
OUTPUT_LABEL = {"frac_home_100": "fraction home by turn 100", "p_out": "fraction ending out",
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
        ax.text(x, y, str(k), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.annotate("home", board.home, xytext=(0, -14), textcoords="offset points", ha="center",
                fontsize=9, color=C_HOME, fontweight="bold")
    ax.annotate("club (start)", board.start, xytext=(0, 12), textcoords="offset points", ha="center",
                fontsize=9, color=C_CLUB, fontweight="bold")
    handles = [Patch(color=C_EMPTY, label="street"), Patch(color=C_CANAL, label="canal (sink)"),
               Patch(color=C_BAR, label="bar (queue), numbered")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=9)
    ax.set_title("n people leave at turn 0")
    save(fig, "F1_board")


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
                 "\ncolour: expected people per square, " + r"$n\,P_t(x)$" + f", with n = {BASE.n}",
                 fontweight="bold", x=0.02, ha="left")
    handles = [Line2D([], [], marker="*", ms=13, color=C_CLUB, mec="white", ls="", label="club (start)"),
               Line2D([], [], marker="s", ms=9, color=C_HOME, mec="white", ls="", label="home"),
               Patch(fill=False, edgecolor=C_BAR, lw=2, label="bar"),
               Patch(facecolor="white", edgecolor=TXT2, hatch="////", lw=0, label="canal")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=10)
    save(fig, "F2_crowd_density")


# ---- F3: Monte Carlo -----------------------------------------------------------------------------
def fig3(cfg):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)

    r = ruin_check(L=11, b=0.2, people=cfg["ruin_people"])
    ax = axes[0]
    ax.plot(r["starts"], r["formula"], color=TXT, lw=1.5, label="gambler's-ruin formula")
    ax.plot(r["starts"], r["exact"], "o", color=SERIES[0], ms=7, label="exact chain (board code)")
    ax.errorbar(r["starts"], r["mc"], yerr=r["ci"], fmt="s", color=SERIES[1], ms=4, capsize=3,
                label=f"Monte Carlo, {cfg['ruin_people']} people, 95% CI")
    ax.set(title="Simulation = exact answer: 1D alley", xlabel="start square (canal at 0, home at 10)",
           ylabel="P(home before canal)")
    ax.legend(fontsize=8.5, loc="lower right")
    print(f"F3 ruin: max |formula - exact| = {np.abs(r['formula'] - r['exact']).max():.1e}")

    # The city with no lines at the bars (c = n): people walk independently, so every person is one
    # independent run and the exact chain gives the true P(out).
    board = city(BASE.N)
    n = cfg["people"]
    p = replace(BASE, n=n, c=n, t_max=100_000)
    exact = person_outcome(board, p)[1]
    out = play(board, p, np.random.default_rng(3))["status"] == OUT
    m = np.arange(1, n + 1)
    est = np.cumsum(out) / m
    half = 1.96 * np.sqrt(est * (1 - est) / m)
    ax = axes[1]
    ax.fill_between(m, est - half, est + half, color=SERIES[0], alpha=0.2, lw=0,
                    label="95% CI: p̂ ± 1.96·√(p̂(1−p̂)/n)")
    ax.plot(m, est, color=SERIES[0], lw=1.5, label="Monte Carlo estimate p̂")
    ax.axhline(exact, color=TXT, lw=1.2, ls="--", label=f"exact chain: {exact:.3f}")
    ax.set_xscale("log")
    ax.set(xlim=(10, n), ylim=(exact - 0.3, exact + 0.3), title="One simulation: the estimate settles down",
           xlabel="people simulated n (independent runs)", ylabel="P(end out)")
    ax.legend(fontsize=8.5, loc="upper right")

    sizes = [10, 30, 100, 300, 1000, 3000] if cfg is FULL else [10, 30, 100, 300, 1000]
    conv = mc_convergence(board, sizes, cfg["conv_games"])
    ax = axes[2]
    ax.loglog(conv["sizes"], conv["rmse"] ** 2, "o", color=SERIES[0], ms=7,
              label=f"variance over {cfg['conv_games']} repeated simulations")
    ax.loglog(conv["sizes"], conv["theory"] ** 2, "--", color=TXT, lw=1.2, label="theory p(1−p)/n: slope −1")
    ax.set(title="Variance of the estimate ∝ 1/n", xlabel="people simulated n (independent runs)",
           ylabel="variance of the estimate of P(out)")
    ax.legend(fontsize=8.5, loc="upper right")
    fig.suptitle("Monte Carlo: the simulation matches exact answers, and its variance falls as 1/n "
                 "(standard error as 1/√n)", fontweight="bold", x=0.01, ha="left")
    save(fig, "F3_monte_carlo")


# ---- F4: time to get home ------------------------------------------------------------------------
def fig4(cfg):
    board = city(BASE.N)
    n = cfg["people"]
    p = replace(BASE, n=n, c=n, t_max=100_000)
    turns = 300
    f_home, _ = time_pmf(board, p, turns)
    res = play(board, p, np.random.default_rng(4))
    home = res["status"] == HOME
    edges = np.arange(0, turns + 1, 5)
    exact_bins = np.add.reduceat(f_home[1:], edges[:-1])
    mc_bins = np.histogram(res["t_end"][home], bins=edges + 0.5)[0] / n
    exact_late = 1 - f_home[:101].sum()
    mc_late = 1 - np.mean(home & (res["t_end"] <= 100))
    p_home, p_out, _ = person_outcome(board, p)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.step(edges[:-1], exact_bins, where="post", color=SERIES[0], lw=2, label="exact chain")
    ax.plot(edges[:-1] + 2.5, mc_bins, "o", color=SERIES[1], ms=4, label=f"Monte Carlo, {n} people")
    ax.axvline(100, color=TXT2, lw=1, ls=":")
    ax.text(103, exact_bins.max() * 0.9, f"P(not home by turn 100)\nexact {exact_late:.3f}, MC {mc_late:.3f}",
            fontsize=9, color=TXT2)
    ax.set(title=f"When does a person get home? (P(home) = {p_home:.3f}, P(out) = {p_out:.3f}; no waiting in line)",
           xlabel="turn", ylabel="probability per 5 turns")
    ax.legend()
    save(fig, "F4_time_to_home")


# ---- F5: bars and queues -------------------------------------------------------------------------
def fig5(cfg):
    board = city(BASE.N)
    turns = 150
    results = [play(board, BASE, np.random.default_rng([5, g])) for g in range(cfg["games"])]
    sim = np.mean([r["in_bar"][:, :turns + 1] for r in results], axis=0)
    fluid = fluid_queue(bar_arrival_rate(board, BASE, turns), BASE.c, BASE.mu)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    ax = axes[0]
    for k in range(len(board.bars)):
        ax.plot(sim[k], color=SERIES[k], lw=2)
        ax.plot(fluid[k], color=SERIES[k], lw=1.2, ls="--")
    handles = [Line2D([], [], color=SERIES[k], lw=2, label=f"bar {k}") for k in range(len(board.bars))]
    handles += [Line2D([], [], color=TXT2, lw=2, label="simulation"),
                Line2D([], [], color=TXT2, lw=1.2, ls="--", label="fluid approximation")]
    ax.set(title=f"People in each bar (c = {BASE.c}, mean of {cfg['games']} nights)", xlabel="turn",
           ylabel="people in the bar", ylim=(0, 1.3 * max(sim.max(), fluid.max())))
    ax.legend(handles=handles, fontsize=8.5, ncol=2, loc="upper right")
    L, lam, W = littles_law(results[0])
    print("F5 Little's law (one night), per bar: L =", np.round(L, 3), " lambda*W =", np.round(lam * W, 3))

    cs = np.arange(1, 6)
    runs = [run(board, replace(BASE, c=c), cfg["games"], seed=50) for c in cs]
    for ax, key in zip(axes[1:], ["mean_wait", "t_half"]):
        mean = np.array([r[key].mean() for r in runs])
        half = np.array([1.96 * r[key].std(ddof=1) / np.sqrt(len(r[key])) for r in runs])
        ax.errorbar(cs, mean, yerr=half, fmt="o-", color=SERIES[0], lw=2, capsize=3)
        ax.set(title=OUTPUT_LABEL[key].capitalize(), xlabel="bartenders per bar c", ylabel=OUTPUT_LABEL[key])
        ax.set_xticks(cs)
    save(fig, "F5_bars")


# ---- F6: continuum limit -------------------------------------------------------------------------
def fig6(cfg):
    gamma, x0 = 3.0, 0.5
    cells = np.array([5, 9, 17, 33, 65, 129])
    board_values = np.array([p_home_board(gamma, x0, L) for L in cells])
    exact = p_home_continuum(gamma, x0)
    dt = 1e-5  # boundaries are only checked at the time steps, which biases P(home) by about sqrt(dt)
    em = p_home_em(gamma, x0, dt, cfg["em_paths"], np.random.default_rng(6))
    em_half = 1.96 * np.sqrt(em * (1 - em) / cfg["em_paths"])

    err = np.abs(board_values - exact)
    order = np.log2(err[:-1] / err[1:])  # cells double each step, so this is the order of convergence
    print(f"F6 SDE: exact {exact:.4f}, Euler-Maruyama {em:.4f} +- {em_half:.4f}, observed order", np.round(order, 2))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    ax = axes[0]
    x_sde = cells[-1] * 4  # the SDE is the limit of infinitely many squares; drawn to the right of the board
    ax.axhline(exact, color=TXT, lw=1.5, label=r"SDE exact: $(1-e^{-\gamma x_0})\,/\,(1-e^{-\gamma})$")
    ax.plot(cells, board_values, "o-", color=SERIES[0], lw=2, label="board, exact chain")
    ax.errorbar([x_sde], [em], yerr=[em_half], fmt="s", color=SERIES[1], ms=6, capsize=4,
                label=f"SDE, Euler–Maruyama (Δt = {dt:g}, {cfg['em_paths']} paths, 95% CI)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(cells) + [x_sde], [str(c) for c in cells] + ["∞\n(SDE)"])
    ax.set(title=f"Board → SDE: alley with γ = v/D = {gamma:g}, start in the middle",
           xlabel="squares in the alley", ylabel="P(home before canal)")
    ax.legend(fontsize=9, loc="lower right")

    ax = axes[1]
    ax.loglog(cells, err, "o-", color=SERIES[0], lw=2, label="|board − SDE exact|")
    ax.loglog(cells, err[0] * ((cells[0] - 1) / (cells - 1)) ** 2, "--", color=TXT2,
              label="∝ h², h = square size (second order)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(cells, [str(c) for c in cells])
    ax.set(title="Twice as many squares, a quarter of the error", xlabel="squares in the alley",
           ylabel="error in P(home)")
    ax.legend(fontsize=9, loc="lower left")
    save(fig, "F6_sde_limit")


# ---- F7: one-at-a-time and elasticities -----------------------------------------------------------
def fig7(cfg):
    key = "frac_home_100"
    m = OUTPUTS.index(key)
    res = oat(cfg["oat_levels"], cfg["R"], seed=7)
    el = elasticities(cfg["el_R"], seed=7)
    write_csv("elasticities", ["output", "input", "E", "E_half_width_95"],
              [[o, name, *el[name][o]] for o in OUTPUTS for name in INPUTS])

    fig, axes = plt.subplots(1, len(INPUTS), figsize=(15, 4), sharey=True, constrained_layout=True)
    for ax, name in zip(axes, INPUTS):
        xs, mean, half = res[name]
        ax.fill_between(xs, mean[:, m] - half[:, m], mean[:, m] + half[:, m], color=SERIES[0], alpha=0.2, lw=0)
        ax.plot(xs, mean[:, m], "o-", color=SERIES[0], lw=2, ms=4)
        ax.axvline(BASELINE[name], color=TXT2, lw=1, ls=":")
        e, h = el[name][key]
        ax.set_title(f"{INPUT_LABEL[name]}\nE = {e:+.2f} ± {h:.2f}" if np.isfinite(e)
                     else f"{INPUT_LABEL[name]}\nE = n/a (baseline 0)", fontsize=10)
    axes[0].set_ylabel(OUTPUT_LABEL[key])
    fig.suptitle(f"One at a time: {OUTPUT_LABEL[key]} (band: 95% CI, {cfg['R']} nights per point; dotted = baseline)\n"
                 f"E = elasticity (∂Y/∂X)·(X/Y) at the baseline, ± 95% CI from {cfg['el_R']} paired nights",
                 fontweight="bold", x=0.01, ha="left")
    save(fig, "F7_one_at_a_time")


# ---- F8: Morris --------------------------------------------------------------------------------------
def fig8(cfg):
    res = morris(cfg["morris_r"], cfg["morris_R"], seed=8)
    write_csv("morris", ["output", "input", "mu_star", "sigma"],
              [[o, name, res[o][0][i], res[o][1][i]] for o in OUTPUTS for i, name in enumerate(INPUTS)])
    names = list(INPUTS)
    dummy = names.index("dummy")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    for ax, key in zip(axes, HEADLINE):
        mu_star, sigma = res[key]
        colors = [TXT2 if name == "dummy" else SERIES[0] for name in names]
        ax.scatter(mu_star, sigma, s=40, color=colors, edgecolor="white", zorder=3)
        ax.axvline(mu_star[dummy], color=TXT2, lw=1, ls=":")
        ax.text(mu_star[dummy], 1.0, " noise level (dummy):\n negligible to the left", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color=TXT2)
        ax.set(title=OUTPUT_LABEL[key], xlabel="μ* (mean |elementary effect|, per full input range)",
               ylabel="σ (spread of the effects)")
    fig.suptitle(f"Morris screening, {cfg['morris_r']} trajectories (large σ: the effect depends on the other "
                 f"inputs or is curved)", fontweight="bold", x=0.01, ha="left")
    fig.draw_without_rendering()  # fix the layout first, so the labels can be placed without overlap
    for ax, key in zip(axes, HEADLINE):
        label_points(ax, *res[key], [SHORT_LABEL[name] for name in names],
                     [TXT2 if name == "dummy" else SERIES[0] for name in names])
    save(fig, "F8_morris")


# ---- F9: Sobol -------------------------------------------------------------------------------------
def fig9(cfg):
    S1, ST, S1_band, ST_band = sobol(cfg["sobol_N"], cfg["sobol_R"], seed=9)
    write_csv("sobol", ["output", "input", "S1", "S1_low", "S1_high", "ST", "ST_low", "ST_high"],
              [[o, name, S1[i, m], S1_band[0, i, m], S1_band[1, i, m], ST[i, m], ST_band[0, i, m], ST_band[1, i, m]]
               for m, o in enumerate(OUTPUTS) for i, name in enumerate(INPUTS)])
    names = list(INPUTS)
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True, constrained_layout=True)
    for ax, key in zip(axes, HEADLINE):
        m = OUTPUTS.index(key)
        for shift, S, band, color, label in [(-0.18, S1, S1_band, SERIES[0], "first order S_i"),
                                             (0.18, ST, ST_band, SERIES[1], "total S_Ti")]:
            err = np.abs(band[:, :, m] - S[:, m])
            ax.barh(y + shift, S[:, m], height=0.34, color=color, label=label)
            ax.errorbar(S[:, m], y + shift, xerr=err, fmt="none", ecolor=TXT2, capsize=2, lw=1)
        ax.axvline(0, color=TXT2, lw=0.8)
        ax.set_title(OUTPUT_LABEL[key])
        ax.set_xlabel("Sobol index (95% bootstrap band)")
        ax.text(0.98, 0.03, f"ΣS_i = {np.nansum(S1[:, m]):.2f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
    axes[0].set_yticks(y, [INPUT_LABEL[n] for n in names])
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=9, loc="center right")
    fig.suptitle(f"Sobol indices, N = {cfg['sobol_N']} ({cfg['sobol_N'] * (len(names) + 2)} model runs of "
                 f"{cfg['sobol_R']} nights)\nS_i: share of the spread from one input alone;  S_Ti: alone plus "
                 f"together with others;  1 − ΣS_i: share from interactions", fontweight="bold", x=0.01, ha="left")
    save(fig, "F9_sobol")


# ---- F10: hypothesis test A -------------------------------------------------------------------------
def fig10(cfg):
    board = city(BASE.N)
    bar = busiest_bar(board, BASE)
    scenarios = [("No waiting in line (c = n)", replace(BASE, c=BASE.n)), ("One bartender per bar (c = 1)",
                                                                           replace(BASE, c=1))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    for ax, (name, p) in zip(axes, scenarios):
        r = arrival_test(board, p, bar, TEST_TURN, cfg["test_R"], seed=10)
        x = np.arange(len(r["observed"]))
        ax.bar(x, r["observed"], color=SERIES[0], width=0.6, label="observed (simulated nights)")
        ax.plot(x, r["expected"], "o", color=SERIES[1], ms=8, label=f"expected under H0: Poisson({r['lam']:.2f})")
        ax.set_xticks(x, [str(i) for i in x[:-1]] + [f"{x[-1]}+"])
        verdict = "reject H0" if r["reject"] else "do not reject H0"
        ax.set(title=f"{name}\nχ² = {r['stat']:.1f}, df = {r['df']}, p = {r['p']:.3g} → {verdict}",
               xlabel=f"arrivals at bar {bar} in turn {TEST_TURN} (merged categories)")
        mean, var = r["counts"].mean(), r["counts"].var(ddof=1)
        ax.text(0.97, 0.62, f"sample mean {mean:.2f}  (H0: λ = {r['lam']:.2f})\n"
                            f"variance / mean {var / mean:.2f}  (Poisson: 1)", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, bbox=dict(fc="white", ec="none", alpha=0.9, pad=2))
        print(f"F10 {name}: lambda = {r['lam']:.3f}, mean = {r['counts'].mean():.3f}, chi2 = {r['stat']:.2f}, "
              f"df = {r['df']}, p = {r['p']:.4g}")
    axes[0].set_ylabel(f"number of nights (of {cfg['test_R']})")
    axes[0].legend(fontsize=9)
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
    ax.set_title(f"One person's night ({end} after {res['t_end'][0]} turns, τ = {BASE.tau})")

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

    def home(p):  # P(home by turn 100), P(home eventually)
        return time_pmf(board, p, 100)[0].sum(), person_outcome(board, p)[0]

    curves = np.array([home(replace(BASE, alpha=a, c=BASE.n)) for a in alphas])
    no_taxi = home(replace(BASE, tau=0.0, c=BASE.n))
    for k, label, color in [(1, "home eventually", SERIES[0]), (0, "home by turn 100", SERIES[1])]:
        ax.plot(alphas, curves[:, k], color=color, lw=2, label=f"{label}, taxis τ = {BASE.tau}")
        ax.axhline(no_taxi[k], color=color, lw=1.2, ls="--", label=f"{label}, no taxis")
    ax.axvline(BASE.alpha, color=TXT2, ls=":", lw=1.2)
    ax.text(BASE.alpha, 0.02, " baseline", transform=ax.get_xaxis_transform(), fontsize=8.5, color=TXT2)
    ax.set(ylim=(0, 0.5), title="Short rides (large α) slow you down", xlabel="taxi exponent α (range of the "
           "sensitivity analysis)", ylabel="P(get home), exact chain")
    ax.legend(fontsize=8.5, loc="center right")
    fig.suptitle(r"Taxis are Lévy flights: a rare jump of $l$ squares in a random direction, "
                 r"$P(l) \propto l^{-(1+\alpha)}$", fontweight="bold", x=0.01, ha="left")
    save(fig, "F11_taxi")


FIGURES = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11]

if __name__ == "__main__":
    cfg = QUICK if "--quick" in sys.argv else FULL
    chosen = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(1, len(FIGURES) + 1)
    for i in chosen:
        FIGURES[i - 1](cfg)
