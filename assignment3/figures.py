"""Make figures F1–F10 and print the key numbers. Figures go to figures/, sensitivity tables to results/.

Usage:
    python figures.py            # everything, full sample sizes (about 10 minutes)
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
from matplotlib.patches import Patch, Rectangle

from board import CANAL, city
from checks import littles_law, mc_convergence, ruin_check, sampler_check
from config import BASE
from exact import bar_arrival_rate, crowd_density, fluid_queue, person_outcome, time_pmf
from hypothesis import arrival_test, busiest_bar
from sde import p_home_board, p_home_continuum, p_home_em
from sensitivity import BASELINE, INPUTS, OUTPUTS, elasticities, morris, oat, sobol
from simulate import HOME, play, run

FIG_DIR = Path(__file__).parent / "figures"
RES_DIR = Path(__file__).parent / "results"

FULL = dict(R=10, games=50, people=20_000, conv_games=20, ruin_people=2000, em_paths=20_000,
            oat_levels=5, morris_r=10, morris_R=4, sobol_N=64, sobol_R=4, test_R=400)
QUICK = dict(R=3, games=10, people=4000, conv_games=5, ruin_people=500, em_paths=4000,
             oat_levels=3, morris_r=3, morris_R=2, sobol_N=8, sobol_R=2, test_R=150)

TEST_TURN = 20  # turn at which the bar arrivals are tested (test A)
HEADLINE = ["frac_home_100", "game_length", "mean_wait"]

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
INPUT_LABEL = {"b": "memory b", "tau": "taxi rate τ", "alpha": "taxi exponent α", "p_edge": "edge: P(fall off)",
               "N": "board size N", "n": "people n", "c": "bartenders c", "dummy": "dummy (noise floor)"}
OUTPUT_LABEL = {"frac_home_100": "fraction home by turn 100", "p_out": "fraction ending out",
                "mean_time_home": "mean turns to get home", "game_length": "turns until everyone is home or out",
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
    else:  # only the canals (hatched), drawn over a heatmap
        for y, x in zip(*np.nonzero(board.grid == CANAL)):
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor="white", edgecolor=TXT2, hatch="////",
                                   lw=0))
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
        ax.text(x, y, str(k), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.annotate("home", board.home, xytext=(0, -14), textcoords="offset points", ha="center",
                fontsize=9, color=C_HOME, fontweight="bold")
    ax.annotate("club (start)", board.start, xytext=(0, 12), textcoords="offset points", ha="center",
                fontsize=9, color=C_CLUB, fontweight="bold")
    handles = [Patch(color=C_EMPTY, label="street"), Patch(color=C_CANAL, label="canal (sink)"),
               Patch(color=C_BAR, label="bar (queue), numbered")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=9)
    ax.set_title(f"The city: {BASE.N} x {BASE.N} board, {BASE.n} people leave the club at turn 0")
    save(fig, "F1_board")


# ---- F2: crowd density, exact master equation --------------------------------------------------
def fig2(cfg):
    board = city(BASE.N)
    rules = [("Loop around", replace(BASE, loop=True)), ("Mirror", replace(BASE, p_edge=0.0)),
             ("Sink", replace(BASE, p_edge=1.0))]
    turns = [5, 20, 50]
    dens = {name: crowd_density(board, p, max(turns)) for name, p in rules}
    norm = PowerNorm(0.5, vmin=0, vmax=max(d[turns[0]].max() for d in dens.values()))
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 10), constrained_layout=True)
    for i, (name, _) in enumerate(rules):
        for j, t in enumerate(turns):
            ax = axes[i, j]
            im = ax.imshow(dens[name][t], cmap=SEQ, norm=norm)
            draw_board(ax, board, show_cells=False)
            ax.set_title(f"{name} edges, turn {t}" if j == 0 else f"turn {t}", fontsize=10)
            ax.text(0.02, 0.02, f"still wandering: {dens[name][t].sum():.0f}", transform=ax.transAxes, fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    cb = fig.colorbar(im, ax=axes, shrink=0.5)
    cb.set_label("expected number of people per square")
    cb.outline.set_visible(False)
    fig.suptitle("Where are the drunkards? Exact master equation (no waiting in line); hatched = canal",
                 fontweight="bold", x=0.02, ha="left")
    save(fig, "F2_crowd_density")


# ---- F3: validation ------------------------------------------------------------------------------
def fig3(cfg):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    r = ruin_check(L=11, b=0.2, people=cfg["ruin_people"])
    ax = axes[0]
    ax.plot(r["starts"], r["formula"], color=TXT, lw=1.5, label="gambler's-ruin formula")
    ax.plot(r["starts"], r["exact"], "o", color=SERIES[0], ms=7, label="exact chain (board code)")
    ax.errorbar(r["starts"], r["mc"], yerr=r["ci"], fmt="s", color=SERIES[1], ms=4, capsize=3,
                label=f"Monte Carlo, {cfg['ruin_people']} people, 95% CI")
    ax.set(title="1D alley: canal at 0, home at 10", xlabel="start square", ylabel="P(home before canal)")
    ax.legend(fontsize=8.5, loc="lower right")
    print(f"F3 ruin: max |formula - exact| = {np.abs(r['formula'] - r['exact']).max():.1e}")

    board = city(BASE.N)
    sizes = [30, 90, 300, 900, 3000] if cfg is FULL else [30, 90, 300, 900]
    conv = mc_convergence(board, sizes, cfg["conv_games"])
    ax = axes[1]
    ax.loglog(conv["sizes"], conv["rmse"], "o-", color=SERIES[0], lw=2, label="Monte Carlo RMSE")
    ax.loglog(conv["sizes"], conv["theory"], "--", color=TXT2, label="√(p(1−p)/n)")
    ax.set(title=f"City: error of P(out) vs exact ({conv['exact']:.3f})", xlabel="people simulated",
           ylabel="root-mean-square error")
    ax.legend(fontsize=8.5)

    s = sampler_check()
    ax = axes[2]
    ax.loglog(s["lengths"], s["pmf"], color=TXT, lw=1.5, label="target ∝ l^-(1+α)")
    ax.loglog(s["lengths"], s["freq_rejection"], "o", color=SERIES[0], ms=5, label="rejection sampling")
    ax.loglog(s["lengths"], s["freq_inverse"], "x", color=SERIES[1], ms=5, label="inverse transform")
    ax.set(title="Taxi jump lengths", xlabel="jump length l (squares)", ylabel="probability")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.text(0.97, 0.97, f"acceptance {s['acceptance']:.4f}\n1/M = {s['one_over_M']:.4f}\n"
                        f"χ² p-value {s['test']['p']:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=TXT2)
    save(fig, "F3_validation")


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
        ax.plot(sim[k], color=SERIES[k], lw=2, label=f"bar {k}, simulation")
        ax.plot(fluid[k], color=SERIES[k], lw=1.2, ls="--", label=f"bar {k}, fluid approximation")
    ax.set(title=f"People in each bar (c = {BASE.c}, mean of {cfg['games']} nights)", xlabel="turn",
           ylabel="people in the bar", ylim=(0, 1.45 * max(sim.max(), fluid.max())))
    ax.legend(fontsize=8, ncol=2, loc="upper center")
    L, lam, W = littles_law(results[0])
    print("F5 Little's law (one night), per bar: L =", np.round(L, 3), " lambda*W =", np.round(lam * W, 3))

    cs = np.arange(1, 6)
    runs = [run(board, replace(BASE, c=c), cfg["games"], seed=50) for c in cs]
    for ax, key in zip(axes[1:], ["mean_wait", "game_length"]):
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
    em = p_home_em(gamma, x0, 1e-4, cfg["em_paths"], np.random.default_rng(6))
    em_half = 1.96 * np.sqrt(em * (1 - em) / cfg["em_paths"])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axhspan(em - em_half, em + em_half, color=SERIES[1], alpha=0.2, lw=0,
               label=f"Euler–Maruyama SDE, {cfg['em_paths']} paths, 95% CI")
    ax.axhline(exact, color=TXT, lw=1.5, label="SDE exact: (1−e^{−γx₀})/(1−e^{−γ})")
    ax.plot(cells, board_values, "o-", color=SERIES[0], lw=2, label="board, exact chain")
    ax.set_xscale("log", base=2)
    ax.set_xticks(cells, [str(c) for c in cells])
    ax.set(title=f"Board → SDE: alley with drift/diffusion γ = {gamma}, start in the middle",
           xlabel="squares in the alley", ylabel="P(home before canal)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, "F6_sde_limit")


# ---- F7: one-at-a-time and elasticities -----------------------------------------------------------
def fig7(cfg):
    key = "frac_home_100"
    m = OUTPUTS.index(key)
    res = oat(cfg["oat_levels"], cfg["R"], seed=7)
    el = elasticities(cfg["R"], seed=7)
    write_csv("elasticities", ["input"] + OUTPUTS, [[name] + [el[name][o] for o in OUTPUTS] for name in INPUTS])

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharey=True, constrained_layout=True)
    for ax, name in zip(axes.flat, INPUTS):
        xs, mean, half = res[name]
        ax.fill_between(xs, mean[:, m] - half[:, m], mean[:, m] + half[:, m], color=SERIES[0], alpha=0.2, lw=0)
        ax.plot(xs, mean[:, m], "o-", color=SERIES[0], lw=2, ms=4)
        ax.axvline(BASELINE[name], color=TXT2, lw=1, ls=":")
        e = el[name][key]
        ax.set_title(f"{INPUT_LABEL[name]}   E = {e:.2f}" if np.isfinite(e) else f"{INPUT_LABEL[name]}   E = n/a",
                     fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel(OUTPUT_LABEL[key])
    fig.suptitle(f"One at a time: {OUTPUT_LABEL[key]} (95% CI, {cfg['R']} nights per point; "
                 f"dotted = baseline; E = elasticity at the baseline)", fontweight="bold", x=0.01, ha="left")
    save(fig, "F7_one_at_a_time")


# ---- F8: Morris --------------------------------------------------------------------------------------
def fig8(cfg):
    res = morris(cfg["morris_r"], cfg["morris_R"], seed=8)
    write_csv("morris", ["output", "input", "mu_star", "sigma"],
              [[o, name, res[o][0][i], res[o][1][i]] for o in OUTPUTS for i, name in enumerate(INPUTS)])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    for ax, key in zip(axes, HEADLINE):
        mu_star, sigma = res[key]
        ax.scatter(mu_star, sigma, s=40, color=SERIES[0], edgecolor="white", zorder=3)
        for i, name in enumerate(INPUTS):
            ax.annotate(INPUT_LABEL[name], (mu_star[i], sigma[i]), xytext=(4, 3 if i % 2 == 0 else -11),
                        textcoords="offset points", fontsize=8.5)
        ax.set(title=OUTPUT_LABEL[key], xlabel="μ* (mean |elementary effect|)", ylabel="σ (spread of effects)")
    fig.suptitle(f"Morris screening, {cfg['morris_r']} trajectories", fontweight="bold", x=0.01, ha="left")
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
    axes[0].set_yticks(y, [INPUT_LABEL[n] for n in names])
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=9, loc="lower right")
    fig.suptitle(f"Sobol indices, N = {cfg['sobol_N']} ({cfg['sobol_N'] * (len(names) + 2)} model runs of "
                 f"{cfg['sobol_R']} nights)", fontweight="bold", x=0.01, ha="left")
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
        print(f"F10 {name}: lambda = {r['lam']:.3f}, mean = {r['counts'].mean():.3f}, chi2 = {r['stat']:.2f}, "
              f"df = {r['df']}, p = {r['p']:.4g}")
    axes[0].set_ylabel(f"number of nights (of {cfg['test_R']})")
    axes[0].legend(fontsize=9)
    save(fig, "F10_hypothesis_test")


FIGURES = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]

if __name__ == "__main__":
    cfg = QUICK if "--quick" in sys.argv else FULL
    chosen = [int(a) for a in sys.argv[1:] if a.isdigit()] or range(1, len(FIGURES) + 1)
    for i in chosen:
        FIGURES[i - 1](cfg)
