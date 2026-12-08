# Drunkard's Way Home (Assignment 3)

A hypothetical board game used as a stochastic model. At closing time, **n people leave the same club**
and stagger home across a grid city. They walk randomly (with a bias toward home), sometimes
take a taxi (a heavy-tailed Lévy jump), can fall into canals or off the board, and wait in line at bars.

**Research question:** how do the settings of the game (bias toward home, taxi ride length, bar capacity, crowd size)
determine how many people get home, how long the night lasts and how long people wait at the bars,
and which setting matters most?

---

## Quick start

Requirements: Python 3 with `numpy`, `scipy` and `matplotlib` (tested with Python 3.13).

```bash
pip install numpy scipy matplotlib
cd assignment3
python figures.py --quick    # all 11 figures with small sample sizes, about 1-2 minutes (for testing)
python figures.py            # all 11 figures with full sample sizes, about an hour (most of it for Sobol, F9)
python figures.py 3 9        # only figures F3 and F9 (add --quick if you like)
```

Output:
- `figures/F1_board.png` … `figures/F11_taxi.png`
- `results/elasticities.csv`, `results/morris.csv`, `results/sobol.csv` (numbers for the tables)
- key numbers (Little's law, test statistics) are printed in the terminal

All random numbers come from fixed seeds, so every run gives the same figures.

---

## The game, as implemented

**Board** (`board.city(15)`): a 15 × 15 grid with streets, a **river** (canal squares: you are out), **3 bars**,
the **club** near the top-left and everyone's **home** near the bottom-right. The river crosses the middle with a
passage at both ends; one bar is next to the club and one is at each passage. The board size is fixed.

**One turn, for every person who is walking:**
1. With probability **τ** a taxi passes: jump *l* squares in a random direction (N/E/S/W), with
   P(l) ∝ l^-(1+α) for l = 1 … 14. Taxis drive over the river; only the destination counts.
2. Otherwise one step: with probability **b** (the bias) toward home (if both directions help, pick one at random),
   otherwise in a random direction.
3. Where the move ends:
   - off the board: **loop around** (`loop=True`), or fall off with probability **p_edge** and otherwise stay put
     (p_edge = 0 is a **mirror**, p_edge = 1 is a **sink**)
   - canal: out · home: home · bar: join the line · otherwise: move there

**Bars:** first come, first served, with **c** bartenders. Each bartender finishes with probability **μ** per turn
(a geometric service time, the turn-based version of M/M/c). After service you stand on the bar square and walk
on next turn.

**Order within a turn:** service completions → movement → join lines → free bartenders take the next in line.
The night ends when everyone is home or out, or after `t_max` turns.

**Baseline** (`config.py`): N = 15, n = 100, b = 0.2, τ = 0.1 (about 8 taxi rides a night), α = 1.5, mirror edges, c = 2, μ = 0.25, t_max = 400.

---

## How the code is built

The model is solved at three levels, from exact to fully simulated:

| Level | What | Where | Exact when |
|---|---|---|---|
| 1 | One person's Markov chain, master equation P_{t+1}(x) = Σ_{x'} P_t(x') W(x'→x) (matrix form p_{t+1} = p_t P) | `exact.py` | always, for one person who never waits in line |
| 2 | Expected bar arrivals λ_b(t) = n · P(enter bar b in turn t) from level 1, fed into a fluid queue L_t = L_{t-1} + λ_t − μ·min(L_{t-1}, c) | `exact.py` | approximation: ignores that waiting changes where people are later |
| 3 | Monte Carlo of all n people with real lines at the bars | `simulate.py` | the "truth" of the model |

Levels 1 and 3 agree when bars never have a line (c ≥ n); `checks.py` tests exactly that.

```
config.py ──► board.py ──► exact.py (levels 1-2) ──┐
                  │                                 ├──► checks.py, hypothesis.py, sde.py, sensitivity.py ──► figures.py
                  └──────► simulate.py (level 3) ───┘
sampling.py (taxi jumps) is used by exact.py and simulate.py
```

| File | What it does | Course topic |
|---|---|---|
| `config.py` | `Params` dataclass with all parameters; `BASE` is the baseline | |
| `board.py` | city layout, 1D alley, movement rule `destination()` shared by exact and simulation | random walk on a grid, boundary effects |
| `sampling.py` | taxi jump lengths: truncated power law, rejection sampling (+ inverse transform as a check) | Lévy flights, rejection sampling |
| `exact.py` | transition matrix, master equation, absorption probabilities and expected turns, crowd density, bar arrival rates, fluid queue | master equation, Markov chains, queueing |
| `simulate.py` | `play()` one night with n people and bar queues; `run()` R nights; `summary()` the outputs | Monte Carlo, M/M/c queues |
| `checks.py` | gambler's ruin formula vs chain vs Monte Carlo, Monte Carlo error vs n, sampler check, Little's law | validation |
| `sde.py` | 1D alley vs the SDE dX = v dt + √(2D) dW: exact formula and Euler–Maruyama | SDEs, continuum limit, Fokker–Planck |
| `hypothesis.py` | chi-square goodness-of-fit test; test A (are bar arrivals Poisson?) | hypothesis testing, Poisson limit |
| `sensitivity.py` | one-at-a-time, elasticities, Morris, Sobol (A/B/A_B tables), bootstrap bands | sensitivity analysis |
| `figures.py` | makes F1–F11, writes the CSV tables; sample sizes in `FULL` and `QUICK` | |

### Using the code directly

```python
from dataclasses import replace
from config import BASE
from board import city
from exact import person_outcome, crowd_density
from simulate import run

board = city(BASE.N)
no_lines = replace(BASE, c=BASE.n)              # enough bartenders: nobody waits
print(person_outcome(board, no_lines))          # exact P(home), P(out), expected turns
print(run(board, BASE, R=10))                   # outputs of 10 simulated nights
print(run(board, replace(BASE, c=1), R=10))     # the same with one bartender per bar
```

---

## Figures

| Figure | Shows | Role |
|---|---|---|
| F1 | the board | illustration |
| F2 | master equation: expected people per square n·P_t(x) (n = 100) at turns 20, 50, 100 for loop (periodic) / mirror (reflecting) / sink (absorbing) edges (level 1) | result |
| F3 | Monte Carlo: gambler's ruin (formula vs exact chain vs simulation); the running estimate of P(out) with its 95% CI as more people are simulated; the variance of the estimate falls as p(1−p)/n | validation / Monte Carlo |
| F4 | distribution of the time to get home: exact vs Monte Carlo | validation / result |
| F5 | people in each bar over time: simulation vs fluid approximation; mean wait and half-time of the night vs bartenders | queueing result |
| F6 | P(home) in the alley as the board gets finer, converging to the SDE answer; the error falls as h² | SDE limit |
| F7 | one-at-a-time curves with elasticities ± 95% CI (output: fraction home by turn 100) | sensitivity |
| F8 | Morris μ* vs σ, with the dummy's μ* as the noise level | sensitivity |
| F9 | Sobol first-order and total indices with 95% bootstrap bands, and ΣS_i | sensitivity |
| F10 | test A: arrivals vs Poisson, with and without lines at the bars (sample mean and variance/mean shown) | hypothesis test |
| F11 | taxis: one person's night with its taxi rides; ride lengths P(l) ∝ l^-(1+α) vs the rejection sampler (acceptance vs 1/M); exact P(home by turn 100) and P(home eventually) vs α, with and without taxis | Lévy flights, rejection sampling |

---

## Sensitivity analysis

- **Inputs** (`sensitivity.INPUTS`): b ∈ [0, 0.4], α ∈ [1, 3], n ∈ {10…500}, c ∈ {1…5}, and a **dummy**.
  Fixed at the baseline: board size 15 × 15, taxi rate τ = 0.1, mirror edges. τ = 0.1 is still rare (one turn in ten)
  but frequent enough that the ride length α has a visible effect.
- **Outputs** (`sensitivity.OUTPUTS`): fraction home by turn 100, fraction ending out, mean turns to get home,
  turn by which half the people are home or out (`t_half`), mean and longest line, mean wait in line.
  The turn at which *everyone* is done is not used: in about half of the input space the night is cut off at
  t_max = 400 before that happens, while `t_half` is never cut off.
- **Methods:** one-at-a-time sweeps (each input over its range, the others at the baseline), elasticities
  E = ∂Y/∂X · X/Y at the baseline with a 95% CI from paired nights,
  Morris r(k+1) runs with levels = 4 and Δ = 2/3, Sobol N(k+2) runs with
  S_i = mean(f(B)·(f(A_B^i) − f(A))) / Var(Y) and S_Ti = mean((f(A) − f(A_B^i))²) / (2·Var(Y)), with bootstrap bands.
  The outputs are centred (mean subtracted) before S_i is computed: same expected value, much less noise.
- **The dummy is the random seed.** It does not change the game, only the random numbers. So its index shows how much
  of the output variance is pure Monte Carlo noise (the noise floor), and evaluations with the same dummy share
  random numbers (common random numbers), which makes the effects of the real inputs less noisy.
- Each evaluation averages R nights (`FULL["sobol_R"]` etc. in `figures.py`).

## Hypothesis test A

- **H0:** the arrivals at the busiest bar in turn 20 follow Poisson(λ), with λ from the exact chain (level 2).
- **Data:** the arrival count in that turn, one count per independent night (counts within one night are correlated,
  so only one per night is used).
- **Test:** chi-square goodness of fit; categories merged until every expected count is ≥ 5; df = categories − 1
  (λ is not estimated from the data).
- **Two scenarios:** no lines (c = n), where arrivals are a sum of many rare independent events, and one bartender per
  bar (c = 1), where people stuck in lines change the arrivals.

---

## Design choices and simplifications (mention these in the report)

- Mirror means "blocked, stay put". Then a symmetric walk spreads evenly over the board.
- "Toward home" uses plain coordinates, also with loop-around edges (no shortcut over the edge).
- Several people may stand on the same square; the only interaction between people is the lines at the bars.
- Levels 1 and 2 assume nobody waits in line; level 3 has real lines.
- The SDE comparison uses the 1D alley (no taxis, no bars), where both the board and the SDE have exact answers.
- Sobol indices assume independent inputs; integer inputs are sampled evenly over their integers.

## Changing things

- Baseline parameters: `config.py`.
- City layout (river, bars, club, home): `board.city()`.
- Sample sizes: `FULL` and `QUICK` in `figures.py`; the tested turn: `TEST_TURN` in `figures.py`.
- Input ranges for the sensitivity analysis: `INPUTS` in `sensitivity.py`.
