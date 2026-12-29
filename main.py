"""Which data centers should get power first?

"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, PercentFormatter

# =====================================================================================================
# Parameters
# =====================================================================================================


@dataclass(frozen=True)
class Parameters:
    """The default values are the baseline. For example, Parameters(theta=0.2) changes only the deposit."""
    N: int = 20                         # number of projects
    M: int = 5                          # number of queues, each with one priority position
    theta: float = 0.5                  # deposit
    sigma: float = 0.1                  # penalty weight (MPA only)

    # Type distribution: normal distributions truncated to [0,1], or uniform on [0,1]^2
    uniform: bool = False
    viability_mean: float = 0.7
    viability_sd: float = 0.15
    value_mean: float = 0.4
    value_sd: float = 0.2
    correlation: float = 0.0


DEPOSITS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TIGHTNESS = [2, 3, 4, 5, 6]             # projects per priority position, N/M

# Numerical settings
GRID_SIZE = 200                         # grid points for viability and for value
SCORE_STEP = 0.001                      # scores take the values 0, 0.001, ..., 1
NUM_GROUPS = 200                        # groups of types that take turns in Algorithm S1 (MPA)
MAX_ROUNDS = 20                         # maximum number of rounds in Algorithm S1 (MPA)
REPLICATIONS = 50_000                   # Monte Carlo replications
BOOTSTRAP_SAMPLES = 1000                # for the 95% confidence intervals
SEED = 1

# =====================================================================================================
# Project types
# =====================================================================================================


def build_types(par):
    """Grid of project types and the probability of each type. Viability varies fastest."""
    points = np.linspace(1 / GRID_SIZE, 1, GRID_SIZE)
    v, p = (grid.ravel() for grid in np.meshgrid(points, points, indexing="ij"))
    x = v * p                                                               # merit
    score = x - par.sigma * p * (1 - p) - par.theta * (1 - p)               # true score, Eq. (5)
    score = np.round(score, 12)                                             # removes rounding errors around zero

    # Weight each type by its density. Grid points on the boundary count half (trapezoid rule).
    if par.uniform:
        density = np.ones_like(p)
    else:
        r = par.correlation
        zp = (p - par.viability_mean) / par.viability_sd
        zv = (v - par.value_mean) / par.value_sd
        density = np.exp(-(zp**2 - 2 * r * zp * zv + zv**2) / (2 * (1 - r**2)))
    cell = np.ones(GRID_SIZE)
    cell[[0, -1]] = 0.5
    weight = np.outer(cell, cell).ravel() * density
    return SimpleNamespace(p=p, v=v, x=x, score=score, weight=weight / weight.sum())


def count_wins(k, w):
    """Outcome of entering k queues when each is won independently with probability w.

    Returns the probability of at least one win, the expected number of excess wins, and the fraction of
    its wins that the project expects to keep, Eq. (S2).
    """
    k, w = np.broadcast_arrays(k, w)
    total = sum(np.where(j < k, (1 - w) ** j, 0) for j in range(int(k.max())))
    kept = np.where(k > 0, total / np.maximum(k, 1), 1)
    return k * w * kept, k * w * (1 - kept), kept


# =====================================================================================================
# Equilibrium of Administrative Priority Assignment (APA)
# =====================================================================================================


def solve_apa(types, par):
    """Algorithm S1: all types start in all M queues and respond at the same time until none of them changes."""
    k = np.full(types.p.size, par.M)
    while True:
        rho = types.weight @ k / par.M                                      # chance that a project is in a queue
        w = (1 - (1 - rho) ** par.N) / (rho * par.N) if rho > 0 else 1.0    # win probability, Eq. (1)

        # Eq. (3): one more request on top of j pays off if (x + theta*p)*(1-w)^j > theta. The tolerance
        # ensures that a project exactly indifferent to one more request does not submit it.
        gain = (types.x + par.theta * types.p)[:, None] * (1 - w) ** np.arange(par.M)
        response = np.sum(gain > par.theta + 1e-12, axis=1)
        if np.array_equal(response, k):
            break
        k = response

    # All requests have the same score, so each queue picks its winner at random
    return SimpleNamespace(k=k, w=np.full(k.size, w), score_index=np.zeros(k.size, dtype=int))


# =====================================================================================================
# Equilibrium of Merit-Based Priority Assignment (MPA)
# =====================================================================================================


def solve_mpa(types, par):
    """Algorithm S1: small groups of types take turns to best respond to the current strategies.

    A project enters if and only if its true score is positive. These types start with one truthful request.
    """
    entrants = np.flatnonzero(types.score > 0)
    k = np.zeros(types.p.size, dtype=int)                                   # number of requests
    score_index = np.zeros(types.p.size, dtype=int)                         # reported score / SCORE_STEP
    report_p = types.p.copy()                                               # reported viability
    k[entrants] = 1
    score_index[entrants] = round_down(types.score[entrants])

    rng = np.random.RandomState(SEED)
    for _ in range(MAX_ROUNDS):
        order = entrants[np.argsort(rng.random_sample(entrants.size))]
        changed = False
        for g in range(NUM_GROUPS):
            group = order[g::NUM_GROUPS]
            w, price = win_probability_and_price(types, k, score_index, par)
            new_k, new_index, new_p = best_response(types.p[group], types.score[group], w, price, par)
            changed |= np.any((new_k != k[group]) | (new_index != score_index[group]))
            k[group], score_index[group], report_p[group] = new_k, new_index, new_p
        if not changed:
            break
    w, _ = win_probability_and_price(types, k, score_index, par)

    # Reported value, from the scoring rule in Eq. (5). Projects with a single request are truthful (Theorem 2).
    report_x = score_index * SCORE_STEP + par.sigma * report_p * (1 - report_p) + par.theta * (1 - report_p)
    report_v = np.where(k > 1, report_x / report_p, types.v)
    return SimpleNamespace(k=k, w=np.where(k > 0, w[score_index], 0), score_index=score_index,
                           misreport_p=1 - report_p / types.p, misreport_v=1 - report_v / types.v)


def round_down(score):
    """Position of a score among the possible scores 0, SCORE_STEP, 2*SCORE_STEP, ..."""
    return np.floor(score / SCORE_STEP + 1e-9).astype(int)


def win_probability_and_price(types, k, score_index, par):
    """Win probability, Eq. (10), and expected rival score paid per request, Eq. (S10), at every score."""
    N = par.N
    num_scores = round(1 / SCORE_STEP) + 1
    s = np.arange(num_scores) * SCORE_STEP
    m = np.bincount(score_index, weights=types.weight * k, minlength=num_scores) / par.M        # Eq. (S6)
    lower = np.maximum(1 - np.cumsum(m[::-1])[::-1], 0)     # chance that a rival is absent or scores lower
    not_higher = lower + m                                  # ... or has the same score

    # Eq. (10) is (a^N - b^N) / (N*(a - b)) with a = not_higher and b = lower. This equals the average of
    # a^i * b^(N-1-i) over i = 0, ..., N-1, which avoids 0/0 when no rival has this score.
    total, power = np.ones(num_scores), np.ones(num_scores)
    for _ in range(N - 1):
        power = power * not_higher
        total = total * lower + power
    w = total / N

    # The winner pays the highest rival score. This is a lower score, or its own score if it wins a tie.
    all_lower = lower ** (N - 1)
    highest_is = not_higher ** (N - 1) - all_lower
    price = np.cumsum(s * highest_is) - s * highest_is + s * (w - all_lower)
    return w, price


def best_response(p, score, w, price, par):
    """Best number of requests, score, and viability report for projects with the given viability and true score.

    For any k and score, the best viability report is kept*p, Eq. (16). The payoff in Eq. (14) then becomes
        any_win*(true score) - excess*(theta + sigma*kept*p^2) - k*price,
    which is computed for every project (row), every score (column), and every k.
    """
    rows = np.arange(p.size)
    best_payoff = np.full(p.size, -np.inf)
    best_k, best_index, best_p = np.zeros(p.size, dtype=int), np.zeros(p.size, dtype=int), p.copy()

    # Several scores are equally good if no rival scores in between. The project then reports the one closest
    # to its true score: a negligible bonus selects the highest one, and a score above the true one is reset.
    bonus = 1e-12 * SCORE_STEP * np.arange(w.size)
    true_index = round_down(score)

    by_project = np.column_stack([score, p**2, np.ones(p.size)])
    for k in range(1, par.M + 1):
        any_win, excess, kept = count_wins(k, w)
        by_score = np.vstack([any_win, -par.sigma * excess * kept, -par.theta * excess - k * price + bonus])
        payoff = by_project @ by_score
        index = np.argmax(payoff, axis=1)
        value = payoff[rows, index]
        index = np.where(index > true_index + 1, true_index, index)

        better = value > best_payoff
        best_payoff[better] = value[better]
        best_k[better] = k
        best_index[better] = index[better]
        best_p[better] = (kept[index] * p)[better]
    return best_k, best_index, best_p


# =====================================================================================================
# Monte Carlo simulation
# =====================================================================================================


def simulate(types, strategy, par):
    """Simulate the finite game with N projects and M queues. Returns totals per replication.

    Arrays are indexed by [replication, project] or [queue, replication, project]. The seed is the same for
    both mechanisms, so both run on the same pools of projects.
    """
    R, N, M = REPLICATIONS, par.N, par.M
    rng = np.random.RandomState(SEED)

    # Draw the projects and look up their equilibrium strategies
    cumulative = np.cumsum(types.weight)
    t = np.searchsorted(cumulative / cumulative[-1], rng.random_sample((R, N)), side="right")
    p, x, k = types.p[t], types.x[t], strategy.k[t]

    # Each project enters k queues chosen uniformly at random
    position = np.argsort(np.argsort(rng.random_sample((M, R, N)), axis=0), axis=0)
    enters = position < k

    # Each queue awards its position to the highest score, with ties broken at random
    rank = np.where(enters, strategy.score_index[t] + rng.random_sample((M, R, N)), -np.inf)
    winner = np.argmax(rank, axis=2)
    awarded = enters.any(axis=2)

    # A project that wins in multiple queues keeps one position and withdraws from the others
    keeps = np.zeros((R, N), dtype=bool)
    for queue in range(M):
        r = np.flatnonzero(awarded[queue])
        keeps[r, winner[queue, r]] = True

    positions = np.full(R, M)
    awarded = awarded.sum(axis=0)
    kept = keeps.sum(axis=1)
    viability = (keeps * p).sum(axis=1)
    merit = (keeps * x).sum(axis=1)
    oracle = np.sort(x, axis=1)[:, -M:].sum(axis=1)                         # the M projects with the highest merit
    return {                                                                # numerator and denominator
        "withdrawal": (awarded - kept, positions),
        "viability": (viability, kept),
        "efficiency": (merit, oracle),
        "completion": (viability, positions),
        "unassigned": (positions - awarded, positions),
        "requests": (k.sum(axis=1), positions),
    }


def confidence_interval(numerator, denominator):
    """Half-width of the 95% bootstrap interval of a ratio of totals."""
    rng = np.random.RandomState(SEED)
    sample = []
    for _ in range(BOOTSTRAP_SAMPLES):
        count = np.bincount((rng.random_sample(REPLICATIONS) * REPLICATIONS).astype(int), minlength=REPLICATIONS)
        sample.append((count @ numerator) / (count @ denominator))
    low, high = np.quantile(sample, [0.025, 0.975])
    return (high - low) / 2


@lru_cache(maxsize=None)
def run_case(par):
    """Solve and simulate both mechanisms. The result is stored, so no case is solved twice."""
    changes = [f"{key} = {value}" for key, value in vars(par).items() if value != getattr(Parameters, key)]
    print("Solving", ", ".join(changes) or "baseline")
    types = build_types(par)
    case = SimpleNamespace(types=types, strategy={"APA": solve_apa(types, par), "MPA": solve_mpa(types, par)})
    case.totals = {name: simulate(types, strategy, par) for name, strategy in case.strategy.items()}
    case.outcome = {name: {key: top.sum() / bottom.sum() for key, (top, bottom) in totals.items()}
                    for name, totals in case.totals.items()}
    return case


# =====================================================================================================
# Figures and tables
# =====================================================================================================

COLORS = {"APA": "#A00000", "MPA": "#1A80BB"}
OPT_OUT = "#D9D9D9"
REDS = LinearSegmentedColormap.from_list("reds", ["#FEE5D9", "#FC9272", "#FB6A4A", "#DE2D26", "#A50F15"])


def figure_1(case, M):
    """Equilibrium entry and reporting by project type."""
    def heat_map(ax, z, title, **style):
        half = 0.5 / GRID_SIZE
        image = ax.imshow(z.reshape(GRID_SIZE, GRID_SIZE), origin="lower", interpolation="nearest",
                          extent=(half, 1 + half, half, 1 + half), **style)
        ax.set(title=title, xlabel="Viability", ylabel="Value", xlim=(0, 1), ylim=(0, 1))
        return image

    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4), layout="constrained")
    entry_colors = ListedColormap([OPT_OUT] + [REDS(k / max(M - 1, 1)) for k in range(M)])
    norm = BoundaryNorm(np.arange(-0.5, M + 1), M + 1)
    heat_map(axes[0, 0], case.strategy["APA"].k, "Requests under APA", cmap=entry_colors, norm=norm)
    image = heat_map(axes[0, 1], case.strategy["MPA"].k, "Requests under MPA", cmap=entry_colors, norm=norm)
    fig.colorbar(image, ax=axes[0], location="bottom", shrink=0.5, ticks=range(M + 1),
                 label="Number of requests per project")

    mpa = case.strategy["MPA"]
    for ax, z, title in [(axes[1, 0], mpa.misreport_p, "Viability misreport under MPA"),
                         (axes[1, 1], mpa.misreport_v, "Value misreport under MPA")]:
        image = heat_map(ax, np.where(mpa.k > 0, z, np.nan), title, cmap=REDS.with_extremes(bad=OPT_OUT),
                         vmin=0, vmax=0.25)
    fig.colorbar(image, ax=axes[1], location="bottom", shrink=0.5, format=PercentFormatter(1, decimals=0),
                 label="Relative percentage misreport")
    axes[1, 0].legend(handles=[Patch(facecolor=OPT_OUT, edgecolor="black", label="Opt-out")], loc="lower left")
    return fig


def figure_2(case):
    """Queue-level performance under APA and MPA, with 95% confidence intervals."""
    fig, axes = plt.subplots(2, 2, figsize=(6, 6.4), layout="constrained")
    panels = [("withdrawal", "Withdrawal rate", 0.2, 0.05), ("viability", "Winner viability", 1, 0.25),
              ("efficiency", "Efficiency", 1, 0.25), ("requests", "Requests per queue", 15, 5)]
    for ax, (key, title, top, step) in zip(axes.flat, panels):
        height = [case.outcome[name][key] for name in COLORS]
        error = [confidence_interval(*case.totals[name][key]) for name in COLORS]
        bars = ax.bar(list(COLORS), height, yerr=error, color=list(COLORS.values()), edgecolor="black", capsize=8)
        ax.bar_label(bars, [f"{h:.1f}" if key == "requests" else f"{h:.1%}" for h in height], padding=2)
        change = height[1] / height[0] - 1
        ax.text(0.03, 0.92, f"{'↑' if change > 0 else '↓'} {abs(change):.1%}", transform=ax.transAxes, fontsize=12)
        ax.set(title=title, xlim=(-1, 2), ylim=(0, max(top, 1.2 * height[0])))
        ax.yaxis.set_major_locator(MultipleLocator(step))
        if key != "requests":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def figure_3(by_deposit, by_tightness):
    """Sensitivity of efficiency and request volume to the deposit and market tightness."""
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    rows = [(by_deposit, "Deposit", "upper right"), (by_tightness, "Projects per priority position", "upper left")]
    for row, (cases, x_label, legend) in zip(axes, rows):
        for ax, key, y_label in [(row[0], "efficiency", "Efficiency"), (row[1], "requests", "Requests per queue")]:
            for name, color in COLORS.items():
                ax.plot(list(cases), [case.outcome[name][key] for case in cases.values()], color=color, label=name)
            ax.set(xlabel=x_label, ylabel=y_label, xlim=(min(cases), max(cases)))
            ax.legend(loc=legend)
        row[0].set_ylim(0.57, 1)
        row[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        row[1].set_ylim(0, 20.2)
    return fig


def outcome_table(cases, columns):
    """One row per case. All outcomes are in percent, except requests per queue."""
    rows = {label: {f"{name} {key}": case.outcome[name][key] * (1 if key == "requests" else 100)
                    for name in COLORS for key in columns} for label, case in cases.items()}
    return pd.DataFrame.from_dict(rows, orient="index").round(1).rename_axis("case")


def behavior_table(case):
    """Entry and misreporting in equilibrium, as quoted in the text of the paper."""
    weight = case.types.weight
    order = np.argsort(-case.types.x, kind="stable")
    top = np.zeros_like(weight)                                             # top 10% of projects by merit
    top[order] = np.clip(0.1 - (np.cumsum(weight[order]) - weight[order]), 0, weight[order])

    table = {}
    for name, strategy in case.strategy.items():
        k, w = strategy.k, strategy.w
        any_win, _, _ = count_wins(k, w)
        several_wins = any_win - k * w * (1 - w) ** np.maximum(k - 1, 0)
        enters, multi = weight * (k > 0), weight * (k > 1)
        table[name] = {
            "Projects that opt out (%)": 100 * (1 - enters.sum()),
            "Projects that enter multiple queues (%)": 100 * multi.sum(),
            "Entrants that submit one request (%)": 100 * (1 - multi.sum() / enters.sum()),
            "Requests per entrant": enters @ k / enters.sum(),
            "Chance that a request wins (%)": 100 * (weight * k) @ w / (weight @ k),
            "Top 10% by merit: requests": top @ k / top.sum(),
            "Top 10% by merit: chance of priority (%)": 100 * top @ any_win / top.sum(),
        }
        if name == "MPA":
            table[name].update({
                "Multi-queue projects: chance that a request wins (%)": 100 * (multi * k) @ w / (multi @ k),
                "Multi-queue projects: chance of several wins (%)": 100 * multi @ several_wins / multi.sum(),
                "Multi-queue projects: share of all wins (%)": 100 * multi @ (k * w) / (weight @ (k * w)),
                "Misreport of viability: average (%)": 100 * multi @ strategy.misreport_p / multi.sum(),
                "Misreport of viability: largest (%)": 100 * strategy.misreport_p.max(),
                "Misreport of value: average (%)": 100 * multi @ strategy.misreport_v / multi.sum(),
                "Misreport of value: largest (%)": 100 * strategy.misreport_v.max(),
            })
    return pd.DataFrame(table).round(1)


# =====================================================================================================
# Run everything
# =====================================================================================================


def main():
    # Solve and simulate all cases
    baseline = Parameters()
    base_case = run_case(baseline)
    by_deposit = {theta: run_case(Parameters(theta=theta)) for theta in DEPOSITS}
    by_tightness = {ratio: run_case(Parameters(N=ratio * baseline.M)) for ratio in TIGHTNESS}
    by_model = {
        "Baseline": base_case,
        "sigma = 0.05": run_case(Parameters(sigma=0.05)),
        "sigma = 0.2": run_case(Parameters(sigma=0.2)),
        "Correlation 0.5": run_case(Parameters(correlation=0.5)),
        "Correlation -0.5": run_case(Parameters(correlation=-0.5)),
        "Uniform": run_case(Parameters(uniform=True)),
        "Lower viability": run_case(Parameters(viability_mean=0.5)),
    }

    # Figures 1-3
    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    figure_1(base_case, baseline.M).savefig(results / "fig1_behavior.pdf")
    figure_2(base_case).savefig(results / "fig2_performance.pdf")
    figure_3(by_deposit, by_tightness).savefig(results / "fig3_sensitivity.pdf")

    # Tables S1 and S2
    cases = {f"theta = {theta}": case for theta, case in by_deposit.items()}
    cases.update({f"N/M = {ratio}": case for ratio, case in by_tightness.items()})
    table_s1 = outcome_table(cases, ["withdrawal", "viability", "completion", "unassigned"])
    table_s2 = outcome_table(by_model, ["efficiency", "withdrawal", "viability", "completion", "unassigned",
                                        "requests"])
    table_s1.to_csv(results / "table_S1.csv")
    table_s2.to_csv(results / "table_S2.csv")

    # Numbers quoted in the text
    print("\nBehavior in the baseline")
    print(behavior_table(base_case).to_string(na_rep=""))
    print(f"\nDone. The figures and tables are in {results}")


if __name__ == "__main__":
    main()
