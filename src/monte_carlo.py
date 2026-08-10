"""Averaging over repeated runs, so cascade sizes mean something.

IC, LT and Hybrid are all stochastic: every call flips different coins, so a
single run is one sample from a distribution, not a measurement. Two seeding
strategies can swap places purely by luck, which makes a one-shot comparison
unsafe to draw conclusions from.

Everything here runs a model many times and reports the mean with a standard
deviation and a 95% confidence interval, so a difference between two strategies
can be judged against the noise it has to beat.
"""

from __future__ import annotations

import random
import statistics
from typing import Callable, Sequence

from .hybrid_model import hybrid_model
from .ic_model import independent_cascade
from .lt_model import linear_threshold

MODELS: dict[str, Callable] = {
    "IC": independent_cascade,
    "LT": linear_threshold,
    "Hybrid": hybrid_model,
}


def run_trials(
    G,
    seeds: Sequence,
    model: str = "IC",
    trials: int = 100,
    random_seed: int | None = 42,
    **model_kwargs,
) -> dict:
    """Run one diffusion model `trials` times and summarise the spread.

    `random_seed` fixes the RNG so a run is reproducible; pass None for a fresh
    draw each time. Extra keyword arguments go straight to the model, so
    `run_trials(G, seeds, "Hybrid", p=0.1, q=0.02)` works as expected.

    Returns mean, standard deviation, min, max and a 95% confidence interval on
    the mean, all in absolute node counts plus the mean as a share of the graph.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose from {sorted(MODELS)}")
    if trials < 1:
        raise ValueError("trials must be at least 1")

    if random_seed is not None:
        random.seed(random_seed)

    fn = MODELS[model]
    sizes = [len(fn(G, seeds, **model_kwargs)) for _ in range(trials)]

    mean = statistics.fmean(sizes)
    stdev = statistics.stdev(sizes) if len(sizes) > 1 else 0.0
    # 1.96 standard errors — normal approximation, fine at these trial counts.
    half_width = 1.96 * stdev / (len(sizes) ** 0.5) if len(sizes) > 1 else 0.0

    return {
        "model": model,
        "trials": trials,
        "mean": round(mean, 2),
        "stdev": round(stdev, 2),
        "min": min(sizes),
        "max": max(sizes),
        "ci95_low": round(mean - half_width, 2),
        "ci95_high": round(mean + half_width, 2),
        "mean_pct_of_graph": round(100 * mean / G.number_of_nodes(), 2),
    }


def compare_models(G, seeds: Sequence, trials: int = 100, random_seed: int | None = 42,
                   p: float = 0.1, q: float = 0.02, steps: int = 10) -> list[dict]:
    """Average all three models over the same seed set."""
    return [
        run_trials(G, seeds, "IC", trials, random_seed, p=p, steps=steps),
        run_trials(G, seeds, "LT", trials, random_seed, steps=steps),
        run_trials(G, seeds, "Hybrid", trials, random_seed, p=p, q=q, steps=steps),
    ]


def compare_strategies(
    G,
    strategies: dict[str, Sequence],
    model: str = "IC",
    trials: int = 100,
    random_seed: int | None = 42,
    **model_kwargs,
) -> list[dict]:
    """Average one model across several seeding strategies.

    `strategies` maps a name to its seed list, e.g.
    `{"Degree": [...], "Cluster": [...], "CELF": [...]}`. The results carry
    confidence intervals, so overlapping intervals are the signal that two
    strategies are not actually distinguishable at this trial count.
    """
    rows = []
    for name, seeds in strategies.items():
        row = run_trials(G, seeds, model, trials, random_seed, **model_kwargs)
        row["strategy"] = name
        rows.append(row)
    rows.sort(key=lambda r: -r["mean"])
    return rows


def format_table(rows: list[dict]) -> str:
    """Plain-text summary, so results are readable without pandas."""
    if not rows:
        return "(no results)"
    key = "strategy" if "strategy" in rows[0] else "model"
    width = max(len(str(r[key])) for r in rows)
    header = f"{key:<{width}}  {'mean':>8}  {'stdev':>7}  {'95% CI':>18}  {'range':>12}"
    lines = [header, "-" * len(header)]
    for r in rows:
        ci = f"[{r['ci95_low']}, {r['ci95_high']}]"
        rng = f"{r['min']}-{r['max']}"
        lines.append(
            f"{str(r[key]):<{width}}  {r['mean']:>8.2f}  {r['stdev']:>7.2f}  {ci:>18}  {rng:>12}"
        )
    return "\n".join(lines)
