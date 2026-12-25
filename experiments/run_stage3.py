"""Полная сетка N × K × sigma и проверка политик на отложенном трейсе."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from sim.calibration import CalibratedScenario
from sim.engine import MODES, make_estimates, make_refresh_errors, refresh_estimates, simulate
from sim.forecast import ResidualPredictor
from sim.metrics import compute
from sim.workload import SCENARIOS, Trajectory
from tools.calibrate import load_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage3"
SIZES = (100, 250, 500)
SLOTS = (8, 16, 32, 64, 128)
SIGMAS = (0., .25, .5, 1., 1.5)
SEEDS = range(10)
METRICS = ("makespan", "mean_completion", "p95_completion", "gpu_util", "slot_idle", "tool_hold")


def sample_episodes(pool, n, seed):
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(pool), size=n, replace=n > len(pool))
    return [Trajectory(i, pool[j].gen, pool[j].tool) for i, j in enumerate(indices)]


def run_batch(name, n, seed, trajs, model):
    rows = []
    errors = make_refresh_errors(trajs, seed)
    age = model.estimates(trajs, "age")
    regression = model.estimates(trajs, "regression")
    for sigma in SIGMAS:
        total = make_estimates(trajs, sigma, seed)
        refresh = refresh_estimates(trajs, sigma, errors) if sigma else None
        # Для FIFO, MAS и прогнозов по данным sigma не определена.
        options = [("SPT_frozen", "SPT", total, None), ("LPT_frozen", "LPT", total, None),
                   ("LPT_refresh", "LPT", total if sigma == 0 else None, refresh)]
        if sigma == 0:
            options += [("FIFO", "FIFO", None, None), ("MAS", "MAS", None, None),
                        ("LPT_age", "LPT", None, age),
                        ("LPT_regression", "LPT", None, regression),
                        ("LPT_regression_frozen", "LPT", [r[0] for r in regression], None)]
        for k, mode in itertools.product(SLOTS, MODES):
            for label, policy, est_total, est_remaining in options:
                res = simulate(trajs, k, policy, mode, est_total=est_total,
                               est_remaining=est_remaining)
                rows.append(dict(scenario=name, N=n, K=k, seed=seed, mode=mode,
                                 sigma=sigma, policy=label, **compute(res, trajs)))
    return rows


def add_relative(frame):
    keys = ["scenario", "N", "K", "seed", "mode"]
    base = frame[frame.policy == "FIFO"].set_index(keys)
    result = frame.join(base[list(METRICS[:3])].add_suffix("_fifo"), on=keys,
                        validate="many_to_one")
    for metric in METRICS[:3]:
        result[f"{metric}_ratio"] = result[metric] / result[f"{metric}_fifo"]
    return result


def aggregate(frame):
    metrics = [*METRICS, *(f"{m}_ratio" for m in METRICS[:3])]
    keys = ["scenario", "N", "K", "mode", "sigma", "policy"]
    grouped = frame.groupby(keys)[metrics]
    mean, std, count = grouped.mean(), grouped.std(), grouped.count()
    # t(9), двусторонний 95% ДИ для десяти парных повторов.
    half = 2.262 * std / np.sqrt(count)
    return mean.join(half.add_suffix("_ci95")).reset_index()


def forecast_comparison(frame):
    keys = ["scenario", "N", "K", "mode", "sigma", "seed"]
    wide = frame.pivot(index=keys, columns="policy", values="makespan_ratio")
    rows = []
    for frozen, refresh in (("LPT_frozen", "LPT_refresh"),
                            ("LPT_regression_frozen", "LPT_regression")):
        delta = (wide[frozen] - wide[refresh]).dropna()
        grouped = delta.groupby(level=keys[:-1])
        result = grouped.mean().rename("delta_ratio").to_frame()
        result["ci95"] = 2.262 * grouped.std() / np.sqrt(grouped.count())
        rows.append(result.reset_index().assign(comparison=f"{frozen} - {refresh}"))
    return pd.concat(rows, ignore_index=True)


def main():
    _, _, train, test = load_data()
    model = ResidualPredictor.fit(train)
    scenarios = {**SCENARIOS, "calibrated": CalibratedScenario.fit(train)}
    OUT.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in (*scenarios, "trace_test"):
        rows = []
        for n, seed in itertools.product(SIZES, SEEDS):
            trajs = (sample_episodes(test, n, seed) if name == "trace_test"
                     else scenarios[name].generate(n, seed))
            rows.extend(run_batch(name, n, seed, trajs, model))
        frame = add_relative(pd.DataFrame(rows))
        frames.append(frame)
        print(f"{name}: {len(frame)} runs", flush=True)
    grid = pd.concat(frames, ignore_index=True)
    grid[grid.scenario != "trace_test"].to_csv(OUT / "grid.csv", index=False)
    grid[grid.scenario == "trace_test"].to_csv(OUT / "trace_replay.csv", index=False)
    aggregate(grid).to_csv(OUT / "summary.csv", index=False)
    forecast_comparison(grid).to_csv(OUT / "forecast_comparison.csv", index=False)
    print(f"Total: {len(grid)} runs", flush=True)


if __name__ == "__main__":
    main()
