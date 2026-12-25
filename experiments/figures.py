"""Три итоговых рисунка по таблицам новых экспериментов."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from experiments.run_stage3 import OUT, ROOT, SIZES, SLOTS, SIGMAS
from sim.workload import SCENARIOS
from tools.trace_stats import OUT as TRACE

FIG = ROOT / "results" / "figures"
NAMES = (*SCENARIOS, "calibrated")
COLORS = {"FIFO": "#555555", "SPT_frozen": "#e67e22", "LPT_frozen": "#21936f",
          "LPT_refresh": "#21936f", "MAS": "#7570b3", "LPT_age": "#2476b9",
          "LPT_regression": "#cc4778", "LPT_regression_frozen": "#9b6829"}
LABELS = {"FIFO": "FIFO", "SPT_frozen": "SPT", "LPT_frozen": "LPT (oracle)",
          "LPT_refresh": "LPT (refresh)", "MAS": "MAS", "LPT_age": "LPT (age)",
          "LPT_regression": "LPT (regression)", "LPT_regression_frozen": "LPT (reg. frozen)"}
MARKERS = {"FIFO": "o", "SPT_frozen": "s", "LPT_frozen": "^", "LPT_refresh": "^",
           "MAS": "D", "LPT_age": "P", "LPT_regression": "X", "LPT_regression_frozen": "v"}
LS = {"blocking": "-", "nonblocking": "--"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                    "figure.dpi": 150, "axes.grid": True, "grid.alpha": .2})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def line(ax, data, metric, policy, mode):
    data = data[(data.policy == policy) & (data["mode"] == mode)].sort_values("K")
    color = COLORS[policy]
    y = data[metric].to_numpy()
    ci = data[f"{metric}_ci95"].to_numpy()
    ax.plot(data.K, y, color=color, ls=LS[mode], marker=MARKERS[policy], ms=3, lw=1.5)
    ax.fill_between(data.K, y - ci, y + ci, color=color, alpha=.12, linewidth=0)


def slots_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(SLOTS, [str(k) for k in SLOTS])


def legend(policies, modes=True):
    handles = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], ms=4, lw=2,
                      label=LABELS[p]) for p in policies]
    if modes:
        handles += [Line2D([], [], color="black", ls=ls, label=m) for m, ls in LS.items()]
    return handles


def tradeoff(summary):
    data = summary[(summary.N == 250) & (summary.sigma == 0)]
    policies = ("FIFO", "SPT_frozen", "LPT_frozen", "MAS")
    metrics = ("makespan_ratio", "mean_completion_ratio", "p95_completion_ratio", "gpu_util")
    labels = ("Makespan / FIFO", "Среднее / FIFO", "p95 / FIFO", "Загрузка GPU")
    fig, axes = plt.subplots(4, len(NAMES), figsize=(15, 9), sharex=True, sharey="row")
    for j, name in enumerate(NAMES):
        for i, (metric, label) in enumerate(zip(metrics, labels)):
            ax = axes[i, j]
            for policy in policies:
                for mode in LS:
                    line(ax, data[data.scenario == name], metric, policy, mode)
            if i < 3:
                ax.axhline(1, color="black", lw=.7, alpha=.5)
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(name)
            if i == 3:
                ax.set_xlabel("K")
            slots_axis(ax)
    fig.suptitle("Сравнение политик при точной информации о длине (N = 250)", y=.995)
    fig.legend(handles=legend(policies), loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(.5, .969))
    fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "policy_tradeoff")


def heatmap(summary):
    data = summary[(summary["mode"] == "nonblocking") & summary.policy.isin(["LPT_frozen", "LPT_refresh"])
                   & summary.scenario.isin(NAMES)]
    norm = TwoSlopeNorm(vmin=min(.65, data.makespan_ratio.min()), vcenter=1.,
                        vmax=max(1.2, data.makespan_ratio.max()))
    fig, axes = plt.subplots(2 * len(SIZES), len(NAMES), figsize=(14, 14), sharex=True, sharey=True,
                             layout="constrained")
    for i, n in enumerate(SIZES):
        for j, name in enumerate(NAMES):
            for r, policy in enumerate(("LPT_frozen", "LPT_refresh")):
                ax = axes[2*i+r, j]
                frame = data[(data.N == n) & (data.scenario == name) & (data.policy == policy)]
                values = frame.pivot(index="sigma", columns="K", values="makespan_ratio").reindex(
                    index=SIGMAS, columns=SLOTS).to_numpy()
                im = ax.imshow(values, origin="lower", aspect="auto", cmap="RdYlGn_r", norm=norm)
                ax.grid(False)
                ax.set_xticks(range(len(SLOTS)), SLOTS)
                ax.set_yticks(range(len(SIGMAS)), SIGMAS)
                if j == 0:
                    ax.set_ylabel(f"N={n}, {policy.split('_')[1]}\nОшибка σ")
                if i == 0 and r == 0:
                    ax.set_title(name)
                if i == len(SIZES)-1 and r == 1:
                    ax.set_xlabel("K")
                for y, row in enumerate(values):
                    for x, val in enumerate(row):
                        ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=axes, label="Makespan / FIFO", shrink=.75)
    fig.suptitle("Обновление оценки остатка при разных K и σ (non-blocking)")
    save(fig, "forecast_heatmap")


def trace_validation(summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    residual = pd.read_csv(TRACE / "residual_by_age.csv")
    ax = axes[0, 0]
    for sample, color in (("train", "#555555"), ("test", "#2476b9")):
        r = residual[residual["sample"] == sample]
        ax.plot(r.age_median_s, r.remaining_mean_s, color=color, marker="o", label=f"{sample}: среднее")
        if sample == "test":
            ax.plot(r.age_median_s, r.remaining_median_s, color=color, ls=":", marker="o", label="test: медиана")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Возраст эпизода, с")
    ax.set_ylabel("Остаток, с")
    ax.set_title("Условный остаток по возрасту")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    errors = pd.read_csv(TRACE / "forecast_errors.csv")
    errors = errors[(errors.forecast == "refresh") & errors.stage.isin(["initial", "later"])]
    for i, method in enumerate(("age", "regression")):
        r = errors[errors.method == method].set_index("stage").loc[["initial", "later"]]
        ax.bar(np.arange(2) + (i-.5)*.3, r.log_rmse, .3, color=COLORS[f"LPT_{method}"], label=method)
    ax.set_xticks([0, 1], ["Первый шаг", "Следующие шаги"])
    ax.set_ylabel("RMSE(log R)")
    ax.set_title("Ошибка прогноза на второй неделе")
    ax.legend(frameon=False)
    data = summary[(summary.scenario == "trace_test") & (summary.N == 250) & (summary.sigma == 0)]
    policies = ("FIFO", "LPT_frozen", "MAS", "LPT_age", "LPT_regression", "LPT_regression_frozen")
    for ax, mode in zip(axes[1], LS):
        for policy in policies:
            line(ax, data, "makespan_ratio", policy, mode)
        slots_axis(ax)
        ax.set_title(f"Trace replay, N=250, {mode}")
        ax.set_xlabel("K")
        ax.set_ylabel("Makespan / FIFO")
        ax.legend(handles=legend(policies, modes=False), frameon=False, fontsize=7, ncol=2)
    save(fig, "trace_validation")


def main():
    summary = pd.read_csv(OUT / "summary.csv")
    tradeoff(summary)
    heatmap(summary)
    trace_validation(summary)


if __name__ == "__main__":
    main()
