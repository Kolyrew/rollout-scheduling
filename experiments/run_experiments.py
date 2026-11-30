"""python -m experiments.run_experiments"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from sim.engine import MODES, POLICIES, make_estimates, simulate
from sim.metrics import compute
from sim.workload import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"

N_TRAJ = 256
SLOTS = (8, 16, 32, 64, 128)
SEEDS = range(10)
SIGMAS = (0.0, 0.25, 0.5, 1.0, 1.5)
NOISE_K = 32

COLORS = {"FIFO": "#257de0", "SPT": "#f47230", "LPT": "#00b894"}
MARKERS = {"FIFO": "o", "SPT": "s", "LPT": "^"}
LS = {"blocking": "-", "nonblocking": "--"}
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "figure.dpi": 130,
})


def run_grid() -> pd.DataFrame:
    rows = []
    for (sc_name, sc), seed in itertools.product(SCENARIOS.items(), SEEDS):
        trajs = sc.generate(N_TRAJ, seed)
        for K, mode, pol in itertools.product(SLOTS, MODES, POLICIES):
            m = compute(simulate(trajs, K, pol, mode), trajs)
            rows.append(dict(scenario=sc_name, seed=seed, K=K, mode=mode, policy=pol, **m))
    return pd.DataFrame(rows)


def run_noise() -> pd.DataFrame:
    rows = []
    for (sc_name, sc), seed in itertools.product(SCENARIOS.items(), SEEDS):
        trajs = sc.generate(N_TRAJ, seed)
        for sigma, mode, pol in itertools.product(SIGMAS, MODES, POLICIES):
            if pol == "FIFO" and sigma > 0:
                continue
            est = make_estimates(trajs, sigma, seed)
            m = compute(simulate(trajs, NOISE_K, pol, mode, est_total=est), trajs)
            rows.append(dict(scenario=sc_name, seed=seed, sigma=sigma, mode=mode, policy=pol, **m))
    return pd.DataFrame(rows)


def relative_to_fifo(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    base = df[df.policy == "FIFO"].set_index([k for k in keys if k != "policy"])[metrics]
    out = df.join(base, on=[k for k in keys if k != "policy"], rsuffix="_fifo")
    for m in metrics:
        out[m + "_rel"] = out[m] / out[m + "_fifo"]
    return out


def _mean_ci(g: pd.Series):
    m = g.mean()
    h = 1.96 * g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0
    return m, h


def fig_gantt():
    trajs = SCENARIOS["bimodal"].generate(12, seed=3)
    K = 3
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.2), sharex=True)
    for ax, mode in zip(axes, MODES):
        r = simulate(trajs, K, "LPT", mode, record=True)
        for s in r.segments:
            if s.kind == "gen":
                ax.barh(s.slot, s.end - s.start, left=s.start, height=0.62,
                        color="#257de0", edgecolor="white", linewidth=0.8)
            else:
                ax.barh(s.slot, s.end - s.start, left=s.start, height=0.62,
                        color="#d9d9d9", edgecolor="white", linewidth=0.8, hatch="///")
        seen = set()
        for s in r.segments:
            key = (s.tid, s.slot)
            if key not in seen and s.end - s.start > 2.5:
                seen.add(key)
                ax.text(s.start + 0.4, s.slot, str(s.tid), va="center", fontsize=7, color="white")
        ax.axvline(r.makespan, color="#333333", lw=1, ls=":")
        ax.text(r.makespan, K - 0.45, f" makespan={r.makespan:.0f} c", fontsize=8, va="bottom")
        util = r.gpu_work / (K * r.makespan)
        ax.set_title(f"{mode}: полезная загрузка GPU {util:.0%}", loc="left", fontsize=9)
        ax.set_yticks(range(K), [f"слот {i}" for i in range(K)])
        ax.set_ylim(-0.6, K - 0.1)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("время, с")
    fig.legend(handles=[Patch(color="#257de0", label="LLM-генерация"),
                        Patch(facecolor="#d9d9d9", hatch="///", label="слот удерживается во время tool call")],
               loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("12 траекторий (сценарий bimodal), 3 слота, LPT", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "gantt.png")
    plt.close(fig)


def fig_policies(df: pd.DataFrame):
    metrics = ["makespan", "mean_completion", "p95_completion"]
    rel = relative_to_fifo(df, ["scenario", "seed", "K", "mode", "policy"], metrics)
    titles = {"makespan": "makespan / FIFO", "mean_completion": "среднее время заверш. / FIFO",
              "p95_completion": "p95 времени заверш. / FIFO"}
    scs = list(SCENARIOS)
    fig, axes = plt.subplots(3, len(scs), figsize=(12, 7.5), sharex=True, sharey="row")
    for r_i, m in enumerate(metrics):
        for c_i, sc in enumerate(scs):
            ax = axes[r_i, c_i]
            ax.axhline(1.0, color=COLORS["FIFO"], lw=1.2)
            for mode, pol in itertools.product(MODES, ("SPT", "LPT")):
                d = rel[(rel.scenario == sc) & (rel["mode"] == mode) & (rel.policy == pol)]
                st = d.groupby("K")[m + "_rel"].apply(lambda g: pd.Series(_mean_ci(g), index=["m", "h"])).unstack()
                ax.plot(st.index, st.m, ls=LS[mode], color=COLORS[pol], marker=MARKERS[pol], ms=4)
                ax.fill_between(st.index, st.m - st.h, st.m + st.h, color=COLORS[pol], alpha=0.12, lw=0)
            ax.set_xscale("log", base=2)
            ax.set_xticks(SLOTS, [str(k) for k in SLOTS])
            if r_i == 0:
                ax.set_title(sc, fontsize=10)
            if c_i == 0:
                ax.set_ylabel(titles[m])
            if r_i == 2:
                ax.set_xlabel(f"число слотов K (N={N_TRAJ})")
    handles = [Line2D([], [], color=COLORS["FIFO"], lw=1.2, label="FIFO (=1)"),
               Line2D([], [], color=COLORS["SPT"], marker="s", ms=4, label="SPT"),
               Line2D([], [], color=COLORS["LPT"], marker="^", ms=4, label="LPT"),
               Line2D([], [], color="#555555", ls="-", label="blocking"),
               Line2D([], [], color="#555555", ls="--", label="non-blocking")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.text(0.01, 0.005, "Ниже 1 - лучше FIFO. Среднее по 10 seed, заливка - 95% ДИ. "
             "Сравнение парное: одинаковые траектории для всех политик.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(FIG / "policies.png")
    plt.close(fig)


def fig_modes(df: pd.DataFrame):
    scs = list(SCENARIOS)
    fig, axes = plt.subplots(1, len(scs), figsize=(12, 3.2), sharey=True)
    for ax, sc in zip(axes, scs):
        for mode, pol in itertools.product(MODES, POLICIES):
            d = df[(df.scenario == sc) & (df["mode"] == mode) & (df.policy == pol)]
            st = d.groupby("K").gpu_util.mean()
            ax.plot(st.index, st.values, ls=LS[mode], color=COLORS[pol], marker=MARKERS[pol], ms=4)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SLOTS, [str(k) for k in SLOTS])
        ax.set_title(sc, fontsize=10)
        ax.set_xlabel("K")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("полезная загрузка GPU")
    handles = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], ms=4, label=p) for p in POLICIES]
    handles += [Line2D([], [], color="#555555", ls=LS[m], label=m) for m in MODES]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIG / "gpu_util.png")
    plt.close(fig)


def fig_noise(dn: pd.DataFrame, df: pd.DataFrame):
    fifo = df[(df.K == NOISE_K) & (df.policy == "FIFO")].set_index(["scenario", "seed", "mode"])
    d = dn.join(fifo[["makespan", "mean_completion"]], on=["scenario", "seed", "mode"], rsuffix="_fifo")
    d["mk_rel"] = d.makespan / d.makespan_fifo
    d["mc_rel"] = d.mean_completion / d.mean_completion_fifo
    scs = list(SCENARIOS)
    fig, axes = plt.subplots(2, len(scs), figsize=(12, 5.2), sharex=True, sharey="row")
    for c_i, sc in enumerate(scs):
        for r_i, (col, lab) in enumerate([("mk_rel", "makespan / FIFO"), ("mc_rel", "среднее заверш. / FIFO")]):
            ax = axes[r_i, c_i]
            ax.axhline(1.0, color=COLORS["FIFO"], lw=1.2)
            for mode, pol in itertools.product(MODES, ("SPT", "LPT")):
                x = d[(d.scenario == sc) & (d["mode"] == mode) & (d.policy == pol)]
                st = x.groupby("sigma")[col].mean()
                ax.plot(st.index, st.values, ls=LS[mode], color=COLORS[pol], marker=MARKERS[pol], ms=4)
            if r_i == 0:
                ax.set_title(sc, fontsize=10)
            if c_i == 0:
                ax.set_ylabel(lab)
            if r_i == 1:
                ax.set_xlabel("шум оценки длины, sigma")
    handles = [Line2D([], [], color=COLORS["FIFO"], lw=1.2, label="FIFO (=1)"),
               Line2D([], [], color=COLORS["SPT"], marker="s", ms=4, label="SPT"),
               Line2D([], [], color=COLORS["LPT"], marker="^", ms=4, label="LPT"),
               Line2D([], [], color="#555555", ls="-", label="blocking"),
               Line2D([], [], color="#555555", ls="--", label="non-blocking")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False)
    fig.text(0.01, 0.005, f"K={NOISE_K}, N={N_TRAJ}, 10 seed. Оценка длины L*exp(sigma*z).",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(FIG / "noise.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = run_grid()
    df.to_csv(RES / "results.csv", index=False)
    dn = run_noise()
    dn.to_csv(RES / "noise.csv", index=False)
    print(f"{len(df) + len(dn)} runs, {time.time() - t0:.1f} s")
    fig_gantt()
    fig_policies(df)
    fig_modes(df)
    fig_noise(dn, df)
    print("saved to", FIG)


if __name__ == "__main__":
    main()
