from __future__ import annotations

from typing import Sequence

import numpy as np

from .engine import SimResult
from .workload import Trajectory


def lower_bound(trajs: Sequence[Trajectory], n_slots: int, mode: str) -> float:
    L = np.array([t.total_len for t in trajs])
    occ = L.sum() if mode == "blocking" else sum(t.gpu_work for t in trajs)
    return float(max(L.max(), occ / n_slots))


def compute(res: SimResult, trajs: Sequence[Trajectory]) -> dict:
    C = res.completion
    L = np.array([t.total_len for t in trajs])
    M = res.makespan
    cap = res.n_slots * M
    lb = lower_bound(trajs, res.n_slots, res.mode)
    return {
        "makespan": M,
        "lb": lb,
        "makespan_over_lb": M / lb,
        "mean_completion": float(C.mean()),
        "p95_completion": float(np.percentile(C, 95)),
        "mean_queue_delay": float((C - L).mean()),
        "gpu_util": res.gpu_work / cap,
        "slot_occupied": res.slot_busy_time / cap,
        "slot_idle": 1.0 - res.slot_busy_time / cap,
        "tool_hold": (res.slot_busy_time - res.gpu_work) / cap,
        "max_concurrency": res.max_concurrency,
    }
