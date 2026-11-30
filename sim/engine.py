"""Дискретно-событийная симуляция rollout-батча.

blocking    - слот занят всю траекторию, включая tool calls
nonblocking - слот занят только на LLM-этапе
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .workload import Trajectory

POLICIES = ("FIFO", "SPT", "LPT")
MODES = ("blocking", "nonblocking")

END_TRAJ, END_GEN, END_TOOL = 0, 1, 2


@dataclass
class Segment:
    tid: int
    slot: int
    start: float
    end: float
    kind: str  # "gen" / "hold"


@dataclass
class SimResult:
    mode: str
    policy: str
    n_slots: int
    completion: np.ndarray
    makespan: float
    slot_busy_time: float
    gpu_work: float
    max_concurrency: int
    segments: list[Segment] = field(default_factory=list)


def make_estimates(trajs: Sequence[Trajectory], sigma: float, seed: int) -> np.ndarray:
    # L_hat = L * exp(sigma * z)
    L = np.array([t.total_len for t in trajs])
    if sigma == 0:
        return L
    rng = np.random.default_rng((seed, 7919))
    return L * np.exp(sigma * rng.standard_normal(len(L)))


def simulate(trajs: Sequence[Trajectory], n_slots: int, policy: str,
             mode: str = "blocking", est_total=None, record: bool = False) -> SimResult:
    assert policy in POLICIES and mode in MODES and n_slots >= 1

    n = len(trajs)
    est = np.array([t.total_len for t in trajs]) if est_total is None else np.asarray(est_total, float)
    seq = itertools.count()
    ready = []    # (prio, seq, i)
    events = []   # (time, seq, type, i, slot)
    free_slots = list(range(n_slots))
    step = [0] * n
    done = np.zeros(n)
    completion = np.full(n, np.nan)
    segments = []
    busy = 0.0
    in_use = 0
    max_conc = 0

    def prio(i, t):
        if policy == "FIFO":
            return t
        rem = max(est[i] - done[i], 0.0)
        return rem if policy == "SPT" else -rem

    for i in range(n):
        heapq.heappush(ready, (prio(i, 0.0), next(seq), i))

    t = 0.0
    while True:
        while free_slots and ready:
            _, _, i = heapq.heappop(ready)
            s = heapq.heappop(free_slots)
            in_use += 1
            max_conc = max(max_conc, in_use)
            tr = trajs[i]
            if mode == "blocking":
                dur = tr.total_len
                if record:
                    cur = t
                    for k, g in enumerate(tr.gen):
                        segments.append(Segment(tr.tid, s, cur, cur + g, "gen"))
                        cur += g
                        if k < len(tr.tool):
                            segments.append(Segment(tr.tid, s, cur, cur + tr.tool[k], "hold"))
                            cur += tr.tool[k]
                heapq.heappush(events, (t + dur, next(seq), END_TRAJ, i, s))
            else:
                dur = tr.gen[step[i]]
                if record:
                    segments.append(Segment(tr.tid, s, t, t + dur, "gen"))
                heapq.heappush(events, (t + dur, next(seq), END_GEN, i, s))
            busy += dur

        if not events:
            break

        # все события в один момент обрабатываем до раздачи слотов
        t = events[0][0]
        while events and events[0][0] == t:
            _, _, kind, i, s = heapq.heappop(events)
            tr = trajs[i]
            if kind == END_TRAJ:
                heapq.heappush(free_slots, s)
                in_use -= 1
                done[i] = tr.total_len
                completion[i] = t
            elif kind == END_GEN:
                heapq.heappush(free_slots, s)
                in_use -= 1
                k = step[i]
                done[i] += tr.gen[k]
                if k == tr.n_steps - 1:
                    completion[i] = t
                else:
                    heapq.heappush(events, (t + tr.tool[k], next(seq), END_TOOL, i, -1))
            else:
                k = step[i]
                done[i] += tr.tool[k]
                step[i] = k + 1
                heapq.heappush(ready, (prio(i, t), next(seq), i))

    assert not np.isnan(completion).any()
    return SimResult(mode, policy, n_slots, completion,
                     float(completion.max()) if n else 0.0, busy,
                     float(sum(tr.gpu_work for tr in trajs)), max_conc, segments)
