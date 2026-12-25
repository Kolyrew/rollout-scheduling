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


def make_refresh_errors(trajs: Sequence[Trajectory], seed: int) -> list[np.ndarray]:
    initial = np.random.default_rng((seed, 7919)).standard_normal(len(trajs))
    rng = np.random.default_rng((seed, 104729))
    return [np.r_[z, rng.standard_normal(t.n_steps - 1)] for t, z in zip(trajs, initial)]


def remaining_lengths(tr: Trajectory) -> np.ndarray:
    durations = np.array(tr.gen, dtype=float)
    durations[:-1] += tr.tool
    remaining = np.cumsum(durations[::-1])[::-1]
    remaining[0] = tr.total_len
    return remaining


def refresh_estimates(trajs: Sequence[Trajectory], sigma: float,
                      errors: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [remaining_lengths(t) * np.exp(sigma * z) for t, z in zip(trajs, errors)]


def simulate(trajs: Sequence[Trajectory], n_slots: int, policy: str,
             mode: str = "blocking", est_total=None, record: bool = False,
             est_remaining: Sequence[np.ndarray] | None = None) -> SimResult:
    assert policy in (*POLICIES, "MAS") and mode in MODES and n_slots >= 1

    n = len(trajs)
    if est_remaining is not None and (len(est_remaining) != n or any(
            len(r) != tr.n_steps for r, tr in zip(est_remaining, trajs))):
        raise ValueError("Expected one remaining-time estimate per LLM step")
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
        if policy == "MAS":
            return -done[i]
        rem = (max(est[i] - done[i], 0.0) if est_remaining is None
               else est_remaining[i][step[i]])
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
