"""python -m tests.test_engine  или  pytest"""
from __future__ import annotations

import itertools

import numpy as np

from sim.engine import MODES, POLICIES, make_estimates, simulate
from sim.metrics import compute, lower_bound
from sim.workload import SCENARIOS, Trajectory


def T(tid, gen, tool=()):
    return Trajectory(tid, tuple(float(x) for x in gen), tuple(float(x) for x in tool))


def test_blocking_hand_example():
    # L: A=4, B=3 (1+1+1), C=2, D=5; K=2
    trajs = [T(0, [4]), T(1, [1, 1], [1]), T(2, [2]), T(3, [5])]
    expect = {
        "FIFO": (9, [4, 3, 5, 9]),
        "SPT": (8, [6, 3, 2, 8]),
        "LPT": (7, [4, 7, 7, 5]),
    }
    for pol, (M, C) in expect.items():
        r = simulate(trajs, 2, pol, "blocking")
        assert r.makespan == M, (pol, r.makespan)
        assert np.allclose(r.completion, C), (pol, r.completion)


def test_nonblocking_hand_example():
    # X: gen 2, tool 3, gen 1 (L=6); Y: gen 4 (L=4); K=1
    trajs = [T(0, [2, 1], [3]), T(1, [4])]
    for pol, M, C in [("FIFO", 7, [7, 6]), ("LPT", 7, [7, 6]), ("SPT", 10, [10, 4])]:
        r = simulate(trajs, 1, pol, "nonblocking")
        assert r.makespan == M and np.allclose(r.completion, C), (pol, r.completion)
    # в blocking при K=1 любой порядок даёт сумму длин
    for pol in POLICIES:
        assert simulate(trajs, 1, pol, "blocking").makespan == 10


def _batches():
    for name, sc in SCENARIOS.items():
        for seed in range(3):
            yield name, sc.generate(60, seed)


def test_invariants():
    for name, trajs in _batches():
        L = np.array([t.total_len for t in trajs])
        for mode, pol, K in itertools.product(MODES, POLICIES, (1, 4, 16, 60)):
            r = simulate(trajs, K, pol, mode, record=True)
            m = compute(r, trajs)
            assert r.max_concurrency <= K
            assert np.all(r.completion >= L - 1e-9)
            assert r.makespan >= lower_bound(trajs, K, mode) - 1e-9
            busy_expected = L.sum() if mode == "blocking" else r.gpu_work
            assert np.isclose(r.slot_busy_time, busy_expected)
            assert 0 <= m["gpu_util"] <= 1 + 1e-9 and 0 <= m["slot_idle"] <= 1 + 1e-9
            by_slot = {}
            for s in r.segments:
                by_slot.setdefault(s.slot, []).append((s.start, s.end))
            for iv in by_slot.values():
                iv.sort()
                for (a0, a1), (b0, b1) in zip(iv, iv[1:]):
                    assert b0 >= a1 - 1e-9
            if mode == "nonblocking":
                for tr in trajs:
                    segs = sorted((s.start, s.end) for s in r.segments if s.tid == tr.tid)
                    assert len(segs) == tr.n_steps
                    for k in range(len(segs) - 1):
                        assert segs[k + 1][0] >= segs[k][1] + tr.tool[k] - 1e-9


def test_enough_slots_means_no_queueing():
    for name, trajs in _batches():
        L = np.array([t.total_len for t in trajs])
        for mode, pol in itertools.product(MODES, POLICIES):
            r = simulate(trajs, len(trajs), pol, mode)
            assert np.allclose(r.completion, L)


def test_single_slot_blocking_is_sum():
    for name, trajs in _batches():
        S = sum(t.total_len for t in trajs)
        for pol in POLICIES:
            assert np.isclose(simulate(trajs, 1, pol, "blocking").makespan, S)


def test_spt_optimal_mean_completion_blocking():
    # P||sum C_j: SPT оптимален -> не хуже FIFO и LPT
    for name, trajs in _batches():
        for K in (2, 8):
            m = {p: simulate(trajs, K, p, "blocking").completion.mean() for p in POLICIES}
            assert m["SPT"] <= min(m["FIFO"], m["LPT"]) + 1e-9, (name, K, m)


def _opt_makespan(L, K):
    best = np.inf
    for assign in itertools.product(range(K), repeat=len(L)):
        loads = np.zeros(K)
        for x, a in zip(L, assign):
            loads[a] += x
        best = min(best, loads.max())
    return best


def test_graham_bounds_blocking():
    # LPT <= (4/3 - 1/(3K)) OPT ; любой list scheduling (FIFO) <= (2 - 1/K) OPT
    rng = np.random.default_rng(0)
    for _ in range(40):
        K = int(rng.integers(2, 4))
        L = rng.lognormal(1.0, 0.8, size=8)
        trajs = [T(i, [x]) for i, x in enumerate(L)]
        opt = _opt_makespan(L, K)
        lpt = simulate(trajs, K, "LPT").makespan
        fifo = simulate(trajs, K, "FIFO").makespan
        assert lpt <= (4 / 3 - 1 / (3 * K)) * opt + 1e-9
        assert fifo <= (2 - 1 / K) * opt + 1e-9


def test_determinism_and_noise():
    sc = SCENARIOS["lognormal"]
    a, b = sc.generate(50, 42), sc.generate(50, 42)
    assert a == b
    L = np.array([t.total_len for t in a])
    assert np.array_equal(make_estimates(a, 0.0, 1), L)
    e1, e2 = make_estimates(a, 0.5, 1), make_estimates(a, 0.5, 1)
    assert np.array_equal(e1, e2) and not np.allclose(e1, L)
    r0 = simulate(a, 8, "SPT").completion.mean()
    r1 = simulate(a, 8, "SPT", est_total=e1).completion.mean()
    assert r1 >= r0 - 1e-9


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")
