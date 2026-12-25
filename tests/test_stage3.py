"""python -m tests.test_stage3"""
from __future__ import annotations

import numpy as np

from sim.calibration import CalibratedScenario
from sim.engine import make_estimates, make_refresh_errors, refresh_estimates, simulate
from sim.forecast import ResidualPredictor, history
from sim.workload import Trajectory
from tools.trace_stats import episodes


def T(i, gen, tool=()):
    return Trajectory(i, tuple(map(float, gen)), tuple(map(float, tool)))


def test_episode_boundaries():
    def request(start, end, trigger):
        return dict(start_ms=start * 1000, end_ms=end * 1000, step_trigger=trigger)

    sessions = [{"session": "s", "requests": [request(0, 2, "user"), request(3, 5, "tool"),
                 request(8, 9, "user"), request(10, 12, "tool"), request(11, 13, "tool"),
                 request(314, 316, "tool"), request(316, 317, "tool")]}]
    result = episodes(sessions)
    assert [t.gen for _, t in result] == [(2., 2.), (1., 2.), (2.,), (2., 1.)]
    assert [t.tool for _, t in result] == [(1.,), (1.,), (), (0.,)]


def test_refresh_has_same_initial_forecast():
    trajs = [T(0, [2, 3], [1]), T(1, [7]), T(2, [1, 2, 1], [1, 2])]
    errors = make_refresh_errors(trajs, 7)
    noisy = refresh_estimates(trajs, .5, errors)
    assert np.allclose([r[0] for r in noisy], make_estimates(trajs, .5, 7))
    assert all(np.array_equal(a, b) for a, b in zip(errors, make_refresh_errors(trajs, 7)))
    exact = refresh_estimates(trajs, 0., errors)
    for mode in ("blocking", "nonblocking"):
        a = simulate(trajs, 1, "LPT", mode)
        b = simulate(trajs, 1, "LPT", mode, est_remaining=exact)
        assert np.allclose(a.completion, b.completion)


def test_remaining_estimate_used_after_tool():
    trajs = [T(0, [1, 1], [0]), T(1, [2])]
    high = simulate(trajs, 1, "LPT", "nonblocking", est_remaining=[[5., 4.], [3.]])
    low = simulate(trajs, 1, "LPT", "nonblocking", est_remaining=[[5., 1.], [3.]])
    assert list(high.completion) == [2., 4.]
    assert list(low.completion) == [4., 3.]
    assert list(simulate(trajs, 1, "MAS", "nonblocking").completion) == [2., 4.]


def test_predictor_has_no_future_information():
    train = [T(0, [1, 2, 4], [1, 2]), T(1, [3, 2], [2]), T(2, [5])]
    model = ResidualPredictor.fit(train)
    a = T(0, [2, 5, 8], [1, 7])
    b = T(1, [2, 100], [1])
    assert np.array_equal(history(a)[:2], history(b))
    for method in ("age", "regression"):
        assert np.allclose(model.predict(a, method)[:2], model.predict(b, method))


def test_calibration_reproducibility():
    trajs = [T(0, [1, 2], [0]), T(1, [2, 3, 4], [1, 2]), T(2, [5])]
    model = CalibratedScenario.fit(trajs)
    sample = model.generate(100, 42)
    assert sample == model.generate(100, 42)
    assert set(t.n_steps for t in sample) <= {1, 2, 3}
    assert all(0 <= gap <= 300 for t in sample for gap in t.tool)


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print(f"{len(tests)} passed")
