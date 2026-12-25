"""Калибровка синтетической нагрузки по очищенным эпизодам."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .workload import Dist, Trajectory


def fit_lognormal(values, cap=None):
    x = np.asarray(values, float)
    positive = x[x > 0]
    if not len(positive):
        return Dist("const", 0., cap=cap)
    logs = np.log(positive)
    return Dist("lognormal", float(np.exp(logs.mean())), float(logs.std()), cap)


@dataclass(frozen=True)
class CalibratedScenario:
    steps: np.ndarray
    gen: Dist
    tool: Dist
    zero_tool_ratio: float

    @classmethod
    def fit(cls, trajs, gap_cap=300.):
        gen = [g for t in trajs for g in t.gen]
        tool = np.array([u for t in trajs for u in t.tool])
        return cls(np.array([t.n_steps for t in trajs]), fit_lognormal(gen),
                   fit_lognormal(tool, gap_cap), float(np.mean(tool == 0)) if len(tool) else 0.)

    def generate(self, n: int, seed: int) -> list[Trajectory]:
        rng = np.random.default_rng(seed)
        result = []
        for i, steps in enumerate(rng.choice(self.steps, size=n)):
            gen = self.gen.sample(rng, steps)
            tool = self.tool.sample(rng, steps - 1)
            tool[rng.random(steps - 1) < self.zero_tool_ratio] = 0.
            result.append(Trajectory(i, tuple(map(float, gen)), tuple(map(float, tool))))
        return result

    def parameters(self):
        return dict(steps_mean=self.steps.mean(), steps_p50=np.median(self.steps),
                    steps_max=self.steps.max(), gen_median=self.gen.a, gen_log_sigma=self.gen.b,
                    tool_median=self.tool.a, tool_log_sigma=self.tool.b,
                    tool_cap=self.tool.cap, zero_tool_ratio=self.zero_tool_ratio)
