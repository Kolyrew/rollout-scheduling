"""Генерация синтетических траекторий агентов.

Траектория: gen[0], tool[0], gen[1], ..., gen[n-1]  (время в секундах).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    tid: int
    gen: tuple[float, ...]   # LLM-этапы
    tool: tuple[float, ...]  # вызовы инструментов, len(tool) = len(gen) - 1

    def __post_init__(self):
        if len(self.gen) < 1 or len(self.tool) != len(self.gen) - 1:
            raise ValueError("bad trajectory shape")

    @property
    def n_steps(self) -> int:
        return len(self.gen)

    @property
    def gpu_work(self) -> float:
        return float(sum(self.gen))

    @property
    def tool_time(self) -> float:
        return float(sum(self.tool))

    @property
    def total_len(self) -> float:
        return self.gpu_work + self.tool_time


@dataclass(frozen=True)
class Dist:
    # lognormal: a=медиана, b=sigma; pareto: a=x_min, b=alpha;
    # poisson/geometric: a=среднее число шагов
    kind: str
    a: float
    b: float = 0.0
    cap: float | None = None

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if self.kind == "const":
            x = np.full(size, self.a, dtype=float)
        elif self.kind == "exp":
            x = rng.exponential(self.a, size)
        elif self.kind == "lognormal":
            x = self.a * np.exp(self.b * rng.standard_normal(size))
        elif self.kind == "pareto":
            x = self.a * (1.0 + rng.pareto(self.b, size))
        elif self.kind == "poisson":
            x = 1 + rng.poisson(max(self.a - 1.0, 0.0), size)
        elif self.kind == "geometric":
            x = rng.geometric(1.0 / self.a, size)
        else:
            raise ValueError(self.kind)
        if self.cap is not None:
            x = np.minimum(x, self.cap)
        return x


@dataclass(frozen=True)
class Component:
    turns: Dist
    gen: Dist
    tool: Dist


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    components: tuple[tuple[float, Component], ...]  # (вес, компонент)

    def generate(self, n: int, seed: int) -> list[Trajectory]:
        rng = np.random.default_rng(seed)
        w = np.array([c[0] for c in self.components], dtype=float)
        comp_idx = rng.choice(len(w), size=n, p=w / w.sum())
        out = []
        for tid, ci in enumerate(comp_idx):
            comp = self.components[ci][1]
            n_steps = max(int(comp.turns.sample(rng, 1)[0]), 1)
            gen = comp.gen.sample(rng, n_steps)
            tool = comp.tool.sample(rng, n_steps - 1)
            out.append(Trajectory(tid, tuple(map(float, gen)), tuple(map(float, tool))))
        return out


TOOL_TIMEOUT = 300.0

# TODO: откалибровать по FreeInference trace
SCENARIOS: dict[str, Scenario] = {
    "low_var": Scenario(
        "low_var", "low variance",
        ((1.0, Component(Dist("poisson", 8),
                         Dist("lognormal", 3.0, 0.25),
                         Dist("lognormal", 1.0, 0.25))),),
    ),
    "lognormal": Scenario(
        "lognormal", "lognormal durations, geometric number of steps",
        ((1.0, Component(Dist("geometric", 8, cap=40),
                         Dist("lognormal", 3.0, 0.7),
                         Dist("lognormal", 1.0, 1.0, cap=TOOL_TIMEOUT))),),
    ),
    "heavy_tool": Scenario(
        "heavy_tool", "pareto tool latency",
        ((1.0, Component(Dist("geometric", 8, cap=40),
                         Dist("lognormal", 3.0, 0.7),
                         Dist("pareto", 0.5, 1.3, cap=TOOL_TIMEOUT))),),
    ),
    "bimodal": Scenario(
        "bimodal", "80% short + 20% long",
        (
            (0.8, Component(Dist("poisson", 4),
                            Dist("lognormal", 2.0, 0.5),
                            Dist("lognormal", 0.8, 0.8, cap=TOOL_TIMEOUT))),
            (0.2, Component(Dist("poisson", 20, cap=60),
                            Dist("lognormal", 8.0, 0.5),
                            Dist("lognormal", 2.0, 1.0, cap=TOOL_TIMEOUT))),
        ),
    ),
}


def describe(trajs: Sequence[Trajectory]) -> dict:
    L = np.array([t.total_len for t in trajs])
    W = np.array([t.gpu_work for t in trajs])
    S = np.array([t.n_steps for t in trajs])
    return {
        "n": len(trajs),
        "steps_mean": S.mean(),
        "steps_max": int(S.max()),
        "len_mean": L.mean(),
        "len_p50": np.percentile(L, 50),
        "len_p95": np.percentile(L, 95),
        "len_max": L.max(),
        "len_cv": L.std() / L.mean(),
        "tool_share": 1.0 - W.sum() / L.sum(),
    }
