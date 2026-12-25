"""Прогноз остатка по истории уже выполненных шагов."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import remaining_lengths
from .workload import Trajectory


def history(tr: Trajectory) -> np.ndarray:
    # Строка k содержит только информацию, известную перед LLM-шагом k.
    gen = np.r_[0., np.cumsum(tr.gen[:-1])]
    tool = np.r_[0., np.cumsum(tr.tool)]
    step = np.arange(tr.n_steps)
    last_gen = np.r_[0., tr.gen[:-1]]
    last_tool = np.r_[0., tr.tool]
    return np.column_stack((gen + tool, step, gen, tool, last_gen, last_tool))


def features(h: np.ndarray) -> np.ndarray:
    count = np.maximum(h[:, 1], 1)
    return np.log1p(np.column_stack((h[:, :2], h[:, 2] / count,
                                    h[:, 3] / count, h[:, 4:])))


@dataclass(frozen=True)
class ResidualPredictor:
    age_edges: np.ndarray
    age_means: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    @classmethod
    def fit(cls, trajs):
        h = np.concatenate([history(t) for t in trajs])
        r = np.concatenate([remaining_lengths(t) for t in trajs])
        age = h[:, 0]
        edges = np.unique(np.r_[0., np.quantile(age[age > 0], np.arange(1, 8) / 8)]) if np.any(age > 0) else np.array([0.])
        bins = np.searchsorted(edges, age, side="left")
        means = np.array([r[bins == i].mean() if np.any(bins == i) else r.mean()
                          for i in range(len(edges) + 1)])
        x = features(h)
        center, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1.
        x = np.column_stack((np.ones(len(x)), (x - center) / scale))
        ridge = np.eye(x.shape[1]) * 10.
        ridge[0, 0] = 0.
        coef = np.linalg.solve(x.T @ x + ridge, x.T @ np.log(r))
        return cls(edges, means, center, scale, coef)

    def predict(self, tr: Trajectory, method: str) -> np.ndarray:
        h = history(tr)
        if method == "age":
            return self.age_means[np.searchsorted(self.age_edges, h[:, 0], side="left")]
        if method == "regression":
            x = (features(h) - self.center) / self.scale
            return np.exp(self.coef[0] + x @ self.coef[1:])
        raise ValueError(method)

    def estimates(self, trajs, method):
        return [self.predict(t, method) for t in trajs]


def evaluate(model: ResidualPredictor, trajs) -> pd.DataFrame:
    rows = []
    for t in trajs:
        actual = remaining_lengths(t)
        for method in ("age", "regression"):
            predicted = model.predict(t, method)
            frozen = np.maximum(predicted[0] - history(t)[:, 0], 0.)
            for k, (a, r, p, f) in enumerate(zip(history(t)[:, 0], actual, predicted, frozen)):
                rows.append(dict(episode=t.tid, step=k, age_s=a, remaining_s=r,
                                 method=method, predicted_s=p, frozen_s=f,
                                 log_error=np.log(p / r)))
    return pd.DataFrame(rows)
