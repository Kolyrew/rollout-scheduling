"""Данные, параметры нагрузки и качество прогноза на следующей неделе."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from sim.calibration import CalibratedScenario
from sim.forecast import ResidualPredictor, evaluate
from tools.trace_stats import OUT, GAP_CAP, analyze, episodes, load_sessions, summary

TRAIN = OUT / "week_2026_05_17_106.jsonl"
TEST = OUT / "week_2026_05_24_106.jsonl"


def load_data():
    train, test = load_sessions([TRAIN]), load_sessions([TEST])
    return train, test, [t for _, t in episodes(train)], [t for _, t in episodes(test)]


def workload_stats(name, trajs):
    values = {"steps": [t.n_steps for t in trajs], "length_s": [t.total_len for t in trajs],
              "llm_s": [x for t in trajs for x in t.gen], "gap_s": [x for t in trajs for x in t.tool]}
    return [dict(sample=name, **summary(key, x)) for key, x in values.items()]


def main():
    train_sessions, test_sessions, train, test = load_data()
    sources = [("train", TRAIN, train_sessions), ("test", TEST, test_sessions)]
    pd.DataFrame([dict(sample=name, cache=path.name, sessions=len(sessions),
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                  for name, path, sessions in sources]).to_csv(OUT / "source.csv", index=False)
    model = ResidualPredictor.fit(train)
    calibrated = CalibratedScenario.fit(train)
    stats, counts = [], []
    for name, sessions in (("train", train_sessions), ("test", test_sessions)):
        frame, count = analyze(sessions)
        stats.append(frame.assign(sample=name))
        counts.append(dict(sample=name, **count))
    pd.concat(stats).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "counts.csv", index=False)
    sensitivity = []
    for name, sessions in (("train", train_sessions), ("test", test_sessions)):
        for cap in (60., GAP_CAP, 600.):
            pool = [t for _, t in episodes(sessions, cap)]
            sensitivity.extend(dict(sample=name, gap_cap_s=cap, **summary(key, x)) for key, x in
                               (("episode_steps", [t.n_steps for t in pool]),
                                ("episode_length_s", [t.total_len for t in pool])))
    pd.DataFrame(sensitivity).to_csv(OUT / "gap_sensitivity.csv", index=False)
    boundary = []
    for name, sessions in (("train", train_sessions), ("test", test_sessions)):
        for margin in (0., 300., 3600.):
            selected = [s for s in sessions if margin == 0 or s["boundary_s"] >= margin]
            pool = [t for _, t in episodes(selected)]
            boundary.append(dict(sample=name, margin_s=margin, sessions=len(selected),
                                 **summary("episode_length_s", [t.total_len for t in pool])))
    pd.DataFrame(boundary).to_csv(OUT / "boundary_sensitivity.csv", index=False)
    pd.DataFrame([calibrated.parameters()]).to_csv(OUT / "calibration.csv", index=False)
    generated = calibrated.generate(10000, 2026)
    pd.DataFrame(workload_stats("train", train) + workload_stats("test", test) +
                 workload_stats("calibrated", generated)).to_csv(OUT / "calibration_check.csv", index=False)

    residuals = evaluate(model, test)
    residuals.to_csv(OUT / "forecast_predictions.csv", index=False)
    errors = []
    for method, frame in residuals.groupby("method"):
        for stage, subset in (("all", frame), ("initial", frame[frame.step == 0]),
                              ("later", frame[frame.step > 0])):
            for version, column in (("refresh", "predicted_s"), ("frozen", "frozen_s")):
                positive = subset[subset[column] > 0]
                error = np.log(positive[column] / positive.remaining_s)
                errors.append(dict(method=method, forecast=version, stage=stage, n=len(error),
                                   zero_ratio=1 - len(positive) / len(subset),
                                   log_bias=error.mean(), log_sigma=error.std(ddof=0),
                                   log_rmse=np.sqrt(np.mean(error**2)),
                                   mae_s=np.mean(abs(subset[column] - subset.remaining_s))))
    pd.DataFrame(errors).to_csv(OUT / "forecast_errors.csv", index=False)
    ages = []
    for name, trajs in (("train", train), ("test", test)):
        frame = evaluate(model, trajs).query('method == "age"').copy()
        frame["age_bin"] = np.searchsorted(model.age_edges, frame.age_s, side="left")
        for group, values in frame.groupby("age_bin"):
            ages.append(dict(sample=name, age_bin=group, n=len(values), episodes=values.episode.nunique(),
                             age_median_s=values.age_s.median(), remaining_mean_s=values.remaining_s.mean(),
                             remaining_median_s=values.remaining_s.median(),
                             remaining_p90_s=values.remaining_s.quantile(.9),
                             predicted_mean_s=values.predicted_s.mean()))
    pd.DataFrame(ages).to_csv(OUT / "residual_by_age.csv", index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(errors).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
