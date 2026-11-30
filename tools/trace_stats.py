"""Статистика FreeInference Agentic Trace для калибровки сценариев.

pip install datasets zstandard
python -m tools.trace_stats --split week_2026_05_17 --max-sessions 3000

TODO: не проверено на реальных данных
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd


def lognormal_fit(x: np.ndarray) -> dict:
    x = x[x > 0]
    if x.size == 0:
        return {}
    lx = np.log(x)
    return {"n": x.size, "median": float(np.exp(np.median(lx))), "sigma": float(lx.std()),
            "p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="week_2026_05_17")
    ap.add_argument("--max-sessions", type=int, default=3000)
    ap.add_argument("--out", default="results/trace_stats.csv")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset("harvardMadsys/freeinference_agentic_trace", "traces",
                      split=args.split, streaming=True)

    gen_s, steps = [], []
    gaps = defaultdict(list)  # step_trigger -> gaps, s
    for k, sess in enumerate(ds):
        if k >= args.max_sessions:
            break
        reqs = sorted(sess.get("requests") or [], key=lambda r: r.get("start_ms") or 0)
        reqs = [r for r in reqs if r.get("start_ms") is not None and r.get("end_ms") is not None]
        if not reqs:
            continue
        steps.append(len(reqs))
        for r in reqs:
            gen_s.append((r["end_ms"] - r["start_ms"]) / 1000)
        for cur, nxt in zip(reqs, reqs[1:]):
            gap = (nxt["start_ms"] - cur["end_ms"]) / 1000
            trig = str(nxt.get("step_trigger"))
            gaps[trig].append(gap)

    rows = [{"what": "llm_request_s", **lognormal_fit(np.array(gen_s))},
            {"what": "requests_per_session", **lognormal_fit(np.array(steps, float))}]
    for trig, g in sorted(gaps.items(), key=lambda kv: -len(kv[1])):
        rows.append({"what": f"gap_s[trigger={trig}]", **lognormal_fit(np.array(g))})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
