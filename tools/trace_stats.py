"""Загрузка временных меток FreeInference Agentic Trace и анализ эпизодов."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from sim.workload import Trajectory

DATASET = "harvardMadsys/freeinference_agentic_trace"
API = "https://datasets-server.huggingface.co/rows"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "trace"
GAP_CAP = 300.0


def download(split: str, limit: int, path: Path) -> None:
    sessions = []
    week = datetime.strptime(split, "week_%Y_%m_%d").replace(tzinfo=timezone.utc)
    week_start = week.timestamp() * 1000
    week_end = (week + timedelta(days=7)).timestamp() * 1000
    for offset in range(0, limit, 10):
        query = urlencode(dict(dataset=DATASET, config="traces", split=split,
                               offset=offset, length=min(10, limit - offset)))
        with urlopen(f"{API}?{query}", timeout=120) as response:
            rows = json.load(response)["rows"]
        for item in rows:
            row = item["row"]
            requests = row.get("requests") or []
            times = [r["start_ms"] for r in requests if r.get("start_ms") is not None]
            origin = min(times, default=0)
            boundary = min(row["start_ms"] - week_start, week_end - row["end_ms"]) / 1000
            # Сохраняем только относительные времена и тип запуска запроса.
            sessions.append({"session": f"{split}:{item['row_idx']}", "boundary_s": boundary, "requests": [
                {"start_ms": r["start_ms"] - origin, "end_ms": r["end_ms"] - origin,
                 "step_trigger": r.get("step_trigger")}
                for r in requests if r.get("start_ms") is not None
                and r.get("end_ms") is not None]})
        print(f"{split}: {len(sessions)} sessions", flush=True)
        if not rows:
            break
    if not sessions:
        raise ValueError(f"Empty split: {split}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(s) + "\n" for s in sessions), encoding="utf-8")
    temp.replace(path)


def load_sessions(paths):
    return [json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines()]


def valid_requests(session):
    return sorted((r for r in session["requests"] if r["end_ms"] > r["start_ms"]),
                  key=lambda r: r["start_ms"])


def episodes(sessions, gap_cap=GAP_CAP):
    result = []
    for session in sessions:
        gen, tool = [], []
        previous_end = None
        for r in valid_requests(session):
            duration = (r["end_ms"] - r["start_ms"]) / 1000
            if gen:
                gap = (r["start_ms"] - previous_end) / 1000
                if r.get("step_trigger") == "tool" and 0 <= gap <= gap_cap:
                    tool.append(gap)
                else:
                    result.append((session["session"], Trajectory(len(result), tuple(gen), tuple(tool))))
                    gen, tool = [], []
            gen.append(duration)
            previous_end = r["end_ms"]
        if gen:
            result.append((session["session"], Trajectory(len(result), tuple(gen), tuple(tool))))
    return result


def summary(name, values):
    x = np.asarray(values, float)
    if not len(x):
        return dict(what=name, n=0)
    return dict(what=name, n=len(x), mean=x.mean(), p50=np.median(x),
                p90=np.quantile(x, .9), p95=np.quantile(x, .95),
                p99=np.quantile(x, .99), max=x.max())


def analyze(sessions, gap_cap=GAP_CAP):
    requests, gaps, steps, lengths = [], defaultdict(list), [], []
    for session in sessions:
        rows = valid_requests(session)
        if not rows:
            continue
        steps.append(len(rows))
        lengths.append((max(r["end_ms"] for r in rows) - rows[0]["start_ms"]) / 1000)
        requests.extend((r["end_ms"] - r["start_ms"]) / 1000 for r in rows)
        for cur, nxt in zip(rows, rows[1:]):
            gaps[str(nxt.get("step_trigger"))].append((nxt["start_ms"] - cur["end_ms"]) / 1000)
    pool = episodes(sessions, gap_cap)
    rows = [summary("llm_request_s", requests), summary("requests_per_session", steps),
            summary("session_span_s", lengths)]
    rows.extend(summary(f"gap_s[{trigger}]", [v for v in x if v >= 0])
                for trigger, x in sorted(gaps.items()))
    rows.extend([summary("episode_steps", [t.n_steps for _, t in pool]),
                 summary("episode_length_s", [t.total_len for _, t in pool]),
                 summary("episode_tool_s", [x for _, t in pool for x in t.tool])])
    counts = dict(sessions=len(sessions), valid_sessions=len(steps), episodes=len(pool),
                  overlapping_pairs=sum(v < 0 for x in gaps.values() for v in x),
                  long_tool_gaps=sum(v > gap_cap for v in gaps.get("tool", [])),
                  gap_cap_s=gap_cap)
    return pd.DataFrame(rows), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="week_2026_05_17")
    parser.add_argument("--max-sessions", type=int, default=106)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    path = OUT / f"{args.split}_{args.max_sessions}.jsonl"
    if args.refresh or not path.exists():
        download(args.split, args.max_sessions, path)
    sessions = load_sessions([path])
    stats, counts = analyze(sessions)
    print(stats.round(3).to_string(index=False))
    print(counts)


if __name__ == "__main__":
    main()
