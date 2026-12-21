#!/usr/bin/env python3
"""Parses telemetry.jsonl and reports latency percentiles and drop stats.

Usage: python3 scripts/benchmark_report.py [telemetry.jsonl] [--plot]

Prints end-to-end / preprocess / inference percentiles (p50, p95, p99,
p99.9) and the final health snapshot. With --plot and matplotlib
installed, also saves latency_histograms.png next to the telemetry file.
"""

import argparse
import json
import math
import pathlib
import sys


def load_records(path: pathlib.Path) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def percentile(values: list, p: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    values = sorted(values)
    rank = max(1, math.ceil(p * len(values)))
    return values[rank - 1]


def report(records: list) -> None:
    e2e = [r["e2e_us"] for r in records if "e2e_us" in r]
    preprocess = [r["preprocess_us"] for r in records if "preprocess_us" in r]
    inference = [r["inference_us"] for r in records if "inference_us" in r]
    health = [r for r in records if r.get("type") == "health"]

    print(f"frame records: {len(e2e)}")
    for name, values in (("end-to-end", e2e), ("preprocess", preprocess),
                         ("inference", inference)):
        if not values:
            continue
        print(f"{name:>12} us: p50={percentile(values, 0.50):>9.0f} "
              f"p95={percentile(values, 0.95):>9.0f} "
              f"p99={percentile(values, 0.99):>9.0f} "
              f"p99.9={percentile(values, 0.999):>9.0f}")
    if health:
        h = health[-1]
        print(f"frames: {h.get('frames')}  dropped: {h.get('dropped')}  "
              f"motion skipped: {h.get('motion_skipped')}  fps: {h.get('fps'):.2f}")


def plot(records: list, out_path: pathlib.Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ("e2e_us", "preprocess_us", "inference_us"),
                              ("end-to-end", "preprocess", "inference")):
        values = [r[key] / 1000.0 for r in records if key in r]
        ax.hist(values, bins=50)
        ax.set_title(title)
        ax.set_xlabel("ms")
        ax.set_ylabel("frames")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"saved {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", nargs="?", default="telemetry.jsonl")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    path = pathlib.Path(args.telemetry)
    if not path.exists():
        print(f"error: {path} not found", file=sys.stderr)
        return 1
    records = load_records(path)
    report(records)
    if args.plot:
        plot(records, path.with_name("latency_histograms.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
