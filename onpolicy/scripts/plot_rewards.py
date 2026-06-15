#!/usr/bin/env python
"""Plot a reward (or any scalar) curve from training logs.

Reads the ``summary.json`` files that the runner exports at the end of training
(via ``SummaryWriter.export_scalars_to_json``) and draws a mean +/- std curve
over all runs found under a results directory. No TensorBoard parsing required.

Usage
-----
    python onpolicy/scripts/plot_rewards.py --result_dir RESULTS_DIR
                                            [--tag average_episode_rewards]
                                            [--out OUT.png] [--max_step N]

``RESULTS_DIR`` may be an experiment folder (containing ``run1/``, ``run2/`` ...),
a single ``run*`` folder, or any folder; every ``summary.json`` beneath it is
treated as one run and the runs are averaged. The figure is saved next to the
logs (by default ``RESULTS_DIR/<tag>_curve.png``).
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")  # headless / server-friendly
import matplotlib.pyplot as plt
import numpy as np


def extract_series(summary_path, tag):
    """Return (steps, values) arrays for `tag` from one summary.json, or None."""
    with open(summary_path) as f:
        data = json.load(f)
    for key, points in data.items():
        # tensorboardX stores add_scalars entries as ".../<tag>/<tag>";
        # match on the last two path segments.
        segments = key.rstrip("/").split("/")
        if len(segments) >= 2 and segments[-1] == tag and segments[-2] == tag:
            points = sorted(points, key=lambda p: p[1])  # p = [walltime, step, value]
            steps = np.array([p[1] for p in points], dtype=np.float64)
            values = np.array([p[2] for p in points], dtype=np.float64)
            return steps, values
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result_dir", required=True,
                        help="Results folder to scan for summary.json files.")
    parser.add_argument("--tag", default="average_episode_rewards",
                        help="Scalar tag to plot (default: average_episode_rewards).")
    parser.add_argument("--out", default=None,
                        help="Output image path (default: <result_dir>/<tag>_curve.png).")
    parser.add_argument("--max_step", type=int, default=None,
                        help="Optionally clip the x-axis to this many env steps.")
    args = parser.parse_args()

    summary_files = sorted(glob.glob(os.path.join(args.result_dir, "**", "summary.json"),
                                     recursive=True))
    if not summary_files:
        print(f"[plot_rewards] no summary.json found under {args.result_dir}; nothing to plot.")
        return

    runs = []
    for sf in summary_files:
        series = extract_series(sf, args.tag)
        if series is not None and len(series[0]) > 0:
            runs.append(series)
    if not runs:
        print(f"[plot_rewards] tag '{args.tag}' not found in any summary.json under {args.result_dir}.")
        return

    # Interpolate every run onto a shared step grid, then average.
    grid = np.array(sorted({s for steps, _ in runs for s in steps}), dtype=np.float64)
    if args.max_step is not None:
        grid = grid[grid <= args.max_step]
    stacked = np.vstack([np.interp(grid, steps, values) for steps, values in runs])
    mean, std = stacked.mean(axis=0), stacked.std(axis=0)

    plt.figure(figsize=(7, 4.5))
    plt.plot(grid, mean, label=f"{args.tag} (mean of {len(runs)} run{'s' if len(runs) > 1 else ''})")
    if len(runs) > 1:
        plt.fill_between(grid, mean - std, mean + std, alpha=0.25, label="+/- 1 std")
    plt.xlabel("environment steps")
    plt.ylabel(args.tag)
    plt.title(os.path.normpath(args.result_dir))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    out = args.out or os.path.join(args.result_dir, f"{args.tag}_curve.png")
    plt.savefig(out, dpi=200)
    print(f"[plot_rewards] saved {out}  ({len(runs)} run(s), {len(grid)} points)")


if __name__ == "__main__":
    main()
