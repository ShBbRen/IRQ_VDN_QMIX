import argparse
import os
import re
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


SEED_PATTERN = re.compile(r"seed(\d+)")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results", type=str)
    parser.add_argument("--output_dir", default="plots", type=str)
    parser.add_argument("--smooth", default=0.6, type=float)
    parser.add_argument("--dpi", default=200, type=int)
    return parser.parse_args()


def smooth_curve(values: np.ndarray, weight: float) -> np.ndarray:
    if weight <= 0:
        return values.copy()
    if weight >= 1:
        raise ValueError("--smooth must be in [0, 1).")

    smoothed = np.empty_like(values, dtype=np.float64)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = weight * smoothed[i - 1] + (1 - weight) * values[i]
    return smoothed


def load_scalar(event_file: str, metric: str) -> Tuple[np.ndarray, np.ndarray]:
    accumulator = EventAccumulator(event_file)
    accumulator.Reload()

    tags = accumulator.Tags().get("scalars", [])
    if metric not in tags:
        raise KeyError(f"Metric '{metric}' not found in {event_file}. Available: {tags}")

    events = accumulator.Scalars(metric)
    steps = np.array([event.step for event in events], dtype=np.int64)
    values = np.array([event.value for event in events], dtype=np.float64)
    return steps, values


def collect_runs(results_dir: str, metric: str) -> Dict[str, List[Tuple[int, np.ndarray, np.ndarray]]]:
    grouped = {}

    for method in sorted(os.listdir(results_dir)):
        method_dir = os.path.join(results_dir, method)
        if not os.path.isdir(method_dir):
            continue

        runs = []
        for run_name in sorted(os.listdir(method_dir)):
            run_dir = os.path.join(method_dir, run_name)
            if not os.path.isdir(run_dir):
                continue

            match = SEED_PATTERN.search(run_name)
            if match is None:
                continue

            seed = int(match.group(1))
            event_files = [
                os.path.join(run_dir, file_name)
                for file_name in os.listdir(run_dir)
                if file_name.startswith("events.out.tfevents")
            ]
            if not event_files:
                continue

            event_file = sorted(event_files)[-1]
            steps, values = load_scalar(event_file, metric)
            runs.append((seed, steps, values))

        if runs:
            grouped[method] = sorted(runs, key=lambda item: item[0])

    if not grouped:
        raise FileNotFoundError(f"No runs with metric '{metric}' found under {results_dir}.")

    return grouped


def align_runs(runs: List[Tuple[int, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    common_steps = set(runs[0][1].tolist())
    for _, steps, _ in runs[1:]:
        common_steps &= set(steps.tolist())

    if not common_steps:
        raise ValueError("Runs do not share any common logging steps.")

    common_steps = np.array(sorted(common_steps), dtype=np.int64)
    aligned_values = []

    for _, steps, values in runs:
        index = {step: idx for idx, step in enumerate(steps.tolist())}
        aligned_values.append(np.array([values[index[step]] for step in common_steps], dtype=np.float64))

    return common_steps, np.stack(aligned_values, axis=0)


def plot_results(results_dir: str, metric: str, output: str, smooth: float, dpi: int):
    grouped = collect_runs(results_dir, metric)

    plt.figure(figsize=(9, 6))
    colors = {
        "iql": "#1f77b4",
        "vdn": "#2ca02c",
        "qmix": "#d62728",
    }

    for method, runs in grouped.items():
        steps, values = align_runs(runs)
        mean = values.mean(axis=0)
        std = values.std(axis=0)

        mean_smooth = smooth_curve(mean, smooth)
        upper_smooth = smooth_curve(mean + std, smooth)
        lower_smooth = smooth_curve(mean - std, smooth)

        color = colors.get(method, None)
        label = f"{method.upper()}"
        plt.plot(steps, mean_smooth, label=label, linewidth=2.2, color=color)
        plt.fill_between(steps, lower_smooth, upper_smooth, alpha=0.18, color=color)

    plt.xlabel("Environment Steps")
    plt.ylabel(metric)
    plt.title(f"{metric}")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=dpi)
    plt.close()
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    args = parse_args()
    metrics = [
        "test_return_mean",
        "test_return_std",
        "return_mean",
        "return_std",
    ]

    os.makedirs(args.output_dir, exist_ok=True)

    for metric in metrics:
        output = os.path.join(args.output_dir, f"{metric}.png")
        plot_results(
            results_dir=args.results_dir,
            metric=metric,
            output=output,
            smooth=args.smooth,
            dpi=args.dpi,
        )
