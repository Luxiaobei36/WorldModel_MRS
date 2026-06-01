import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


METHOD_COLORS = {
    "Ours": "#1f77b4",
    "Vanilla-Eureka": "#d62728",
    "Ablation-WM": "#ff7f0e",
    "Manual-R": "#2ca02c",
}


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_bool(value):
    return str(value).lower() in {"true", "1", "yes"}


def smooth(values, window=21):
    if len(values) < window:
        return np.asarray(values, dtype=float)
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="same")


def plot_reward_curves(history, out_dir):
    grouped = defaultdict(list)
    for row in history:
        grouped[row["method"]].append(float(row["reward"]))

    plt.figure(figsize=(8.5, 5), dpi=150)
    for method, rewards in grouped.items():
        x = np.arange(1, len(rewards) + 1)
        plt.plot(
            x,
            smooth(rewards),
            label=method,
            color=METHOD_COLORS.get(method),
            linewidth=2,
        )
    plt.xlabel("Environment Steps")
    plt.ylabel("Reward")
    plt.title("Reward Convergence")
    plt.grid(True, linestyle=":", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "reward_convergence.png")
    plt.close()


def plot_success_and_safety(summary, out_dir):
    methods = list(METHOD_COLORS.keys())
    success = []
    violations = []
    for method in methods:
        rows = [row for row in summary if row["method"] == method]
        success.append(np.mean([1.0 if as_bool(row["success"]) else 0.0 for row in rows]) if rows else 0.0)
        violations.append(np.mean([float(row["violation_rate"]) for row in rows]) if rows else 0.0)

    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)

    axes[0].bar(x, np.asarray(success) * 100, color=[METHOD_COLORS[m] for m in methods])
    axes[0].set_xticks(x, methods, rotation=20, ha="right")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Task Success Rate (%)")
    axes[0].set_title("Success Rate")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.35)

    axes[1].bar(x, np.asarray(violations) * 100, color=[METHOD_COLORS[m] for m in methods])
    axes[1].set_xticks(x, methods, rotation=20, ha="right")
    axes[1].set_ylabel("Violation Rate (%)")
    axes[1].set_title("Physical Safety")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.35)

    plt.tight_layout()
    plt.savefig(out_dir / "success_safety.png")
    plt.close()


def plot_trajectory(trajectories, out_dir, config, method="Ours"):
    selected = [row for row in trajectories if row["method"] == method]
    if not selected:
        selected = trajectories

    plt.figure(figsize=(6.5, 6), dpi=150)
    ax = plt.gca()
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_aspect("equal", adjustable="box")
    ax.add_patch(Circle((10, 10), 1.0, color="#666666", alpha=0.25, label="Obstacle"))
    tasks = config.get("tasks", [])
    if tasks:
        ax.scatter(
            [task["target"][0] for task in tasks],
            [task["target"][1] for task in tasks],
            marker="*",
            s=180,
            color=["#9467bd", "#8c564b", "#17becf", "#bcbd22", "#e377c2"][:len(tasks)],
            label="Targets",
        )

    line_styles = ["-", "--", ":"]
    for task in selected:
        points = task["points"]
        if not points:
            continue
        agent_count = len(points[0])
        for agent_idx in range(agent_count):
            xy = np.asarray([step[agent_idx] for step in points], dtype=float)
            ax.plot(
                xy[:, 0],
                xy[:, 1],
                line_styles[agent_idx % len(line_styles)],
                linewidth=1.8,
                alpha=0.8,
                label=f"Task {task['task_id']} Agent {agent_idx}",
            )
            ax.scatter(xy[-1, 0], xy[-1, 1], s=22)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"Warehouse Trajectories ({method})")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "warehouse_trajectory.png")
    plt.close()


def plot_dag(out_dir, config):
    plt.figure(figsize=(7, 3), dpi=150)
    ax = plt.gca()
    ax.axis("off")
    tasks = config.get("tasks", [])
    count = max(len(tasks), 1)
    nodes = []
    for index, task in enumerate(tasks):
        x = (index + 1) / (count + 1)
        nodes.append((x, 0.55, f"Task {task['id']}\n{task.get('desc', task.get('type', 'Task'))}"))
    for x, y, label in nodes:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f2f2f2", "edgecolor": "#333333"},
        )
    for left, right in zip(nodes, nodes[1:]):
        ax.annotate("", xy=(right[0] - 0.06, 0.55), xytext=(left[0] + 0.06, 0.55), arrowprops={"arrowstyle": "->", "lw": 2})
    ax.text(0.5, 0.22, "Temporal dependency between DAG subtasks", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "task_dag.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/default")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    results_dir = Path(args.results)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = read_csv(results_dir / "summary.csv")
    history = read_csv(results_dir / "history.csv")
    trajectories = json.loads((results_dir / "trajectories.json").read_text(encoding="utf-8"))
    config_path = results_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {"tasks": []}

    plot_reward_curves(history, out_dir)
    plot_success_and_safety(summary, out_dir)
    plot_trajectory(trajectories, out_dir, config)
    plot_dag(out_dir, config)

    print(f"Saved figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
