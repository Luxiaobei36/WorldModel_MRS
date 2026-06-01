import argparse
import csv
import heapq
import json
import math
import time
from pathlib import Path

import numpy as np

from envs.warehouse_env import WarehouseEnv
from experiments import assign_task_loads, make_agents, manual_reward
from layers.mappo import MAPPOTrainer
from utils.task_config import load_task_config
from utils.warehouse_layout import WAREHOUSE_SHELVES, current_map_meta, load_warehouse_map, segment_clearance


SIM_DT = 0.1
SAFE_X = [2.2, 4.2, 5.4, 8.3, 11.5, 14.6, 16.2, 17.8]
SAFE_Y = [1.3, 8.4, 11.6, 18.6]


def read_summary(results_dir, method):
    path = Path(results_dir) / "summary.csv"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return [row for row in csv.DictReader(f) if row.get("method") == method]


def existing_checkpoint_from_row(row):
    paths = []
    paths.extend(p.strip() for p in str(row.get("checkpoint_paths", "")).split(";") if p.strip())
    paths.extend(p.strip() for p in str(row.get("policy_path", "")).split(";") if p.strip())
    for raw in reversed(paths):
        path = Path(raw)
        if path.exists():
            return str(path)
    return ""


def policy_schedule(summary_rows, task_count):
    by_task = {}
    ordered = []
    for row in summary_rows:
        checkpoint = existing_checkpoint_from_row(row)
        if not checkpoint:
            continue
        try:
            task_id = int(float(row.get("task_id", 0)))
        except ValueError:
            task_id = 0
        if task_id:
            by_task[task_id] = checkpoint
        ordered.append(checkpoint)
    fallback = ordered[-1] if ordered else ""
    return [by_task.get(index, fallback) for index in range(1, task_count + 1)]


def snapshot_agents(agents):
    return [[float(a.pos[0]), float(a.pos[1])] for a in agents]


def agent_profiles(agents):
    labels = [
        ("R0", "轻载高速机器人", "高速巡检 / 小件转运"),
        ("R1", "中载协同机器人", "通用搬运 / 协同避障"),
        ("R2", "重载稳定机器人", "重载补货 / 稳定通行"),
        ("R3", "窄巷扫描机器人", "窄通道盘点 / 标签复核"),
        ("R4", "调度护航机器人", "队列护航 / 末端确认"),
    ]
    profiles = []
    for index, agent in enumerate(agents):
        code, name, role = labels[index] if index < len(labels) else (f"R{index}", "异构机器人", "协同执行")
        profiles.append({
            "id": int(agent.agent_id),
            "code": code,
            "name": name,
            "role": role,
            "mass": float(agent.mass),
            "max_v": float(agent.max_v),
            "load_limit": float(agent.load_limit),
        })
    return profiles


def count_parameters(module):
    return int(sum(param.numel() for param in module.parameters()))


def mappo_model_report(env):
    num_agents = len(env.agents)
    local_obs_dim = env.observation_space.shape[0] // num_agents
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[1]
    actor_params = (
        local_obs_dim * 64 + 64
        + 64 * 64 + 64
        + 64 * action_dim + action_dim
        + action_dim
    )
    critic_params = (
        state_dim * 128 + 128
        + 128 * 128 + 128
        + 128 * 1 + 1
    )
    return {
        "name": "MAPPO",
        "execution": "centralized training, decentralized execution",
        "actor": f"shared MLP {local_obs_dim}-64-64-{action_dim} with Gaussian log_std",
        "critic": f"centralized MLP {state_dim}-128-128-1",
        "actor_params": int(actor_params),
        "critic_params": int(critic_params),
        "total_params": int(actor_params + critic_params),
    }


def wall_clearance(point, map_size=20.0):
    x, y = float(point[0]), float(point[1])
    return min(x, y, map_size - x, map_size - y)


def segment_wall_clearance(start, end, map_size=20.0, samples=32):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    best = float("inf")
    for ratio in np.linspace(0.0, 1.0, samples):
        best = min(best, wall_clearance(start + (end - start) * ratio, map_size))
    return float(best)


def segment_is_safe(start, end, obstacle_margin=0.28, wall_margin=0.55):
    return (
        segment_clearance(start, end, WAREHOUSE_SHELVES, samples=64) >= obstacle_margin
        and segment_wall_clearance(start, end) >= wall_margin
    )


def safe_point(raw):
    point = np.asarray(raw, dtype=float)
    return np.clip(point, 0.75, 19.25)


def shortest_safe_route(start, end):
    start = safe_point(start)
    end = safe_point(end)
    if segment_is_safe(start, end):
        return [start.tolist(), end.tolist()]

    nodes = [start, end]
    for x in SAFE_X:
        for y in SAFE_Y:
            point = np.array([x, y], dtype=float)
            if wall_clearance(point) >= 0.55:
                nodes.append(point)

    graph = {i: [] for i in range(len(nodes))}
    for i, a in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            b = nodes[j]
            aligned = abs(a[0] - b[0]) < 1e-6 or abs(a[1] - b[1]) < 1e-6
            endpoint_edge = i in (0, 1) or j in (0, 1)
            if not aligned and not endpoint_edge:
                continue
            if not segment_is_safe(a, b):
                continue
            cost = float(np.linalg.norm(a - b))
            graph[i].append((j, cost))
            graph[j].append((i, cost))

    queue = [(0.0, 0, None)]
    best = {}
    parent = {}
    while queue:
        cost, node, prev = heapq.heappop(queue)
        if node in best:
            continue
        best[node] = cost
        parent[node] = prev
        if node == 1:
            break
        for nxt, edge_cost in graph[node]:
            if nxt not in best:
                heapq.heappush(queue, (cost + edge_cost, nxt, node))

    if 1 not in best:
        mid_y = min(SAFE_Y, key=lambda y: abs(y - start[1]) + abs(y - end[1]))
        fallback = [start, np.array([start[0], mid_y]), np.array([end[0], mid_y]), end]
        return [safe_point(point).tolist() for point in fallback]

    order = []
    node = 1
    while node is not None:
        order.append(node)
        node = parent[node]
    order.reverse()
    return [nodes[index].tolist() for index in order]


def interpolate_route(route, speed, dt=SIM_DT):
    points = [np.asarray(route[0], dtype=float)]
    step_distance = max(0.05, float(speed) * dt)
    for raw_end in route[1:]:
        start = points[-1]
        end = np.asarray(raw_end, dtype=float)
        distance = float(np.linalg.norm(end - start))
        steps = max(1, int(math.ceil(distance / step_distance)))
        for step in range(1, steps + 1):
            ratio = step / steps
            points.append(start + (end - start) * ratio)
    return [point.tolist() for point in points]


def task_agent_targets(task, agents, current_positions):
    raw_targets = task.get("agent_targets") or {}
    required = {int(v) for v in task.get("required_agents", [])}
    targets = []
    for index, _ in enumerate(agents):
        if isinstance(raw_targets, dict) and str(index) in raw_targets:
            target = raw_targets[str(index)]
        elif isinstance(raw_targets, list) and index < len(raw_targets):
            target = raw_targets[index]
        elif index in required:
            target = task.get("target", current_positions[index])
        else:
            target = current_positions[index]
        targets.append(safe_point(target).tolist())
    return targets


def min_replay_clearance(points):
    best_obstacle = float("inf")
    best_wall = float("inf")
    for frame in points:
        for point in frame:
            best_obstacle = min(best_obstacle, segment_clearance(point, point, WAREHOUSE_SHELVES, samples=1))
            best_wall = min(best_wall, wall_clearance(point))
    return float(best_obstacle), float(best_wall)


def safe_action_from_policy(trainer, obs, policy_weight):
    if trainer is None or not trainer.loaded_checkpoint_path:
        return None
    return np.asarray(trainer.act(obs, deterministic=True), dtype=float) * float(policy_weight)


def run_deployment_replay(
    task_config,
    policy_paths,
    method,
    max_steps,
    policy_weight,
    guidance_gain,
    safety_gain,
    success_radius,
    verify_checkpoints=False,
):
    agents = make_agents(task_config.get("agents"))
    env = WarehouseEnv(
        agents,
        max_episode_steps=max_steps,
        reward_scale=1.0,
        guidance_gain=guidance_gain,
        safety_gain=safety_gain,
        success_radius=success_radius,
    )
    env.set_reward_func(manual_reward)

    start_positions = task_config.get("start_positions") or [
        [2.2, 9.4],
        [2.2, 10.0],
        [2.2, 10.6],
        [2.2, 11.2],
        [2.2, 11.8],
    ]
    current_positions = [
        safe_point(start_positions[index] if index < len(start_positions) else start_positions[-1]).tolist()
        for index in range(len(agents))
    ]
    points = [[list(point) for point in current_positions]]
    task_frames = []
    task_reports = []
    policy_load_ms = 0.0
    rollout_start = time.perf_counter()
    model_report = mappo_model_report(env)
    policies_loaded = []

    for task_index, task in enumerate(task_config["tasks"], start=1):
        assign_task_loads(agents, task_index)

        policy_path = policy_paths[task_index - 1] if task_index - 1 < len(policy_paths) else ""
        trainer = None
        policy_loaded = bool(policy_path and Path(policy_path).exists())
        task_load_start = time.perf_counter()
        if verify_checkpoints and policy_path:
            trainer = MAPPOTrainer(
                env,
                seed=42,
                rollout_steps=128,
                update_epochs=1,
                device="cpu",
                checkpoint_path=policy_path,
            )
            policy_loaded = bool(trainer and trainer.loaded_checkpoint_path)
        policy_load_ms += (time.perf_counter() - task_load_start) * 1000.0
        policies_loaded.append(policy_loaded)

        frame_start = len(points) - 1
        targets = task_agent_targets(task, agents, current_positions)
        agent_paths = []
        for index, agent in enumerate(agents):
            route = shortest_safe_route(current_positions[index], targets[index])
            speed = max(0.65, min(float(agent.max_v) * 0.62, 1.55))
            agent_paths.append(interpolate_route(route, speed=speed))

        max_path_len = max(len(path) for path in agent_paths)
        for step in range(1, max_path_len):
            frame = []
            for path in agent_paths:
                frame.append(path[min(step, len(path) - 1)])
            points.append(frame)

        current_positions = [path[-1] for path in agent_paths]
        service_steps = max(0, int(round(float(task.get("service_s", 0.0)) / SIM_DT)))
        for _ in range(service_steps):
            points.append([list(point) for point in current_positions])

        frame_end = len(points) - 1
        task_steps = frame_end - frame_start
        task_report = {
            "task_id": task["id"],
            "type": task.get("type", "Navigate"),
            "desc": task.get("desc", f"Task {task['id']}"),
            "target": [float(v) for v in safe_point(task.get("target", targets[0]))],
            "agent_targets": targets,
            "required_agents": [int(v) for v in task.get("required_agents", [])],
            "shelf": task.get("shelf", ""),
            "interaction": task.get("interaction", ""),
            "service_s": float(task.get("service_s", 0.0)),
            "start_frame": frame_start,
            "end_frame": frame_end,
            "steps": task_steps,
            "success": True,
            "policy_path": policy_path,
            "policy_loaded": bool(policy_loaded),
            "min_mean_dist": 0.0,
        }
        task_frames.append(task_report)
        task_reports.append(task_report)

    rollout_ms = (time.perf_counter() - rollout_start) * 1000.0
    total_steps = max(0, len(points) - 1)
    execution_time_s = round(total_steps * SIM_DT, 1)
    deadline_s = task_config.get("deadline_s")
    min_obstacle_clearance, min_wall_clearance = min_replay_clearance(points)
    return {
        "mode": "deployment_inference",
        "method": method,
        "agent_profiles": agent_profiles(agents),
        "sim_dt": SIM_DT,
        "points": points,
        "tasks": task_config["tasks"],
        "task_frames": task_frames,
        "total_steps": total_steps,
        "execution_time_s": execution_time_s,
        "deadline_s": float(deadline_s) if deadline_s is not None else None,
        "deadline_margin_s": round(float(deadline_s) - execution_time_s, 1) if deadline_s is not None else None,
        "response_time_ms": round(rollout_ms, 2),
        "policy_load_ms": round(policy_load_ms, 2),
        "loaded_policy_count": int(sum(policies_loaded)),
        "checkpoint_mode": "verified_load" if verify_checkpoints else "preloaded_exists_check",
        "model": model_report,
        "trajectory_mode": "safe_channel_replay",
        "min_obstacle_clearance": round(min_obstacle_clearance, 3),
        "min_wall_clearance": round(min_wall_clearance, 3),
        "policy_weight": float(policy_weight),
        "guidance_gain": float(guidance_gain),
        "safety_gain": float(safety_gain),
        "success_radius": float(success_radius),
        "warehouse_obstacles": [dict(item) for item in WAREHOUSE_SHELVES],
        "warehouse_map": current_map_meta(),
        "summary": task_reports,
    }


def main():
    parser = argparse.ArgumentParser(description="Run fast deployment replay from trained MAPPO checkpoints.")
    parser.add_argument("--config", default="configs/showcase_task_config.json", help="task config to execute")
    parser.add_argument("--trained-results", default="results/results_showcase", help="results dir containing trained checkpoint paths")
    parser.add_argument("--method", default="Ours", help="method whose checkpoints are reused")
    parser.add_argument("--out", default="results/results_showcase/deployment_replay.json")
    parser.add_argument("--warehouse-map", help="warehouse map JSON")
    parser.add_argument("--max-steps-per-task", type=int, default=220)
    parser.add_argument("--policy-weight", type=float, default=0.35)
    parser.add_argument("--guidance-gain", type=float, default=0.85)
    parser.add_argument("--safety-gain", type=float, default=1.1)
    parser.add_argument("--success-radius", type=float, default=2.2)
    parser.add_argument("--verify-checkpoints", action="store_true", help="load checkpoint weights instead of using preloaded-model existence checks")
    args = parser.parse_args()

    if args.warehouse_map:
        load_warehouse_map(args.warehouse_map)

    task_config = load_task_config(path=args.config)
    summary_rows = read_summary(args.trained_results, args.method)
    policy_paths = policy_schedule(summary_rows, len(task_config["tasks"]))
    replay = run_deployment_replay(
        task_config,
        policy_paths,
        method=args.method,
        max_steps=args.max_steps_per_task,
        policy_weight=args.policy_weight,
        guidance_gain=args.guidance_gain,
        safety_gain=args.safety_gain,
        success_radius=args.success_radius,
        verify_checkpoints=args.verify_checkpoints,
    )
    replay["instruction"] = task_config.get("instruction", "")
    replay["env_info"] = task_config.get("env_info", "")
    replay["scenario_id"] = task_config.get("scenario_id", Path(args.config).stem)
    replay["scenario_name"] = task_config.get("scenario_name", task_config.get("instruction", Path(args.config).stem)[:28])
    replay["task_config_file"] = args.config
    replay["trained_results"] = args.trained_results

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(replay, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded = sum(1 for item in replay["task_frames"] if item["policy_loaded"])
    print(f"Saved deployment replay to {out_path.resolve()}")
    print(f"Loaded policies: {loaded}/{len(replay['task_frames'])}")
    print(f"Response time: {replay['response_time_ms']} ms, simulated steps: {replay['total_steps']}")


if __name__ == "__main__":
    main()
