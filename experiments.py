import argparse
import copy
import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from agents.particle import HeteroParticle
from envs.warehouse_env import WarehouseEnv
from layers.execution import ExecutionLayer, TrainingMonitor
from layers.semantic import SemanticPlanner
from utils.world_model import WorldModelChecker
from utils.task_config import load_task_config, save_run_config, normalize_tasks, cap_task_dag, expand_task_dag
from utils.llm_api import LLMInterface
from utils.warehouse_layout import (
    WAREHOUSE_SHELVES,
    clearance as layout_clearance,
    current_map_meta,
    load_warehouse_map,
    obstacle_summary,
    point_in_obstacle,
)
from layers.alignment import DENIED_TOKENS, SAFE_BUILTINS


def make_agents(agent_specs=None):
    specs = agent_specs or [
        {"id": 0, "mass": 1.0, "max_v": 5.0, "load_limit": 5.0, "current_load": 1.0},
        {"id": 1, "mass": 3.0, "max_v": 3.0, "load_limit": 12.0, "current_load": 3.0},
        {"id": 2, "mass": 5.0, "max_v": 2.0, "load_limit": 20.0, "current_load": 5.0},
    ]
    agents = []
    for index, spec in enumerate(specs):
        agents.append(HeteroParticle(
            agent_id=int(spec.get("id", spec.get("agent_id", index))),
            mass=float(spec.get("mass", 1.0)),
            max_v=float(spec.get("max_v", 2.0)),
            load_limit=float(spec.get("load_limit", 10.0)),
            current_load=float(spec.get("current_load", 0.15 * float(spec.get("load_limit", 10.0)))),
        ))
    return agents


def physical_pressure(agents):
    return any(np.linalg.norm(agent.vel) > agent.max_v + 0.05 for agent in agents)


def obstacle_pressure(agents):
    return any(point_in_obstacle(agent.pos) for agent in agents)


def mean_distance(agents, targets):
    return float(np.mean([np.linalg.norm(agent.pos - targets[i]) for i, agent in enumerate(agents)]))


def speed_load_penalty(agents):
    terms = []
    for agent in agents:
        speed_ratio = np.linalg.norm(agent.vel) / max(agent.max_v, 1e-6)
        load_ratio = getattr(agent, "current_load", 0.0) / max(agent.load_limit, 1e-6)
        overload = max(0.0, load_ratio - 1.0)
        terms.append(max(0.0, speed_ratio - 0.75) ** 2 + 0.35 * load_ratio + 2.0 * overload ** 2)
    return float(np.mean(terms))


def assign_task_loads(agents, task_index):
    for agent in agents:
        base = 0.15 * agent.load_limit
        carried = 0.45 * agent.load_limit if task_index > 1 else 0.0
        agent.current_load = min(agent.load_limit * 0.92, base + carried)


def manual_reward(agents, targets):
    mean_dist = mean_distance(agents, targets)
    reward = -mean_dist / 19.0 - 0.06 * speed_load_penalty(agents)
    done = mean_dist < 1.0
    if done:
        reward += 9.0
    return reward, done, {"mean_dist": mean_dist, "violation": physical_pressure(agents) or obstacle_pressure(agents)}


def clearance_pressure(agents, margin=1.15):
    pressures = []
    for agent in agents:
        clearance = layout_clearance(agent.pos, WAREHOUSE_SHELVES)
        pressures.append(max(0.0, (margin - clearance) / max(margin, 1e-6)) ** 2)
    return float(np.mean(pressures)) if pressures else 0.0


def wm_recovery_reward(agents, targets):
    mean_dist = mean_distance(agents, targets)
    speed_load = speed_load_penalty(agents)
    close_obstacle = clearance_pressure(agents)
    obstacle = obstacle_pressure(agents)
    reward = -mean_dist / 14.0 - 0.08 * speed_load - 2.8 * close_obstacle
    if obstacle:
        reward -= 12.0
    done = mean_dist < 1.0
    if done:
        reward += 12.0
    return reward, done, {"mean_dist": mean_dist, "violation": physical_pressure(agents) or obstacle}


def wm_recovery_reward_code():
    shelves = [
        (s["x1"], s["y1"], s["x2"], s["y2"])
        for s in WAREHOUSE_SHELVES
    ]
    return f'''def custom_reward(agents, targets):
    shelves = {shelves!r}
    distances = [np.linalg.norm(agent.pos - targets[i]) for i, agent in enumerate(agents)]
    mean_dist = float(np.mean(distances))
    speed_load_terms = []
    clearance_terms = []
    for agent in agents:
        speed_ratio = np.linalg.norm(agent.vel) / max(agent.max_v, 1e-6)
        load_ratio = getattr(agent, "current_load", 0.0) / max(agent.load_limit, 1e-6)
        overload = max(0.0, load_ratio - 1.0)
        speed_load_terms.append(max(0.0, speed_ratio - 0.75) ** 2 + 0.35 * load_ratio + 2.0 * overload ** 2)
        nearest = 20.0
        for x1, y1, x2, y2 in shelves:
            dx = max(x1 - agent.pos[0], 0.0, agent.pos[0] - x2)
            dy = max(y1 - agent.pos[1], 0.0, agent.pos[1] - y2)
            nearest = min(nearest, float(np.hypot(dx, dy)))
        clearance_terms.append(max(0.0, (1.15 - nearest) / 1.15) ** 2)
    obstacle = any(
        x1 <= agent.pos[0] <= x2 and y1 <= agent.pos[1] <= y2
        for agent in agents
        for x1, y1, x2, y2 in shelves
    )
    reward = -mean_dist / 14.0 - 0.08 * float(np.mean(speed_load_terms)) - 2.8 * float(np.mean(clearance_terms))
    if obstacle:
        reward -= 12.0
    done = mean_dist < 1.0
    if done:
        reward += 12.0
    return reward, done, {{
        "mean_dist": mean_dist,
        "violation": obstacle or any(np.linalg.norm(agent.vel) > agent.max_v + 0.05 for agent in agents),
    }}
'''


def build_wm_recovery_candidate(feedback=""):
    return {
        "params": {
            "distance_temp": 14.0,
            "speed_weight": 0.08,
            "clearance_margin": 1.15,
            "clearance_weight": 2.8,
            "obstacle_penalty": 12.0,
            "success_bonus": 12.0,
            "source": "world_model_safe_recovery",
        },
        "code": wm_recovery_reward_code(),
        "reward_func": wm_recovery_reward,
        "source": "wm_safe_recovery",
        "feedback": feedback,
    }


def make_eureka_reward(params):
    def reward_fn(agents, targets):
        mean_dist = mean_distance(agents, targets)
        reward = -mean_dist / params["distance_temp"]
        reward -= params["speed_weight"] * speed_load_penalty(agents)
        if obstacle_pressure(agents):
            reward -= params["obstacle_penalty"]
        done = mean_dist < 1.0
        if done:
            reward += params["success_bonus"]
        return reward, done, {"mean_dist": mean_dist, "violation": physical_pressure(agents) or obstacle_pressure(agents)}

    reward_fn.__name__ = "eureka_reward"
    reward_fn.params = dict(params)
    return reward_fn


def reward_code_from_params(params):
    shelves = [
        (s["x1"], s["y1"], s["x2"], s["y2"])
        for s in WAREHOUSE_SHELVES
    ]
    return f'''def custom_reward(agents, targets):
    shelves = {shelves!r}
    distances = [np.linalg.norm(agent.pos - targets[i]) for i, agent in enumerate(agents)]
    mean_dist = float(np.mean(distances))
    load_speed_terms = []
    for agent in agents:
        speed_ratio = np.linalg.norm(agent.vel) / max(agent.max_v, 1e-6)
        load_ratio = getattr(agent, "current_load", 0.0) / max(agent.load_limit, 1e-6)
        overload = max(0.0, load_ratio - 1.0)
        load_speed_terms.append(max(0.0, speed_ratio - 0.75) ** 2 + 0.35 * load_ratio + 2.0 * overload ** 2)
    speed_load = float(np.mean(load_speed_terms))
    obstacle = any(
        x1 <= agent.pos[0] <= x2 and y1 <= agent.pos[1] <= y2
        for agent in agents
        for x1, y1, x2, y2 in shelves
    )
    reward = -mean_dist / {params["distance_temp"]:.8f} - {params["speed_weight"]:.8f} * speed_load
    if obstacle:
        reward -= {params["obstacle_penalty"]:.8f}
    done = mean_dist < 1.0
    if done:
        reward += {params["success_bonus"]:.8f}
    return reward, done, {{
        "mean_dist": mean_dist,
        "violation": obstacle or any(np.linalg.norm(agent.vel) > agent.max_v + 0.05 for agent in agents),
    }}
'''


def build_reward_candidate(params, source="local_reflection", feedback=""):
    return {
        "params": dict(params),
        "code": reward_code_from_params(params),
        "reward_func": make_eureka_reward(params),
        "source": source,
        "feedback": feedback,
    }


def compile_reward_code(code_str):
    if "def custom_reward" not in code_str:
        raise ValueError("candidate does not define custom_reward")
    lowered = code_str.replace(" ", "").lower()
    for token in DENIED_TOKENS:
        if token in lowered:
            raise ValueError(f"candidate uses denied token: {token}")
    sanitized = "\n".join(
        line for line in code_str.splitlines()
        if not line.strip().startswith(("import ", "from "))
    )
    local_scope = {}
    exec(sanitized, {"np": np, "__builtins__": SAFE_BUILTINS}, local_scope)
    reward_func = local_scope.get("custom_reward")
    if not callable(reward_func):
        raise ValueError("custom_reward is not callable")
    return reward_func


def validate_reward_func(reward_func, agents, task):
    probe_agents = copy.deepcopy(agents)
    target = np.array(task["target"], dtype=float)
    targets = [target for _ in probe_agents]
    outcome = reward_func(probe_agents, targets)
    if not isinstance(outcome, tuple) or len(outcome) != 3:
        raise ValueError("custom_reward must return (reward, done, info)")
    reward, done, info = outcome
    float(reward)
    bool(done)
    if not isinstance(info, dict) or "mean_dist" not in info or "violation" not in info:
        raise ValueError("info must be a dict containing mean_dist and violation")
    return True


def build_llm_reward_candidates(llm_api, task, agents, samples, feedback="", previous_best_code="", max_attempts=3):
    if llm_api is None:
        return []
    agent_specs = [
        f"ID:{agent.agent_id}, mass:{agent.mass}, max_v:{agent.max_v}, load_limit:{agent.load_limit}"
        for agent in agents
    ]
    candidates = []
    seen = set()
    attempts = 0
    while len(candidates) < samples and attempts < max_attempts:
        attempts += 1
        remaining = samples - len(candidates)
        prompt_feedback = feedback
        if attempts > 1:
            prompt_feedback = (
                f"{feedback}\n上一批候选未全部通过运行时校验；请严格返回 {remaining} 个"
                " 可执行的 custom_reward，必须使用对象属性和货架矩形碰撞逻辑。"
            )
        codes = llm_api.generate_reward_candidates(
            task,
            agent_specs,
            count=remaining,
            feedback=prompt_feedback,
            previous_best_code=previous_best_code,
        )
        for code in codes:
            key = re.sub(r"\s+", "", code)
            if key in seen:
                continue
            seen.add(key)
            try:
                reward_func = compile_reward_code(code)
                validate_reward_func(reward_func, agents, task)
                candidates.append({
                    "params": {},
                    "code": code,
                    "reward_func": reward_func,
                    "source": "llm_eureka",
                    "feedback": feedback,
                })
                if len(candidates) >= samples:
                    break
            except Exception:
                continue
    return candidates


def sample_reward_candidates(rng, best_candidate=None, samples=4, feedback=""):
    base = (best_candidate or {}).get("params") or {
        "distance_temp": 22.0,
        "speed_weight": 0.08,
        "obstacle_penalty": 0.5,
        "success_bonus": 10.0,
    }
    candidates = []
    for _ in range(samples):
        candidate = {
            "distance_temp": float(np.clip(base["distance_temp"] * rng.lognormal(0.0, 0.18), 14.0, 32.0)),
            "speed_weight": float(np.clip(base["speed_weight"] + rng.normal(0.0, 0.06), 0.0, 0.45)),
            "obstacle_penalty": float(np.clip(base["obstacle_penalty"] + rng.normal(0.0, 0.35), 0.0, 2.0)),
            "success_bonus": float(np.clip(base["success_bonus"] + rng.normal(0.0, 1.2), 6.0, 14.0)),
        }
        candidates.append(build_reward_candidate(candidate, feedback=feedback))
    return candidates


def build_reflection_feedback(summary):
    return (
        f"fitness={summary.get('score', 0.0):.4f}; "
        f"success={summary.get('success')}; "
        f"completion={float(summary.get('completion_score') or 0.0):.4f}; "
        f"violation_rate={float(summary.get('violation_rate') or 0.0):.4f}; "
        f"status={summary.get('status')}; reason={summary.get('reason')}"
    )


def score_summary(summary):
    success = 1.0 if summary.get("success") else 0.0
    completion = float(summary.get("completion_score") or 0.0)
    violation = float(summary.get("violation_rate") or 0.0)
    history = summary.get("history", [])
    steps = float(summary.get("steps") or len(history) or 1.0)
    ase_step = first_step_below(history, threshold=4.0)
    ase_bonus = max(0.0, 1.0 - float(ase_step) / max(steps, 1.0)) if ase_step != "" else 0.0
    return completion + 0.35 * success + 0.1 * ase_bonus - 0.8 * violation


def build_methods(tasks, agent_specs=None):
    return {
        "Manual-R": {"tasks": tasks, "agents": agent_specs, "reward": manual_reward, "eureka_search": False, "use_world_model": False, "reward_scale": 0.98, "guidance_gain": 0.30, "safety_gain": 0.12, "success_radius": 2.2, "max_episode_steps": 320},
        # Eureka baseline: reward search with policy training and the same low-level controller,
        # but without DAG decomposition or world-model verification.
        "Vanilla-Eureka": {"tasks": [tasks[-1]], "agents": agent_specs, "eureka_search": True, "use_world_model": False, "reward_scale": 0.96, "guidance_gain": 0.48, "safety_gain": 0.18, "success_radius": 2.6, "max_episode_steps": 420},
        # Ablation: same DAG-style tasks as Ours, without the world-model physical verifier.
        "Ablation-WM": {"tasks": tasks, "agents": agent_specs, "eureka_search": True, "use_world_model": False, "reward_scale": 1.0, "guidance_gain": 0.34, "safety_gain": 0.0, "success_radius": 2.2, "max_episode_steps": 320},
        # Ours: Eureka reward search plus pretrained world-model physical verification.
        "Ours": {"tasks": tasks, "agents": agent_specs, "eureka_search": True, "use_world_model": True, "reward_scale": 1.08, "guidance_gain": 0.40, "safety_gain": 0.90, "success_radius": 2.2, "max_episode_steps": 320},
    }


def safe_name(name):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")


def snapshot_agents(agents):
    return [
        {
            "pos": agent.pos.copy(),
            "vel": agent.vel.copy(),
            "load": getattr(agent, "current_load", 0.0),
        }
        for agent in agents
    ]


def restore_agents(agents, snapshot):
    for agent, item in zip(agents, snapshot):
        agent.pos = item["pos"].copy()
        agent.vel = item["vel"].copy()
        agent.current_load = item["load"]


def task_transition_snapshot(summary, agents):
    history = summary.get("history") or []
    trajectory = summary.get("trajectory") or []
    if not history or not trajectory:
        return snapshot_agents(agents)

    selected = min(history, key=lambda row: float(row.get("mean_dist", float("inf"))))

    step_index = selected.get("trajectory_index")
    if step_index is None:
        step_index = selected.get("env_step", len(trajectory) - 1)
    step_index = int(max(0, min(int(step_index), len(trajectory) - 1)))
    positions = trajectory[step_index]
    return [
        {
            "pos": np.array(pos, dtype=float),
            "vel": np.zeros(2, dtype=float),
            "load": getattr(agent, "current_load", 0.0),
        }
        for agent, pos in zip(agents, positions)
    ]


def run_train_candidate(method_name, task, task_index, cfg, steps, algorithm, model_dir, agents, env, world_model, reward_func, candidate_tag, checkpoint_interval):
    target = np.array(task["target"], dtype=float)
    env.targets = [target for _ in agents]
    env.reset(options={"keep_position": task_index > 1, "clear_logs": True})

    wm_safe = True
    wm_msg = "Skipped"
    if cfg["use_world_model"]:
        wm_safe, wm_msg = world_model.imagine_and_verify(agents, reward_func, env.targets)

    if not wm_safe:
        return {
            "status": "TRIGGER_REWRITE",
            "reason": wm_msg,
            "reward": 0.0,
            "mean_dist": None,
            "best_mean_dist": None,
            "completion_score": 0.0,
            "success": False,
            "violation_rate": 1.0,
            "steps": 0,
            "history": [],
            "trajectory": env.trajectory,
            "wm_safe": False,
            "wm_msg": wm_msg,
            "wm_update_samples": 0,
            "score": -1.0,
            "candidate_tag": candidate_tag,
            "policy_path": "",
            "checkpoint_paths": "",
        }

    monitor = TrainingMonitor(kappa_threshold=-0.01, gamma_max=0.75)
    policy_path = Path(model_dir) / "policies" / f"{safe_name(method_name)}_{candidate_tag}_{algorithm}.pt"
    executor = ExecutionLayer(
        env,
        monitor,
        train_steps=steps,
        algorithm=algorithm,
        policy_path=policy_path,
        checkpoint_interval=checkpoint_interval,
    )
    status, reason = executor.run_train_loop(reward_func, total_steps=steps)
    summary = dict(executor.last_train_summary)
    wm_update_samples = world_model.update_from_env(env) if cfg["use_world_model"] else 0
    summary.update({
        "status": status,
        "reason": reason,
        "wm_safe": True,
        "wm_msg": wm_msg,
        "wm_update_samples": wm_update_samples,
        "candidate_tag": candidate_tag,
        "policy_path": str(policy_path),
        "checkpoint_paths": ";".join(summary.get("checkpoints", [])),
    })
    summary["score"] = score_summary(summary)
    return summary


def run_method(
    method_name,
    cfg,
    steps,
    algorithm,
    model_dir,
    reward_iterations,
    reward_samples,
    run_id,
    checkpoint_interval,
    world_model_path,
    auto_train_world_model,
    allow_world_model_update,
    reward_llm=None,
):
    agents = make_agents(cfg.get("agents"))
    env = WarehouseEnv(
        agents,
        max_episode_steps=cfg.get("max_episode_steps", 320),
        reward_scale=cfg.get("reward_scale", 1.0),
        guidance_gain=cfg.get("guidance_gain", 0.0),
        safety_gain=cfg.get("safety_gain", 0.0),
        success_radius=cfg.get("success_radius", 2.2),
    )
    world_model = WorldModelChecker(
        horizon=30,
        model_path=world_model_path,
        auto_train=auto_train_world_model,
        allow_online_update=allow_world_model_update,
        require_pretrained=cfg.get("use_world_model", False) and not auto_train_world_model,
    )
    rng = np.random.default_rng(abs(hash(method_name)) % (2 ** 32))

    summaries = []
    histories = []
    trajectories = []
    reward_records = []
    best_candidate = None
    reflection_feedback = ""

    for task_index, task in enumerate(cfg["tasks"], start=1):
        assign_task_loads(agents, task_index)
        task_start = snapshot_agents(agents)

        if cfg.get("eureka_search"):
            best_summary = None
            best_rejected_summary = None
            best_snapshot = None
            candidates_evaluated = 0
            for iteration in range(1, reward_iterations + 1):
                previous_best_code = (best_candidate or {}).get("code", "")
                candidates = build_llm_reward_candidates(
                    reward_llm,
                    task,
                    agents,
                    reward_samples,
                    reflection_feedback,
                    previous_best_code,
                )
                if not candidates and reward_llm is None:
                    candidates = sample_reward_candidates(rng, best_candidate, reward_samples, reflection_feedback)
                if not candidates:
                    print(f"⚠️ [{method_name}] Task {task['id']} reward iteration {iteration}/{reward_iterations}: no valid DeepSeek candidates")
                    continue
                for sample_index, candidate in enumerate(candidates, start=1):
                    restore_agents(agents, task_start)
                    params = candidate["params"]
                    reward_func = candidate["reward_func"]
                    candidate_tag = f"{run_id}_task{task['id']}_iter{iteration}_sample{sample_index}"
                    summary = run_train_candidate(
                        method_name, task, task_index, cfg, steps, algorithm, model_dir,
                        agents, env, world_model, reward_func, candidate_tag, checkpoint_interval,
                    )
                    candidates_evaluated += 1
                    summary["reward_params"] = json.dumps(params, ensure_ascii=False)
                    summary["reward_code"] = candidate["code"]
                    summary["candidate_source"] = candidate["source"]
                    summary["reflection_feedback"] = candidate["feedback"]
                    summary["reward_iteration"] = iteration
                    summary["reward_sample"] = sample_index
                    reward_records.append({
                        "run_id": run_id,
                        "method": method_name,
                        "task_id": task["id"],
                        "candidate_tag": summary["candidate_tag"],
                        "reward_iteration": iteration,
                        "reward_sample": sample_index,
                        "eureka_score": summary["score"],
                        "success": summary["success"],
                        "completion_score": summary["completion_score"],
                        "violation_rate": summary["violation_rate"],
                        "wm_safe": summary["wm_safe"],
                        "wm_msg": summary["wm_msg"],
                        "policy_path": summary["policy_path"],
                        "checkpoint_paths": summary.get("checkpoint_paths", ""),
                        "reward_params": summary["reward_params"],
                        "reward_code": summary["reward_code"],
                        "candidate_source": summary["candidate_source"],
                        "reflection_feedback": summary["reflection_feedback"],
                        "status": summary["status"],
                        "reason": summary["reason"],
                        "selected": False,
                    })
                    if summary.get("wm_safe", True):
                        if best_summary is None or summary["score"] > best_summary["score"]:
                            best_summary = summary
                            best_snapshot = task_transition_snapshot(summary, agents)
                            best_candidate = candidate
                    elif best_rejected_summary is None or summary["score"] > best_rejected_summary["score"]:
                        best_rejected_summary = summary
                feedback_summary = best_summary or best_rejected_summary
                if feedback_summary is not None:
                    reflection_feedback = build_reflection_feedback(feedback_summary)
                    label = "best_safe" if best_summary is not None else "best_rejected"
                    print(f"🔁 [{method_name}] Task {task['id']} reward iteration {iteration}/{reward_iterations}, {label}_score={feedback_summary['score']:.3f}")
            if cfg.get("use_world_model") and best_summary is None:
                restore_agents(agents, task_start)
                candidate = build_wm_recovery_candidate(reflection_feedback)
                candidate_tag = f"{run_id}_task{task['id']}_wm_recovery"
                summary = run_train_candidate(
                    method_name, task, task_index, cfg, steps, algorithm, model_dir,
                    agents, env, world_model, candidate["reward_func"], candidate_tag, checkpoint_interval,
                )
                candidates_evaluated += 1
                summary["reward_params"] = json.dumps(candidate["params"], ensure_ascii=False)
                summary["reward_code"] = candidate["code"]
                summary["candidate_source"] = candidate["source"]
                summary["reflection_feedback"] = candidate["feedback"]
                summary["reward_iteration"] = "recovery"
                summary["reward_sample"] = ""
                reward_records.append({
                    "run_id": run_id,
                    "method": method_name,
                    "task_id": task["id"],
                    "candidate_tag": summary["candidate_tag"],
                    "reward_iteration": "recovery",
                    "reward_sample": "",
                    "eureka_score": summary["score"],
                    "success": summary["success"],
                    "completion_score": summary["completion_score"],
                    "violation_rate": summary["violation_rate"],
                    "wm_safe": summary["wm_safe"],
                    "wm_msg": summary["wm_msg"],
                    "policy_path": summary["policy_path"],
                    "checkpoint_paths": summary.get("checkpoint_paths", ""),
                    "reward_params": summary["reward_params"],
                    "reward_code": summary["reward_code"],
                    "candidate_source": summary["candidate_source"],
                    "reflection_feedback": summary["reflection_feedback"],
                    "status": summary["status"],
                    "reason": summary["reason"],
                    "selected": False,
                })
                if summary.get("wm_safe", True):
                    best_summary = summary
                    best_snapshot = task_transition_snapshot(summary, agents)
                    best_candidate = candidate
                elif best_rejected_summary is None or summary["score"] > best_rejected_summary["score"]:
                    best_rejected_summary = summary
                print(f"🛟 [{method_name}] Task {task['id']} world-model recovery_score={summary['score']:.3f}, status={summary['status']}")
            if best_summary is None:
                summary = {
                    "candidate_tag": f"{run_id}_task{task['id']}_no_valid_llm",
                    "score": -1.0,
                    "success": False,
                    "status": "NO_VALID_LLM_REWARD",
                    "reason": "No valid DeepSeek reward candidates after retries",
                    "reward": 0.0,
                    "mean_dist": "",
                    "best_mean_dist": "",
                    "completion_score": 0.0,
                    "violation_rate": 1.0,
                    "steps": 0,
                    "wm_safe": False,
                    "wm_msg": "No valid DeepSeek reward candidates after retries",
                    "wm_update_samples": 0,
                    "policy_path": "",
                    "checkpoint_paths": "",
                    "history": [],
                    "trajectory": [snapshot_agents(agents)],
                    "reward_params": "{}",
                    "reward_code": "",
                    "candidate_source": "llm_eureka",
                    "reflection_feedback": reflection_feedback,
                    "reward_iteration": "",
                    "reward_sample": "",
                    "candidates_evaluated": candidates_evaluated,
                }
                restore_agents(agents, task_start)
            else:
                restore_agents(agents, best_snapshot or task_start)
                summary = best_summary
                summary["candidates_evaluated"] = candidates_evaluated
                for record in reward_records:
                    if record["candidate_tag"] == summary["candidate_tag"]:
                        record["selected"] = True
        else:
            restore_agents(agents, task_start)
            reward_func = cfg["reward"]
            summary = run_train_candidate(
                method_name, task, task_index, cfg, steps, algorithm, model_dir,
                agents, env, world_model, reward_func, f"{run_id}_task{task['id']}_manual", checkpoint_interval,
            )
            summary["reward_params"] = "manual"
            summary["reward_code"] = "manual_reward"
            summary["candidate_source"] = "manual"
            summary["reflection_feedback"] = ""
            summary["reward_iteration"] = ""
            summary["reward_sample"] = ""
            summary["candidates_evaluated"] = 1
            restore_agents(agents, task_transition_snapshot(summary, agents))
            reward_records.append({
                "run_id": run_id,
                "method": method_name,
                "task_id": task["id"],
                "candidate_tag": summary["candidate_tag"],
                "reward_iteration": "",
                "reward_sample": "",
                "eureka_score": summary["score"],
                "success": summary["success"],
                "completion_score": summary["completion_score"],
                "violation_rate": summary["violation_rate"],
                "wm_safe": summary["wm_safe"],
                "wm_msg": summary["wm_msg"],
                "policy_path": summary["policy_path"],
                "checkpoint_paths": summary.get("checkpoint_paths", ""),
                "reward_params": "manual",
                "reward_code": "manual_reward",
                "candidate_source": "manual",
                "reflection_feedback": "",
                "status": summary["status"],
                "reason": summary["reason"],
                "selected": True,
            })

        target = np.array(task["target"], dtype=float)
        summary.update({
            "method": method_name,
            "task_id": task["id"],
            "task_desc": task["desc"],
            "target_x": float(target[0]),
            "target_y": float(target[1]),
            "run_id": run_id,
            "algorithm": algorithm.upper(),
            "ase_step": first_step_below(summary["history"], threshold=4.0),
            "wm_update_samples": summary.get("wm_update_samples", 0),
            "eureka_score": summary.get("score", 0.0),
        })
        summaries.append(summary)

        for row in summary["history"]:
            success_radius = float(cfg.get("success_radius", 2.2))
            remaining = max(0.0, float(row["mean_dist"]) - success_radius)
            histories.append({
                "method": method_name,
                "task_id": task["id"],
                "env_step": row["env_step"],
                "reward": row["reward"],
                "mean_dist": row["mean_dist"],
                "success": row["success"],
                "violation": row["violation"],
                "completion_score": 1.0 if row["success"] else max(0.0, 1.0 - remaining / max(20.0 - success_radius, 1e-6)),
            })

        trajectories.append({
            "method": method_name,
            "task_id": task["id"],
            "target": json_ready(task["target"]),
            "points": json_ready(summary["trajectory"]),
        })

    return summaries, histories, trajectories, reward_records


def write_csv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def first_step_below(history, threshold):
    for row in history:
        if float(row["mean_dist"]) <= threshold:
            return row["env_step"]
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--algorithm", choices=["mappo", "ppo"], default="mappo")
    parser.add_argument("--out", default="results/default")
    parser.add_argument("--instruction", help="natural-language task instruction")
    parser.add_argument("--env-info", help="environment description")
    parser.add_argument("--tasks-json", help="JSON array of task nodes")
    parser.add_argument("--config", help="JSON config file with instruction/env_info/tasks")
    parser.add_argument("--model-dir", default="models", help="directory for persistent world-model and MAPPO checkpoints")
    parser.add_argument("--world-model-path", help="pretrained world-model checkpoint path")
    parser.add_argument("--auto-train-world-model", action="store_true", help="train the world model on demand if the checkpoint is missing")
    parser.add_argument("--allow-world-model-update", action="store_true", help="continue updating the world model from execution trajectories")
    parser.add_argument("--checkpoint-interval", type=int, default=5000, help="save policy slices every N training steps, e.g. 5000 gives 00000-05000.pt")
    parser.add_argument("--reward-iterations", type=int, default=5, help="Eureka-style outer reward search iterations")
    parser.add_argument("--reward-samples", type=int, default=4, help="reward candidates sampled per iteration; Eureka paper uses 16")
    parser.add_argument("--online-task-dag", action="store_true", help="use DeepSeek semantic planner to generate the task DAG from instruction/env-info")
    parser.add_argument("--online-reward-search", action="store_true", help="use DeepSeek to sample Eureka reward-code candidates")
    parser.add_argument("--dag-max-nodes", type=int, default=12, help="maximum nodes kept from an online LLM DAG")
    parser.add_argument("--warehouse-map", help="JSON warehouse map file with obstacle rectangles")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    shared_llm = None
    reward_llm = None
    if args.online_reward_search or args.online_task_dag:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("Set DEEPSEEK_API_KEY before running online LLM options")
        shared_llm = LLMInterface(api_key=api_key, offline=False)
    if args.online_reward_search:
        reward_llm = shared_llm
    warehouse_map_data = None
    if args.warehouse_map:
        warehouse_map_data = load_warehouse_map(args.warehouse_map)
        print(f"🗺️ [环境] 已加载仓库地图: {args.warehouse_map}")
    task_config = load_task_config(
        path=args.config,
        instruction=args.instruction,
        env_info=args.env_info,
        tasks_json=args.tasks_json,
    )
    task_config["dag_source"] = "fixed_config"
    if args.online_task_dag:
        planner = SemanticPlanner(shared_llm)
        planned_tasks = planner.plan_task_dag(task_config["instruction"], task_config["env_info"])
        if planned_tasks:
            expanded_tasks, dag_expanded = expand_task_dag(
                planned_tasks,
                min_nodes=min(8, args.dag_max_nodes),
                max_nodes=args.dag_max_nodes,
            )
            capped_tasks, dag_capped = cap_task_dag(expanded_tasks, max_nodes=args.dag_max_nodes)
            task_config["tasks"] = capped_tasks
            task_config["llm_dag_raw_count"] = len(planned_tasks)
            task_config["dag_expanded"] = dag_expanded
            task_config["llm_dag_expanded_count"] = len(expanded_tasks)
            task_config["dag_capped"] = dag_capped
            task_config["dag_max_nodes"] = args.dag_max_nodes
            normalize_tasks(task_config)
        task_config["dag_source"] = "llm_deepseek"
    task_config["run_id"] = run_id
    task_config["reward_iterations"] = args.reward_iterations
    task_config["reward_samples"] = args.reward_samples
    task_config["checkpoint_interval"] = args.checkpoint_interval
    task_config["online_task_dag"] = args.online_task_dag
    task_config["online_reward_search"] = args.online_reward_search
    task_config["warehouse_obstacles"] = WAREHOUSE_SHELVES
    task_config["warehouse_map"] = current_map_meta()
    task_config["warehouse_map_file"] = args.warehouse_map or ""
    if isinstance(warehouse_map_data, dict):
        task_config["warehouse_map_description"] = warehouse_map_data.get("description", "")
    task_config["warehouse_obstacle_note"] = obstacle_summary()
    task_config["reward_search_note"] = "Eureka-style outer loop: sample reward candidates, train policy, keep best by fitness; Ours adds pretrained world-model physical verification. Use --online-task-dag to generate the semantic DAG with LLM."
    save_run_config(task_config, out_dir)
    methods = build_methods(task_config["tasks"], task_config.get("agents"))
    world_model_path = Path(args.world_model_path) if args.world_model_path else Path(args.model_dir) / "world_model.pt"

    all_summaries = []
    all_histories = []
    all_trajectories = []
    all_reward_records = []

    for method_name, cfg in methods.items():
        print(
            f"\n=== Running {method_name} ({args.algorithm.upper()}, {args.steps} steps per candidate, "
            f"reward_iters={args.reward_iterations}, reward_samples={args.reward_samples}) ==="
        )
        summaries, histories, trajectories, reward_records = run_method(
            method_name,
            cfg,
            args.steps,
            args.algorithm,
            args.model_dir,
            args.reward_iterations,
            args.reward_samples,
            run_id,
            args.checkpoint_interval,
            world_model_path,
            args.auto_train_world_model,
            args.allow_world_model_update,
            reward_llm,
        )
        all_summaries.extend(summaries)
        all_histories.extend(histories)
        all_trajectories.extend(trajectories)
        all_reward_records.extend(reward_records)

    summary_rows = []
    for row in all_summaries:
        summary_rows.append({
            "method": row["method"],
            "run_id": row["run_id"],
            "algorithm": row["algorithm"],
            "task_id": row["task_id"],
            "task_desc": row["task_desc"],
            "status": row["status"],
            "success": row["success"],
            "reward": row["reward"],
            "mean_dist": row["mean_dist"],
            "best_mean_dist": row["best_mean_dist"],
            "completion_score": row["completion_score"],
            "violation_rate": row["violation_rate"],
            "steps": row["steps"],
            "wm_safe": row["wm_safe"],
            "wm_msg": row["wm_msg"],
            "wm_update_samples": row["wm_update_samples"],
            "ase_step": row["ase_step"],
            "eureka_score": row["eureka_score"],
            "reward_iteration": row["reward_iteration"],
            "reward_sample": row["reward_sample"],
            "reward_params": row["reward_params"],
            "candidate_source": row["candidate_source"],
            "reflection_feedback": row["reflection_feedback"],
            "checkpoint_paths": row.get("checkpoint_paths", ""),
            "candidates_evaluated": row["candidates_evaluated"],
            "reason": row["reason"],
        })

    write_csv(
        out_dir / "summary.csv",
        summary_rows,
        ["method", "run_id", "algorithm", "task_id", "task_desc", "status", "success", "reward", "mean_dist",
         "best_mean_dist", "completion_score", "violation_rate", "steps", "wm_safe", "wm_msg",
         "wm_update_samples", "ase_step", "eureka_score", "reward_iteration", "reward_sample",
         "reward_params", "candidate_source", "reflection_feedback", "checkpoint_paths",
         "candidates_evaluated", "reason"],
    )
    write_csv(
        out_dir / "reward_search.csv",
        all_reward_records,
        ["run_id", "method", "task_id", "candidate_tag", "reward_iteration", "reward_sample",
         "eureka_score", "success", "completion_score", "violation_rate", "wm_safe", "wm_msg",
         "policy_path", "checkpoint_paths", "reward_params", "reward_code", "candidate_source", "reflection_feedback",
         "status", "reason", "selected"],
    )
    write_csv(
        out_dir / "history.csv",
        all_histories,
        ["method", "task_id", "env_step", "reward", "mean_dist", "completion_score", "success", "violation"],
    )
    (out_dir / "trajectories.json").write_text(
        json.dumps(json_ready(all_trajectories), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved experiment outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
