import argparse
import os
import sys

import numpy as np

from agents.particle import HeteroParticle
from envs.warehouse_env import WarehouseEnv
from layers.alignment import AlignmentLayer
from layers.execution import ExecutionLayer, TrainingMonitor
from layers.semantic import SemanticPlanner
from utils.llm_api import LLMInterface
from utils.task_config import load_task_config
from utils.world_model import WorldModelChecker


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30000, help="training steps per subtask")
    parser.add_argument("--algorithm", choices=["mappo", "ppo"], default="mappo")
    parser.add_argument("--online", action="store_true", help="Use DeepSeek instead of local fallback")
    parser.add_argument("--instruction", help="natural-language task instruction")
    parser.add_argument("--env-info", help="environment description for the planner")
    parser.add_argument("--tasks-json", help="JSON array of task nodes")
    parser.add_argument("--config", help="JSON config file with instruction/env_info/tasks")
    parser.add_argument("--model-dir", default="models", help="directory for persistent world-model and policy checkpoints")
    parser.add_argument("--world-model-path", help="pretrained world-model checkpoint path")
    parser.add_argument("--allow-world-model-update", action="store_true", help="allow continual world-model updates after execution")
    parser.add_argument("--checkpoint-interval", type=int, default=5000, help="save policy slices every N training steps")
    args = parser.parse_args()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if args.online and not api_key:
        raise RuntimeError("Set DEEPSEEK_API_KEY before running with --online")

    task_config = load_task_config(
        path=args.config,
        instruction=args.instruction,
        env_info=args.env_info,
        tasks_json=args.tasks_json,
    )

    print("=== 异构多机器人长程任务调度系统启动 ===")

    agents = [
        HeteroParticle(agent_id=0, mass=1.0, max_v=5.0, load_limit=5.0),
        HeteroParticle(agent_id=1, mass=3.0, max_v=3.0, load_limit=12.0),
        HeteroParticle(agent_id=2, mass=5.0, max_v=2.0, load_limit=20.0),
    ]

    llm_api = LLMInterface(api_key=api_key, offline=not args.online)
    world_model_path = args.world_model_path or os.path.join(args.model_dir, "world_model.pt")
    world_model = WorldModelChecker(
        horizon=30,
        model_path=world_model_path,
        auto_train=False,
        allow_online_update=args.allow_world_model_update,
        require_pretrained=True,
    )
    env = WarehouseEnv(agents)
    monitor = TrainingMonitor(kappa_threshold=-0.01, gamma_max=0.75)
    executor = ExecutionLayer(
        env,
        monitor,
        train_steps=args.steps,
        algorithm=args.algorithm,
        policy_path=os.path.join(args.model_dir, "policies", f"main_{args.algorithm}.pt"),
        checkpoint_interval=args.checkpoint_interval,
    )

    planner = SemanticPlanner(llm_api)
    aligner = AlignmentLayer(llm_api, world_model, executor)

    user_instruction = task_config["instruction"]
    env_info = task_config["env_info"]
    print(f"\n[Step 1] 用户原始指令: {user_instruction}")

    if args.online:
        task_dag = planner.plan_task_dag(user_instruction, env_info)
    else:
        task_dag = task_config["tasks"]
        print(f"[语义感知层] 使用本地任务配置，包含 {len(task_dag)} 个子任务。")

    for task in task_dag:
        raw_target = task.get("target", [15.0, 15.0])
        if isinstance(raw_target, dict):
            x = raw_target.get("x", raw_target.get("X", 15.0))
            y = raw_target.get("y", raw_target.get("Y", 15.0))
            target_pos = np.array([float(x), float(y)])
        elif isinstance(raw_target, (list, tuple)):
            target_pos = np.array([float(raw_target[0]), float(raw_target[1])])
        else:
            target_pos = np.array([15.0, 15.0])

        env.targets = [target_pos for _ in agents]

        task_desc = task.get("desc", task.get("type", "未命名任务"))
        print(f"\n--- 正在处理子任务: {task_desc}，目标点 {target_pos} ---")

        agent_specs = [f"ID:{a.agent_id}, MaxV:{a.max_v}, LoadLimit:{a.load_limit}" for a in agents]
        success = aligner.process_task(task, agent_specs, env.targets)

        if success:
            print(f"子任务 {task_desc} 对齐并执行成功。")
        else:
            print(f"子任务 {task_desc} 最终执行失败。")

    print("\n=== 所有子任务处理完毕 ===")


if __name__ == "__main__":
    main()
