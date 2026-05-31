import numpy as np
from pathlib import Path
from layers.mappo import MAPPOTrainer


class TrainingMonitor:
    def __init__(self, kappa_threshold=-0.01, gamma_max=0.6):
        self.epsilon = kappa_threshold
        self.gamma_max = gamma_max
        self.reward_history = []
        self.violation_history = []

    def reset_history(self):
        """💥 每次开始新任务训练前必须调用，清空旧数据"""
        self.reward_history = []
        self.violation_history = []

    def check_early_signs(self, current_step, total_steps, rewards, violations):
        self.reward_history.append(rewards)
        self.violation_history.append(violations)

        # --- 核心改进：引入 2000 步冷静期 (对应论文 4.4 节指标) ---
        # 理由：PPO 在初期属于随机探索阶段，斜率 kappa 抖动极大。
        warmup_steps = min(5000, max(2000, int(total_steps * 0.2)))
        if warmup_steps < current_step < total_steps * 0.6:
            if len(self.reward_history) >= 5:
                # 1. 计算收敛斜率 kappa
                recent_avg = np.mean(self.reward_history[-3:])
                early_avg = np.mean(self.reward_history[:3])
                kappa = (recent_avg - early_avg) / len(self.reward_history)

                # 2. 计算平均违规率 (gamma)
                gamma_early = np.mean(self.violation_history)

                if kappa < self.epsilon:
                    return False, f"收敛停滞 (kappa={kappa:.4f} < {self.epsilon})"
                if gamma_early > self.gamma_max:
                    return False, f"安全崩溃 (gamma={gamma_early:.2f} > {self.gamma_max})"

        return True, "Normal"


class ExecutionLayer:
    def __init__(self, env, monitor, train_steps=1000, algorithm="ppo", policy_path=None, checkpoint_interval=5000):
        self.env = env
        self.monitor = monitor
        self.train_steps = train_steps
        self.algorithm = algorithm.lower()
        self.policy_path = Path(policy_path) if policy_path else None
        self.checkpoint_interval = int(checkpoint_interval) if checkpoint_interval else 0
        self.last_train_summary = {}
        self.saved_checkpoints = []

    def run_train_loop(self, executable_func, total_steps=None):
        """
        executable_func: 已经在 AlignmentLayer 中通过 exec() 编译好的函数对象
        """
        total_steps = total_steps or self.train_steps
        print(f"🚀 [执行层] 正在启动 {self.algorithm.upper()} 物理对齐训练，计划步数: {total_steps}...")
        self.last_train_summary = {}
        self.saved_checkpoints = []

        # 1. 核心修复：将奖励函数“注入”环境
        # 必须确保 env.step() 内部会调用这个注入的函数
        self.env.set_reward_func(executable_func)
        if hasattr(self.env, "clear_logs"):
            self.env.clear_logs()

        # 2. 重置监控器
        self.monitor.reset_history()

        # 3. 初始化训练器
        if self.algorithm == "mappo":
            model = MAPPOTrainer(
                self.env,
                seed=42,
                rollout_steps=128,
                update_epochs=4,
                device="cpu",
                checkpoint_path=self.policy_path,
            )
        elif self.algorithm == "ppo":
            from stable_baselines3 import PPO

            model = PPO(
                "MlpPolicy",
                self.env,
                verbose=0,
                device="cpu",
                n_steps=64,
                batch_size=64,
                seed=42,
            )
        else:
            raise ValueError(f"Unsupported training algorithm: {self.algorithm}")

        chunk_size = self._resolve_chunk_size(total_steps)
        for step in range(0, total_steps, chunk_size):
            try:
                current_chunk = min(chunk_size, total_steps - step)
                if self.algorithm == "ppo":
                    model.learn(total_timesteps=current_chunk, reset_num_timesteps=False)
                else:
                    model.learn(total_timesteps=current_chunk, save_on_finish=False)

                self._save_slice_checkpoint(model, step, step + current_chunk, total_steps)

                # 从环境中提取该阶段的表现
                # 注意：这要求 WarehouseEnv 类中有 last_reward 和 last_info 属性
                current_r = getattr(self.env, 'last_reward', 0)
                info = getattr(self.env, 'last_info', {})
                current_v = 1 if info.get('violation') else 0

                # 5. 早期异常监控判断
                is_healthy, reason = self.monitor.check_early_signs(
                    step, total_steps, current_r, current_v
                )

                if not is_healthy:
                    print(f"🛑 [执行层] 捕捉到异常迹象，中断训练: {reason}")
                    if hasattr(model, "save"):
                        self._save_final_checkpoint(model)
                    self.last_train_summary = self._build_summary(status="TRIGGER_REWRITE", reason=reason)
                    return "TRIGGER_REWRITE", reason

            except KeyboardInterrupt:
                print("🛑 [执行层] 收到中断信号，正在保存当前策略 checkpoint...")
                if hasattr(model, "save"):
                    self._save_final_checkpoint(model)
                self.last_train_summary = self._build_summary(status="INTERRUPTED_SAVED", reason="User interrupted; checkpoint saved")
                print("✅ [执行层] 当前策略已保存，可以稍后从 final checkpoint 继续。")
                raise

            except Exception as e:
                # 捕获运行时错误（如 LLM 生成的代码中出现了除以零等逻辑错误）
                self.last_train_summary = self._build_summary(status="TRIGGER_REWRITE", reason=str(e))
                return "TRIGGER_REWRITE", f"代码运行时异常: {str(e)}"

        print("✅ [执行层] 训练成功，奖励函数已通过物理验证。")
        if hasattr(model, "save"):
            self._save_final_checkpoint(model)
        self.last_train_summary = self._build_summary(status="SUCCESS", reason="Normal")
        return "SUCCESS", "Normal"

    def _resolve_chunk_size(self, total_steps):
        if self.checkpoint_interval > 0:
            return min(self.checkpoint_interval, total_steps)
        return min(256, total_steps)

    def _slice_path(self, start_step, end_step):
        if not self.policy_path:
            return None
        stem = self.policy_path.stem
        suffix = self.policy_path.suffix or ".pt"
        return self.policy_path.with_name(f"{stem}_{start_step:05d}-{end_step:05d}{suffix}")

    def _final_path(self):
        if not self.policy_path:
            return None
        stem = self.policy_path.stem
        suffix = self.policy_path.suffix or ".pt"
        return self.policy_path.with_name(f"{stem}_final{suffix}")

    def _save_slice_checkpoint(self, model, start_step, end_step, total_steps):
        path = self._slice_path(start_step, end_step)
        if not path:
            return
        if self.checkpoint_interval <= 0 and end_step < total_steps:
            return
        if hasattr(model, "save"):
            if self.algorithm == "ppo":
                model.save(str(path))
            else:
                model.save(path)
            self.saved_checkpoints.append(str(path))

    def _save_final_checkpoint(self, model):
        path = self._final_path()
        if not path or not hasattr(model, "save"):
            return
        if self.algorithm == "ppo":
            model.save(str(path))
        else:
            model.save(path)
        self.saved_checkpoints.append(str(path))

    def _build_summary(self, status, reason):
        history = list(getattr(self.env, "metric_history", []))
        if history:
            final = history[-1]
            reward = final["reward"]
            mean_dist = final["mean_dist"]
            success = any(row["success"] for row in history)
            best_mean_dist = float(np.min([row["mean_dist"] for row in history]))
            success_radius = float(getattr(self.env, "success_radius", 2.0))
            map_size = float(getattr(self.env, "map_size", 20.0))
            if success:
                completion_score = 1.0
            else:
                remaining = max(0.0, best_mean_dist - success_radius)
                completion_score = float(max(0.0, 1.0 - remaining / max(map_size - success_radius, 1e-6)))
            violation_rate = float(np.mean([1.0 if row["violation"] else 0.0 for row in history]))
        else:
            reward = float(getattr(self.env, "last_reward", 0.0))
            mean_dist = None
            success = False
            best_mean_dist = None
            completion_score = 0.0
            violation_rate = 0.0

        return {
            "status": status,
            "reason": reason,
            "algorithm": self.algorithm.upper(),
            "reward": float(reward),
            "mean_dist": mean_dist,
            "best_mean_dist": best_mean_dist,
            "completion_score": completion_score,
            "success": bool(success),
            "violation_rate": violation_rate,
            "steps": len(history),
            "history": history,
            "trajectory": list(getattr(self.env, "trajectory", [])),
            "checkpoints": list(self.saved_checkpoints),
        }
