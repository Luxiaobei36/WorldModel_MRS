import gymnasium as gym
from gymnasium import spaces
import numpy as np

from utils.warehouse_layout import WAREHOUSE_SHELVES, clearance, obstacle_repulsion, point_in_obstacle


class WarehouseEnv(gym.Env):
    def __init__(
        self,
        agents,
        max_episode_steps=240,
        reward_scale=1.0,
        guidance_gain=0.0,
        safety_gain=0.0,
        success_radius=2.0,
    ):
        super(WarehouseEnv, self).__init__()
        self.agents = agents
        # 动作空间：(fx, fy)
        self.action_space = spaces.Box(low=-10, high=10, shape=(len(agents), 2), dtype=np.float32)
        # 观测空间：[x, y, vx, vy, target_dx, target_dy] * 机器人数量
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(agents) * 6,), dtype=np.float32)
        self.targets = [np.array([15.0, 15.0]) for _ in agents]
        self.map_size = 20.0
        self.obstacles = WAREHOUSE_SHELVES
        self.success_radius = float(success_radius)
        self.max_episode_steps = max_episode_steps
        self.reward_scale = reward_scale
        self.guidance_gain = guidance_gain
        self.safety_gain = safety_gain
        self.last_mean_dist = None

        # 💥 关键修改 1：增加一个成员变量存放当前的奖励函数
        self.current_reward_func = None

        # 初始化最后记录值
        self.last_reward = 0
        self.last_info = {}
        self.step_count = 0
        self.episode_return = 0.0
        self.trajectory = []
        self.metric_history = []
        self.transition_history = []

    def set_reward_func(self, reward_func):
        """用于 ExecutionLayer 动态注入 LLM 生成的代码"""
        self.current_reward_func = reward_func

    def reset(self, seed=None, options=None):
        """
        💥 核心修改 2：支持状态继承 (对应长程任务 DAG)
        options: 可以包含 {"keep_position": True}
        """
        super().reset(seed=seed)

        # 检查是否需要接续上一阶段的位置
        keep_pos = False
        if options and options.get("keep_position"):
            keep_pos = True

        for agent in self.agents:
            if not keep_pos:
                # 只有在非继承情况下（如任务 1 或手动重置）才回原点
                agent.pos = np.zeros(2)

            # 无论是否继承位置，速度通常都要归零，防止带入上一阶段的巨大冲力
            agent.vel = np.zeros(2)

        if keep_pos:
            positions = [[float(v) for v in a.pos] for a in self.agents]
            print(f"[环境] 长程任务状态接续，起点位置: {positions}")

        self.last_reward = 0
        self.last_info = {}
        self.step_count = 0
        self.episode_return = 0.0
        if options and options.get("clear_logs"):
            self.clear_logs()
        self.last_mean_dist = self._mean_target_distance()

        return self._get_obs(), {}

    def step(self, actions):
        """
        注意：SB3 的训练会调用 step(actions)，
        我们这里直接使用 self.current_reward_func 进行计算。
        """
        # 1. 执行物理更新
        physical_violation = False
        prev_mean_dist = self._mean_target_distance()
        for i, agent in enumerate(self.agents):
            prev_pos = agent.pos.copy()
            prev_vel = agent.vel.copy()
            action = np.asarray(actions[i], dtype=float)
            if self.guidance_gain > 0:
                direction = self.targets[i] - agent.pos
                dist = np.linalg.norm(direction)
                if dist > 1e-6:
                    action = action + self.guidance_gain * 10.0 * direction / dist
            if self.safety_gain > 0:
                action = action + self._safety_force(agent.pos)
            action = np.clip(action, self.action_space.low[i], self.action_space.high[i])
            agent.apply_force(action)
            if np.any(agent.pos < 0.0) or np.any(agent.pos > self.map_size):
                physical_violation = True
                agent.pos = np.clip(agent.pos, 0.0, self.map_size)
                agent.vel *= 0.0
            if point_in_obstacle(agent.pos, self.obstacles):
                physical_violation = True
                agent.pos = prev_pos.copy()
                agent.vel *= 0.0
            self.transition_history.append({
                "agent_id": agent.agent_id,
                "pos": [float(prev_pos[0]), float(prev_pos[1])],
                "vel": [float(prev_vel[0]), float(prev_vel[1])],
                "action": [float(action[0]), float(action[1])],
                "next_pos": [float(agent.pos[0]), float(agent.pos[1])],
                "next_vel": [float(agent.vel[0]), float(agent.vel[1])],
                "mass": float(agent.mass),
                "max_v": float(agent.max_v),
                "load": float(getattr(agent, "current_load", 0.0)),
                "load_limit": float(agent.load_limit),
                "clearance": float(self._clearance(agent.pos)),
            })

        # 2. 获取当前状态
        state = self._get_obs()

        # 3. 计算奖励 (核心对齐逻辑)
        # 优先使用动态注入的奖励函数
        if self.current_reward_func:
            try:
                # 调用 LLM 生成的代码：custom_reward(agents, targets)
                reward, done, info = self.current_reward_func(self.agents, self.targets)
            except Exception as e:
                # 运行时保护
                reward, done, info = -1.0, True, {"error": f"LLM代码执行失败: {str(e)}"}
        else:
            # 兜底逻辑：简单的欧氏距离奖励
            dist = np.linalg.norm(self.agents[0].pos - self.targets[0])
            reward = -dist / 20.0
            done = dist < 1.0
            info = {}
        info = dict(info or {})
        raw_violation = info.get("violation", False)
        reward_hard_violation = False
        if isinstance(raw_violation, (bool, np.bool_)):
            reward_hard_violation = bool(raw_violation)
        elif isinstance(raw_violation, (int, float, np.integer, np.floating)):
            # LLM rewards often report a smooth risk/penalty magnitude in
            # info["violation"].  Keep that signal, but do not count every
            # non-zero shaping penalty as a physical violation.
            risk_value = float(raw_violation)
            info["reward_risk"] = risk_value if np.isfinite(risk_value) else 0.0
        else:
            reward_hard_violation = bool(raw_violation)
        info["physical_violation"] = bool(physical_violation)
        info["violation"] = bool(physical_violation or reward_hard_violation)
        mean_dist = self._mean_target_distance()
        progress = prev_mean_dist - mean_dist
        llm_done = bool(done)
        true_success = mean_dist < self.success_radius
        done = bool(true_success)
        info["llm_done"] = llm_done
        info["success"] = bool(true_success)
        reward = float(reward) * self.reward_scale + 0.35 * float(progress)
        if physical_violation:
            reward -= 0.75
        if true_success:
            reward += 10.0
        self.last_mean_dist = mean_dist

        # 更新记录，供 ExecutionLayer 的监控器读取
        self.last_reward = reward
        self.last_info = info
        self.step_count += 1
        self.episode_return += float(reward)
        self.trajectory.append(self._snapshot_positions())
        self.metric_history.append({
            "env_step": self.step_count,
            "trajectory_index": len(self.trajectory) - 1,
            "reward": float(reward),
            "mean_dist": float(mean_dist),
            "success": bool(true_success),
            "violation": bool(info.get("violation", False)),
        })

        # 4. 判断截断 (Gymnasium 标准)
        # 这里为了防止训练死循环，可以加个简单的步数限制，或者由 LLM 控制 done
        truncated = self.step_count >= self.max_episode_steps

        return state, reward, done, truncated, info

    def _get_obs(self):
        obs = []
        for i, a in enumerate(self.agents):
            target = self.targets[i]
            delta = (target - a.pos) / self.map_size
            obs.extend([
                float(a.pos[0] / self.map_size),
                float(a.pos[1] / self.map_size),
                float(a.vel[0] / max(a.max_v, 1e-6)),
                float(a.vel[1] / max(a.max_v, 1e-6)),
                float(delta[0]),
                float(delta[1]),
            ])
        return np.array(obs, dtype=np.float32)

    def _snapshot_positions(self):
        return [[float(a.pos[0]), float(a.pos[1])] for a in self.agents]

    def _mean_target_distance(self):
        distances = [
            float(np.linalg.norm(agent.pos - self.targets[i]))
            for i, agent in enumerate(self.agents)
        ]
        return float(np.mean(distances))

    def clear_logs(self):
        self.trajectory = [self._snapshot_positions()]
        self.metric_history = []
        self.transition_history = []

    def _safety_force(self, pos):
        force = np.zeros(2)
        margin = 2.0
        if pos[0] < margin:
            force[0] += (margin - pos[0]) / margin
        if pos[0] > self.map_size - margin:
            force[0] -= (pos[0] - (self.map_size - margin)) / margin
        if pos[1] < margin:
            force[1] += (margin - pos[1]) / margin
        if pos[1] > self.map_size - margin:
            force[1] -= (pos[1] - (self.map_size - margin)) / margin

        force += obstacle_repulsion(pos, self.obstacles, margin=margin)
        return self.safety_gain * 10.0 * force

    def _clearance(self, pos):
        obstacle_clearance = clearance(pos, self.obstacles)
        wall_clearance = min(pos[0], pos[1], self.map_size - pos[0], self.map_size - pos[1])
        return min(float(obstacle_clearance), float(wall_clearance))
