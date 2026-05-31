import numpy as np


class HeteroParticle:
    def __init__(self, agent_id, mass=1.0, max_v=2.0, load_limit=10.0, current_load=0.0):
        """
        agent_id: 机器人的编号
        mass: 质量（影响惯性）
        max_v: 最大速度限制（物理约束）
        load_limit: 载荷限制 L_i [cite: 86]
        """
        self.agent_id = agent_id
        self.mass = mass
        self.max_v = max_v
        self.load_limit = load_limit
        self.current_load = current_load

        # 实时状态：坐标(x, y) 和 速度(vx, vy)
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)

    def apply_force(self, force, dt=0.1):
        """
        简单的物理公式：F = m * a -> a = F / m
        用于‘物理执行层’和‘世界模型’的幻想预测 [cite: 52, 70]
        """
        accel = force / self.mass
        self.vel += accel * dt

        # 检查是否超过最大速度限制 (物理对齐的核心点) [cite: 73]
        speed = np.linalg.norm(self.vel)
        if speed > self.max_v:
            self.vel = (self.vel / speed) * self.max_v

        self.pos += self.vel * dt
