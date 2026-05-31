import json
import os
import re
from utils.task_config import DEFAULT_TASKS, parse_tasks_from_instruction
from utils.warehouse_layout import WAREHOUSE_SHELVES, obstacle_summary

try:
    import openai
except ImportError:
    openai = None


class LLMInterface:
    def __init__(self, api_key=None, model="deepseek-chat", offline=None):
        api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.offline = offline if offline is not None else not bool(api_key)
        if not self.offline and openai is None:
            raise RuntimeError("online 模式需要安装 openai 包")
        # 初始化 DeepSeek 客户端
        self.client = None if self.offline else openai.OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            timeout=30.0,
        )
        self.model = model
        self.total_calls = 0

    def get_task_dag(self, instruction, environment_desc):
        if self.offline:
            tasks = parse_tasks_from_instruction(instruction) or DEFAULT_TASKS
            return json.dumps(tasks, ensure_ascii=False)

        prompt = f"""你是一个机器人任务规划专家。
        环境描述: {environment_desc}
        仓储货架/障碍矩形: {obstacle_summary()}
        用户指令: {instruction}

        请将指令分解为有向无环图(DAG)形式的子任务节点。
        如果相邻关键点之间的直线路径会经过任一货架障碍或安全裕度，
        请在 DAG 中显式加入必要的 Navigate waypoint 子任务用于绕行，而不是只给出终点。
        DAG 节点总数请控制在 8 到 12 个之间；必须保留原始指令中的 A/B/C/D/E/F 关键任务点，
        只添加对避障真正必要的少量航点，不要把连续通道拆得过细。
        输出格式必须是严格的 JSON 数组，例如：
        [
          {{"id": 1, "type": "Navigate", "target": [5.0, 5.0], "desc": "去A区取货", "depends_on": []}},
          {{"id": 2, "type": "Navigate", "target": [5.0, 15.0], "desc": "绕开中央障碍物的安全航点", "depends_on": [1]}},
          {{"id": 3, "type": "Navigate", "target": [15.0, 15.0], "desc": "送往B区", "depends_on": [2]}}
        ]

        【注意】:
        1. 坐标必须是数字数组 [x, y]。
        2. 必须严格遵守上述 JSON 格式。
        3. depends_on 必须形成无环依赖；如果任务有时序关系，请用前一节点 id 作为依赖。
        4. 节点数量不得超过 12 个，优先合并相邻的普通航点。
        5. 请直接输出 JSON 块，严禁输出任何 Markdown 之外的解释性文字或提示。"""
        return self._call_llm(prompt)

    def generate_reward_code(self, task_node, agent_specs):
        if self.offline:
            shelves = [
                (s["x1"], s["y1"], s["x2"], s["y2"])
                for s in WAREHOUSE_SHELVES
            ]
            return f"""def custom_reward(agents, targets):
    shelves = {shelves!r}
    distances = [np.linalg.norm(agent.pos - targets[i]) for i, agent in enumerate(agents)]
    mean_dist = float(np.mean(distances))
    load_penalty = float(np.mean([
        max(0.0, getattr(agent, "current_load", 0.0) / max(agent.load_limit, 1e-6) - 0.85) ** 2
        for agent in agents
    ]))
    speed_penalty = float(np.mean([
        max(0.0, np.linalg.norm(agent.vel) / max(agent.max_v, 1e-6) - 0.9) ** 2
        for agent in agents
    ]))
    collision = any(
        x1 <= agent.pos[0] <= x2 and y1 <= agent.pos[1] <= y2
        for agent in agents
        for x1, y1, x2, y2 in shelves
    )
    near_obstacle = float(np.mean([
        max(0.0, 1.0 - min(
            np.linalg.norm(agent.pos - np.array([np.clip(agent.pos[0], x1, x2), np.clip(agent.pos[1], y1, y2)]))
            for x1, y1, x2, y2 in shelves
        ))
        for agent in agents
    ]))
    reward = -mean_dist / 20.0 - 0.4 * load_penalty - 0.2 * speed_penalty - 1.5 * near_obstacle
    if collision:
        reward -= 4.0
    done = mean_dist < 1.0
    if done:
        reward += 10.0
    info = {{
        "mean_dist": mean_dist,
        "violation": collision or any(np.linalg.norm(agent.vel) > agent.max_v + 1e-6 for agent in agents),
    }}
    return reward, done, info
"""

        prompt = f"""你是一个机器人强化学习专家。请为子任务 {task_node} 编写奖励函数。
        【物理约束】: {agent_specs}
        【仓储货架障碍矩形】: {obstacle_summary()}
        【可用对象接口】:
        - agents 是 HeteroParticle 对象列表，不是 dict。
        - 位置用 agent.pos，速度用 agent.vel，最大速度用 agent.max_v。
        - 载重用 getattr(agent, "current_load", 0.0)，载重上限用 agent.load_limit。
        - targets 是 numpy 数组列表，使用 targets[i]。
        - 货架障碍为轴对齐矩形 (x1, y1, x2, y2)，机器人进入任一矩形即视为碰撞，可设置 0.6 的安全裕度。
        【强制规范】:
        1. 函数名必须为 custom_reward(agents, targets)。
        2. 面向多机器人，使用所有 agents 与 targets 的平均距离 mean_dist。
        3. 距离奖励必须归一化：reward = -mean_dist / 20.0。
        4. 加入异构物理惩罚项：速度不得超过 max_v，载重使用 current_load / load_limit 归一化。
        5. 加入货架矩形碰撞与近货架风险惩罚。
        6. 成功奖励：如果 mean_dist < 1.0, reward += 10.0 并设置 done = True。
        7. 必须返回 (reward, done, info) 元组，info 至少包含 mean_dist 与 violation。
           violation 必须是布尔值，只表示进入货架/越界/超过硬约束；连续型安全惩罚请放入 risk_penalty 或 safety_penalty。
        8. 严禁使用文件、网络、系统命令、exec/eval/open 等接口。
        9. 可以使用 np，但不要写 import 语句。
        10. 严禁使用 agent['position']、agent['velocity'] 或任何字典索引访问机器人。
        11. 严禁使用距离平方作为主奖励，保持奖励函数线性平滑。
        只输出 Python 代码，不要输出解释文字。"""
        raw_output = self._call_llm(prompt)
        return self._extract_code(raw_output)

    def reflect_and_rewrite(self, original_code, feedback_error):
        if self.offline:
            return self.generate_reward_code({}, [])

        prompt = f"""你之前生成的奖励代码在训练中失败了。
        原始代码: {original_code}
        报错反馈: {feedback_error}
        仓储货架障碍矩形: {obstacle_summary()}
        请根据反馈重写奖励函数，要求：
        1. 保持函数签名 custom_reward(agents, targets)。
        2. 保持距离奖励线性归一化。
        3. 如果反馈包含碰撞、越界、超速或超载，请提高对应惩罚项权重。
        4. agents 是对象列表，只能使用 agent.pos、agent.vel、agent.max_v、agent.load_limit、getattr(agent, "current_load", 0.0)。
        5. targets 是 numpy 数组列表，货架障碍为轴对齐矩形，进入任一矩形即视为碰撞。
        6. 严禁使用 agent['position']、agent['velocity'] 或任何字典索引访问机器人。
        7. 只输出 Python 代码，不要输出解释文字。"""
        raw_output = self._call_llm(prompt)
        return self._extract_code(raw_output)

    def generate_reward_candidates(self, task_node, agent_specs, count=4, feedback="", previous_best_code=""):
        if self.offline:
            return []

        prompt = f"""你是 Eureka 风格的奖励函数搜索器。
任务节点: {task_node}
机器人规格: {agent_specs}
仓储货架障碍矩形: {obstacle_summary()}
上一轮最优奖励函数:
{previous_best_code}
训练/物理反馈:
{feedback}

请生成 {count} 个互相不同的 Python 奖励函数候选。
要求：
1. 每个候选必须定义 custom_reward(agents, targets)。
2. agents 是 HeteroParticle 对象列表，不是 dict；必须使用 agent.pos、agent.vel、agent.max_v、agent.load_limit、getattr(agent, "current_load", 0.0)。
3. targets 是 numpy 数组列表，使用 targets[i]。
4. 使用所有机器人的平均距离 mean_dist，主奖励保持 reward = -mean_dist / 20.0 附近的线性归一化形式。
5. 必须考虑异构约束：max_v、current_load / load_limit、货架矩形碰撞风险。
6. 货架障碍为轴对齐矩形 (x1, y1, x2, y2)，建议加入 0.6 左右安全裕度；不要再假设只有一个圆形障碍。
7. 返回 (reward, done, info)，info 至少包含 mean_dist 与 violation；violation 必须是布尔值，只表示硬碰撞/越界/超过硬约束，连续风险惩罚请写入 risk_penalty 或 safety_penalty。
8. 不要使用 import、open、eval、exec、文件、网络或系统命令。
9. 严禁使用 agent['position']、agent['velocity'] 或任何字典索引访问机器人。
10. 只输出 JSON 数组，格式为：
[
  {{"name": "candidate_1", "code": "def custom_reward(agents, targets):\\n    ..."}},
  {{"name": "candidate_2", "code": "def custom_reward(agents, targets):\\n    ..."}}
]
"""
        raw_output = self._call_llm(prompt)
        return self._parse_reward_candidates(raw_output)

    def _extract_code(self, raw_llm_output):
        """
        从 LLM 的回复中提取 ```python ... ``` 块中的纯代码
        """
        # 正则匹配：找到以 ```python 开头，以 ``` 结尾的内容
        match = re.search(r'```python\n(.*?)\n```', raw_llm_output, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 如果没有 Markdown 标签，就尝试直接去除首尾空格返回
        return raw_llm_output.strip()

    def _parse_reward_candidates(self, raw_output):
        raw_output = raw_output.strip()
        try:
            match = re.search(r"\[.*\]", raw_output, re.DOTALL)
            payload = json.loads(match.group(0) if match else raw_output)
            if isinstance(payload, list):
                codes = []
                for item in payload:
                    if isinstance(item, dict) and item.get("code"):
                        codes.append(str(item["code"]).strip())
                    elif isinstance(item, str) and "def custom_reward" in item:
                        codes.append(item.strip())
                if codes:
                    return codes
        except Exception:
            pass

        fenced = re.findall(r"```(?:python)?\s*(.*?)```", raw_output, re.DOTALL)
        codes = [code.strip() for code in fenced if "def custom_reward" in code]
        if codes:
            return codes
        if "def custom_reward" in raw_output:
            return [self._extract_code(raw_output)]
        return []

    def _call_llm(self, prompt):
        self.total_calls += 1
        if self.offline:
            return ""

        print(f"💰 正在消耗 DeepSeek API... 当前任务累计调用: {self.total_calls} 次")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ API 调用出错了: {e}")
            return ""
