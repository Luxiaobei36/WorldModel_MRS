import json


class SemanticPlanner:
    def __init__(self, llm_api):
        """
        llm_api: 传入我们之前写的 LLMInterface 实例
        """
        self.llm = llm_api

    def plan_task_dag(self, user_instruction, environment_info, max_attempts=3):
        """
        对应论文 3.2 节：将长程指令拓扑分解
        """
        print(f"🧠 [语义感知层] 正在解析长程任务: {user_instruction}")

        for attempt in range(1, max_attempts + 1):
            raw_response = self.llm.get_task_dag(user_instruction, environment_info)
            if not raw_response.strip():
                print(f"⚠️ [语义感知层] DAG 第 {attempt}/{max_attempts} 次返回为空，准备重试。")
                continue
            try:
                task_dag = self._parse_json(raw_response)
                print(f"✅ [语义感知层] 成功生成包含 {len(task_dag)} 个子任务的 DAG。")
                return task_dag
            except Exception as e:
                print(f"⚠️ [语义感知层] DAG 第 {attempt}/{max_attempts} 次解析失败: {e}")

        print("❌ [语义感知层] 在线 DAG 生成失败，保留配置文件中的任务分解。")
        return []

    def _parse_json(self, text):
        # 简单的 JSON 提取逻辑
        import re
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return json.loads(text)
