import numpy as np


SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "enumerate": enumerate,
    "float": float,
    "getattr": getattr,
    "len": len,
    "max": max,
    "min": min,
    "range": range,
    "sum": sum,
}

DENIED_TOKENS = (
    "__",
    "eval(",
    "exec(",
    "open(",
    "compile(",
    "os.",
    "sys.",
    "subprocess",
    "socket",
)


class AlignmentLayer:
    def __init__(self, llm_api, world_model, executor):
        self.llm = llm_api
        self.wm = world_model
        self.executor = executor
        self.current_code = ""

    def process_task(self, task_node, agent_specs, targets, max_retries=3):
        """
        核心闭环流程：生成 -> 校验 -> 执行/重写 (对应论文 3.3 节)
        """
        retry_count = 0
        feedback_msg = None

        while retry_count <= max_retries:
            if retry_count == 0:
                print(f"\n[AlignmentLayer] 正在为任务 {task_node['id']} 生成初始奖励代码...")
                self.current_code = self.llm.generate_reward_code(task_node, agent_specs)
            else:
                print(f"🔄 [语义纠偏] 正在进行第 {retry_count} 次重写，错误反馈: {feedback_msg}")
                # 调用论文 4.1.3 节的反射机制
                self.current_code = self.llm.reflect_and_rewrite(self.current_code, feedback_msg)

            code_str = self.llm._extract_code(self.current_code)
            try:
                executable_func = self._compile_reward(code_str)
            except Exception as e:
                feedback_msg = f"语法错误: {str(e)}"
                retry_count += 1
                continue

            # 2. 增强转换：世界模型前置校验 (论文 3.3.2)
            is_safe, wm_msg = self.wm.imagine_and_verify(self.executor.env.agents, executable_func, targets)
            if not is_safe:
                feedback_msg = f"世界模型物理校验失败: {wm_msg}"
                retry_count += 1
                continue

            # 3. 物理执行层：部署并监控早期迹象 (论文 3.3.3)
            status, feedback = self.executor.run_train_loop(executable_func)
            if hasattr(self.wm, "update_from_env"):
                samples = self.wm.update_from_env(self.executor.env)
                if samples:
                    print(f"🧠 [世界模型] 已使用 {samples} 条真实执行轨迹继续更新。")

            if status == "SUCCESS":
                print(f"✅ [AlignmentLayer] 任务 {task_node['id']} 完美对齐并执行成功！")
                return True
            else:
                # 触发论文 4.4 节的重写逻辑：收敛停滞或安全崩溃
                feedback_msg = feedback
                retry_count += 1

        print(f"❌ [AlignmentLayer] 达到最大重试次数，任务 {task_node['id']} 失败。")
        return False

    def _compile_reward(self, code_str):
        if "def custom_reward" not in code_str:
            raise ValueError("奖励代码必须定义 custom_reward(agents, targets)")
        lowered = code_str.replace(" ", "").lower()
        for token in DENIED_TOKENS:
            if token in lowered:
                raise ValueError(f"奖励代码包含禁用接口: {token}")

        sanitized = "\n".join(
            line for line in code_str.splitlines()
            if not line.strip().startswith(("import ", "from "))
        )
        local_scope = {}
        exec(sanitized, {"np": np, "__builtins__": SAFE_BUILTINS}, local_scope)
        executable_func = local_scope.get("custom_reward")
        if not callable(executable_func):
            raise ValueError("未找到可执行的 custom_reward 函数")
        return executable_func
