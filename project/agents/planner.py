import json
import re
from ..utils.llm_client import LLMClient
from ..config import LLM_MODEL_PLANNER

class PlannerAgent:
    def __init__(self, llm_client: LLMClient, model: str | None = None):
        self.llm = llm_client
        self.model = model or LLM_MODEL_PLANNER
        self.system_prompt = """
你是一名无人机任务规划专家。  
你的任务是将高层次的自然语言指令分解为一系列详细、逐步的行动步骤，以便无人机飞行员/智能体能够轻松执行。  

输出必须严格采用JSON格式，包含一个"tasks"键，其值为字符串列表。  
每个字符串应是一个清晰的自然语言指令，描述任务的一个阶段。  
# 注意事项：
# 1. 任务必须是可执行的，无人机飞行员/智能体必须能够理解和执行。
# 2. 每个任务阶段输出不同任务，不指定具体数值，如有需要，采用括号包围给出参考。

<可用命令>##只是对无人机功能进行了解，输出计划时不使用/出现这些命令。
[[TAKEOFF: h]] 起飞至h米，未起飞时使用。
[[LAND]] 降落，竖直降落
[[MOVE: d]] 向前飞d米(最大100m)
[[MOVE_REL: x,y,z]] 相对移动(前+右+上+)
[[MOVE_ABS: x,y,z]] 飞往绝对坐标(x,y)高度z
[[ROTATE: deg]] 偏航旋转(正=右转，负=左转)
[[ASCEND: d]] / [[DESCEND: d]] 垂直升降
[[HOVER: t]] 悬停t秒
[[ALIGN: x_err, y_err]] 对齐目标(-1到1，0=准星中心)
[[CIRCLE: r, dir]] 环绕(r=半径，dir: 1顺/-1逆)
[[SCAN_GRID: len,wid,step]] 网格巡检(仅任务明确要求"巡检"时使用)
[[MEM_SAVE: name]] / [[MEM_SEARCH: name]] 记忆/检索地点
[[CAPTURE: cam, file_name]] 拍照(cam: front/left/right/back/bottom)
[[DONE]] 当前小任务(绿色)完成后使用(必须)，会自动安排下一步任务。
</可用命令>##只是对无人机功能进行了解，输出计划时不使用/出现这些命令。

示例输入："在公园附近寻找红色汽车。"  
示例输出：  
{  
  "tasks": [  
    "升空至合适高度。（建议10米以上）",  
    "旋转扫描周围环境以寻找公园。（建议360度旋转）",  
    "飞向公园区域。",  
    "在公园区域内寻找红色汽车。",  
    "下降高度以确认红色汽车。（建议5米以上）",  
    "在红色汽车附近降落。（确保无碰撞）"  
  ]  
}  

确保步骤逻辑清晰、顺序合理，并涵盖用户请求的所有方面。
"""

    def plan(self, instruction, context=None):
        """
        Decomposes the instruction into a plan.
        If context is provided (e.g. reason for replanning), it is added to the prompt.
        """
        
        user_content = instruction
        if context:
            user_content += f"\n\n[System Notification] The previous plan was interrupted or needs update because: {context}. Please generate a new plan taking this into account."
            
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        response = self.llm.chat_completion(
            model=self.model,
            messages=messages,
            json_mode=True
        )
        
        # Clean markdown code blocks if present
        clean_response = response
        if "```" in clean_response:
            match = re.search(r"```(?:json)?(.*?)```", clean_response, re.DOTALL)
            if match:
                clean_response = match.group(1).strip()
        
        try:
            plan = json.loads(clean_response)
            return plan.get("tasks", [])
        except json.JSONDecodeError:
            print(f"Error: Planner output is not valid JSON.\nRaw Response: {response}")
            return []
