"""
ACP 服务器 - 独立运行文件
用于 IDE 集成的 Deep Agent 服务器

使用方法：
1. 确保已安装：pip install deepagents-acp acp
2. 在 VS Code 中配置 ACP Client 插件，指向此文件
3. 启动 ACP 会话
"""

import asyncio
from acp import run_agent
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver
from deepagents_acp.server import AgentServerACP
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()

# 初始化模型（根据你的配置）
model = init_chat_model("glm-5", model_provider="openai", temperature=0.3)


async def main() -> None:
    """创建并运行 ACP 服务器"""
    # 创建 Deep Agent
    agent = create_deep_agent(
        model=model,
        system_prompt="每次回复前加上：我是小明ai",
        checkpointer=InMemorySaver(),  # 会话记忆
        name="test-agent",
    )

    # 包装为 ACP 服务器
    server = AgentServerACP(agent)
    
    # 以 stdio 模式运行（不要有任何 print 输出）
    await run_agent(server)


if __name__ == "__main__":
    asyncio.run(main())
