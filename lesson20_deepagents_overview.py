"""
Deep Agents 入门
================
第二十课：高级 Agent 模式 - Deep Agents 概述
模块：6.1
短标题：Deep Agents 入门
目标：理解 Deep Agents 框架定位与核心能力，掌握 create_deep_agent 的使用
知识点：
  - Deep Agents 框架定位（与 create_agent 的区别）
  - create_deep_agent API 详解
  - 内置工具：文件系统、规划 (write_todos)、子代理 (task)
  - 综合实战：基础 Deep Agent 应用
前置课程：
  - Lesson 5: create_agent 基础
  - Lesson 15: 多代理协作
注意：
  - 本课不涉及 backend 配置（见 Lesson 21）
  - 本课不涉及 subagents 配置（见 Lesson 22）
  - 本课不涉及 memory 参数（见 Lesson 23）
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 重要导入：deepagents 包的核心组件
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# deepagents 是 LangChain 的高级 Agent 框架，提供：
#   1. create_deep_agent: 创建深度 Agent 的主函数
#   2. StateBackend: 临时状态存储（Lesson 21 详解）
#   3. FilesystemBackend: 本地文件系统持久化（Lesson 21 详解）
#   4. StoreBackend: 跨线程长期记忆存储（Lesson 23 详解）
#
# 与  create_agent 对比：
#   create_agent       → 普通 Agent，需自定义所有工具
#   create_deep_agent  → 深度 Agent，内置文件系统、规划、子代理
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 参数对比：create_agent vs create_deep_agent
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# create_deep_agent 比 create_agent 多了 4 个专属参数：
#
#   1. subagents (新增) → Lesson 22 详解
#      类型：list[dict] | None
#      说明：配置子代理列表，每个子代理是一个字典配置
#      用途：定义专用的子代理，用于任务委托
#
#   2. skills (新增) → Lesson 22 详解
#      类型：list[str] | None
#      说明：技能目录路径列表，每个目录包含 SKILL.md 文件
#      用途：加载领域知识和工作流技能
#
#   3. memory (新增) → Lesson 23 详解
#      类型：str | None
#      说明：长期记忆文件路径（如 "memory.json"）
#      用途：跨会话持久化用户偏好和历史
#
#   4. backend (新增) → Lesson 21 详解
#      类型：BackendProtocol | None
#      说明：虚拟文件系统后端，支持多种实现
#      用途：配置文件存储方式（临时/本地/沙箱）
#   5. Permissions 权限
#       使用声明式权限规则控制智能体可读取或写入的文件和目录。将规则列表传递给permissions=，智能体的内置文件系统工具会遵守这些规则。
# create_deep_agent 新增的中断机制：
#
#   interrupt_on (替代 interrupt_before/after) → Lesson 24 详解
#      类型：dict[str, bool] | None
#      说明：配置在哪些工具调用前中断，等待人类审批
#      用途：实现 Human-in-the-Loop (HITL)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

from deepagents import create_deep_agent


load_dotenv()
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：Deep Agents 框架定位

    目标：理解 Deep Agents 与 create_agent 的区别
    知识点：
      - Deep Agents 的设计理念
      - 与普通 Agent 的核心差异
      - 适用场景分析
    """
    print("\n===== 示例 1：Deep Agents 框架定位 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 核心概念：Deep Agents 到底是什么？
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Deep Agents 不是"更强大的模型"，而是：
    #
    # 1. 内置工具集：
    #    - 文件系统：ls, read_file, write_file, edit_file, glob, grep
    #    - 规划工具：write_todos（任务分解和跟踪）
    #    - 子代理：task（委托专项任务给临时子代理）
    #
    # 2. 自动上下文管理：
    #    - 自动将长内容写入文件，避免 token 超限
    #    - 自动总结对话历史
    #    - 智能压缩策略
    #
    # 3. 长任务支持：
    #    - 支持数小时甚至数天的持续任务
    #    - 内置检查点和恢复机制
    #    - 可与人类介入（HITL）结合
    #
    # 4. 沙箱执行：
    #    - 可选的沙箱后端，安全执行代码
    #    - 生产环境部署支持
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 对比表：create_agent vs create_deep_agent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # | 特性              | create_agent    | create_deep_agent        |
    # |-------------------|-----------------|--------------------------|
    # | 文件系统          | 需自定义        | 内置（ls/read/write 等）  |
    # | 任务规划          | 需自定义        | 内置 write_todos         |
    # | 子代理            | 需手动实现      | 内置 task 工具           |
    # | 上下文管理        | 需手动实现      | 自动压缩和卸载           |
    # | 长任务支持        | 有限            | 原生支持（小时/天级）     |
    # | 沙箱执行          | 需自定义        | 内置 SandboxBackend      |
    # | 适用场景          | 简单对话/工具   | 复杂研究/数据分析/报告   |
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from langchain.agents import create_agent
    from langchain.tools import tool

    # 模拟一个简单工具（对比用）
    @tool
    def simple_search(query: str) -> str:
        """简单搜索工具。"""
        return f"搜索结果：关于 '{query}' 的相关信息..."

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 方式 1：使用 create_agent（Lesson 5 学过）
    # 需要手动定义所有工具，包括文件操作
    basic_agent = create_agent(
        model=model,
        tools=[simple_search],
        system_prompt="你是一个助手。",
    )

    # 方式 2：使用 create_deep_agent（本课重点）
    # 自动内置文件系统、规划、子代理等工具
    deep_agent = create_deep_agent(
        model=model,
        # 可选：添加自定义工具（内置工具会自动加载）
        tools=[simple_search],
        system_prompt="""你是一个助手。""",
    )

    # 对比执行
    print("\n--- 使用 create_agent（普通 Agent）---")
    result1 = basic_agent.invoke(
        {"messages": [("user", "研究一下 LangChain 的发展历史")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"AI 回答: {result1['messages'][-1].content}...")

    print("\n--- 使用 create_deep_agent（深度 Agent1）---")
    result2 = deep_agent.invoke(
        {"messages": [("user", "研究一下 LangChain 的发展历史")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"AI 回答: {result2['messages'][-1].content}...")

    print("\n--- 使用 create_deep_agent（深度 Agent 多子代理）---")
    result3 = deep_agent.invoke(
        {"messages": [("user", "研究一下 LangChain 的发展历史，请委托2个不同的子代理完成")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"AI 回答: {result3['messages'][-1].content}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 观察差异：
    #   - Deep Agent 会自动使用 write_todos 分解任务
    #   - 可能调用 write_file 保存研究资料
    #   - 可能 spawn 子代理处理专项研究
    #   - 输出更结构化、更完整
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def example_2():
    """
    示例 2：内置文件系统工具

    目标：掌握 Deep Agents 的内置文件操作能力
    知识点：
      - ls: 列出目录内容
      - read_file: 读取文件
      - write_file: 写入文件
      - edit_file: 编辑文件
      - glob: 文件搜索
      - grep: 内容搜索
      - Checkpointer 保持文件状态
    """
    print("\n===== 示例 2：内置文件系统工具 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Deep Agents 内置文件工具详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 无需手动定义，自动可用：
    #
    # 1. ls(path: str) → str
    #    列出目录内容，类似 `ls -la`
    #
    # 2. read_file(path: str) → str
    #    读取文件完整内容
    #
    # 3. write_file(path: str, content: str) → str
    #    写入文件（创建或覆盖）
    #
    # 4. edit_file(path: str, edits: list) → str
    #    编辑文件，支持多处修改
    #
    # 5. glob(pattern: str) → list
    #    通配符搜索文件路径
    #
    # 6. grep(query: str, path: str = None) → list
    #    在文件中搜索关键词
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Checkpointer：跨 invoke 保持文件状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StateBackend 需要配合 Checkpointer 才能在多次 invoke 之间
    # 保持文件状态。MemorySaver 是内存中的 Checkpointer，
    # 适合开发和测试，程序重启后数据丢失。
    #
    # 生产环境使用：
    #   - PostgresSaver: PostgreSQL 持久化
    #   - RedisSaver: Redis 持久化
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 创建 Checkpointer，跨 invoke 保持文件状态
    checkpointer = InMemorySaver()

    agent = create_deep_agent(
        model=model,
        checkpointer=checkpointer,  # 添加 Checkpointer
        system_prompt="""你是一个文件管理助手。
你内置了文件操作工具（ls, read_file, write_file, edit_file, glob, grep）。
请帮助用户管理文件，并说明每一步操作。""",
    )

    config = {"configurable": {"thread_id": "fs-demo-001"}, "callbacks": [langfuse_handler]}

    # 测试 1：列出目录
    print("\n--- 测试 1：列出当前目录内容 ---")
    result1 = agent.invoke({"messages": [("user", "列出当前目录下有哪些文件")]}, config=config)
    print(f"AI: {result1['messages'][-1].content[:200]}...")

    # 测试 2：写入文件
    print("\n--- 测试 2：写入文件 ---")
    result2 = agent.invoke(
        {"messages": [("user", "创建一个文件 hello.txt，内容写'Hello, Deep Agents! 这是文件测试。'")]}, config=config
    )
    print(f"AI: {result2['messages'][-1].content[:150]}...")

    # 测试 3：读取文件
    print("\n--- 测试 3：读取刚创建的文件 ---")
    result3 = agent.invoke({"messages": [("user", "读取 hello.txt 的内容")]}, config=config)
    print(f"AI: {result3['messages'][-1].content[:150]}...")

    # 测试 4：再次列出目录确认文件存在
    print("\n--- 测试 4：再次列出目录确认文件存在 ---")
    result4 = agent.invoke({"messages": [("user", "再次列出目录下有哪些文件")]}, config=config)
    print(f"AI: {result4['messages'][-1].content[:200]}...")


def example_3():
    """
    示例 3：内置规划工具 write_todos

    目标：掌握 Deep Agents 的任务规划能力
    知识点：
      - write_todos 工具的使用
      - 任务分解和跟踪
      - 任务状态管理（pending/in_progress/completed）
    """
    print("\n===== 示例 3：内置规划工具 write_todos =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # write_todos: 深度 Agent 的核心规划工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 这是 Deep Agents 区别于普通 Agent 的关键特性。
    #
    # 功能：
    #   1. 创建待办事项列表
    #   2. 更新任务状态（pending → in_progress → completed）
    #   3. 跟踪复杂任务的进度
    #
    # 任务结构：
    #   {
    #       "id": 1,
    #       "content": "研究 LangChain 架构",
    #       "status": "completed"
    #   }
    #
    # 使用场景：
    #   - 多步骤研究任务
    #   - 报告撰写
    #   - 数据分析流程
    #   - 任何需要分解的复杂任务
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建 Checkpointer，跨 invoke 保持任务状态

    agent = create_deep_agent(
        model=model,
        system_prompt="""你是一个研究规划助手。
你内置了 write_todos 工具，用于分解和跟踪复杂任务。
面对复杂请求时，先创建待办列表，然后逐项完成。""",
    )

    config = {"callbacks": [langfuse_handler]}

    # 复杂任务演示：深度研究
    print("\n--- 复杂任务：深度研究 LangChain 生态系统 ---")
    #     result = agent.invoke(
    #         {
    #             "messages": [
    #                 (
    #                     "user",
    #                     """帮我做一次 LangChain 生态系统的深度研究，包括：
    # 1. LangChain 核心组件
    # 2. LangGraph 的特点
    # 3. Deep Agents 的定位
    # 4. 三者的关系和适用场景

    # 请系统性地完成研究，并给出清晰的总结。""",
    #                 )
    #             ]
    #         },
    #         config=config,
    #     )

    #     print(f"\n研究结果（摘要）:\n{result['messages'][-1].content[:500]}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 观察：Deep Agent 会自动：
    #   1. 调用 write_todos 创建任务列表
    #   2. 逐项标记任务为 in_progress → completed
    #   3. 可能使用 write_file 保存研究笔记
    #   4. 最终汇总输出完整报告
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """帮我做一次 国内漫剧 的深度研究，包括收入、支出成本、现状、是否值得入局

请系统性地完成研究，并给出清晰的总结。""",
                )
            ]
        },
        config=config,
    )
    print(f"\n研究结果（摘要）:\n{result['messages'][-1].content[:500]}...")


def example_4():
    """
    示例 4：内置子代理 task 工具

    目标：理解 Deep Agents 的子代理委托机制
    知识点：
      - task 工具的使用
      - 子代理上下文隔离
      - 结果汇总模式
    """
    print("\n===== 示例 4：内置子代理 task 工具 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # task: 深度 Agent 的子代理委托工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 这是 Deep Agents 的另一个核心特性。
    #
    # 工作原理：
    #   1. 主 Agent 调用 task 工具，传入子任务描述
    #   2. Deep Agents 框架自动 spawn 一个临时子代理
    #   3. 子代理在隔离上下文中执行任务
    #   4. 子代理返回简洁的结果报告
    #   5. 主 Agent 汇总多个子代理的结果
    #
    # 优势：
    #   - 上下文隔离：子代理的详细工具调用不污染主上下文
    #   - Token 优化：只返回最终报告，节省 token
    #   - 专业化：可为不同子任务配置不同提示词
    #   - 并行执行：多个子代理可同时运行
    #
    # 与 Lesson 15 的子代理对比：
    #   Lesson 15: 手动用@tool 包装子 agent.invoke()
    #   Deep Agents: 内置 task 工具，自动处理所有细节
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        system_prompt="""你是一个研究协调员。
你内置了 task 工具，可以将专项研究委托给子代理。
子代理会返回简洁的报告，你负责汇总最终结果。""",
    )

    config = {"callbacks": [langfuse_handler]}

    # 演示：委托多个子代理进行专项研究
    print("\n--- 任务：协调多个子代理完成综合研究 ---")
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """帮我研究 AI 编程助手市场，请委托不同的子代理完成：
1. 一个子代理研究 GitHub Copilot 的功能和定价
2. 一个子代理研究 Cursor 的特点和用户评价
3. 一个子代理研究 Codeium 的商业模式

最后汇总成一份完整的市场分析报告。""",
                )
            ]
        },
        config=config,
    )

    print(f"\n市场分析报告（摘要）:\n{result['messages'][-1].content[:500]}...")


def example_5():
    """
    示例 5：综合实战 - 完整 Deep Agent 工作流

    目标：综合运用所有 Deep Agents 能力
    知识点：
      - 文件系统 + 规划 + 子代理协同
      - 完整的研究到报告流程
      - Langfuse 追踪观察
    """
    print("\n===== 示例 5：综合实战 - 完整 Deep Agent 工作流 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 综合实战：模拟真实工作场景
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景：技术选型报告
    #
    # 流程：
    #   1. 使用 write_todos 分解任务
    #   2. 使用 task 委托子代理研究各方案
    #   3. 使用 write_file 保存研究笔记
    #   4. 使用 read_file 回顾已有资料
    #   5. 最终汇总生成报告
    #
    # 这正是 Deep Agents 的核心价值：
    #   处理需要多步骤、多工具协作的复杂任务
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建 Checkpointer，跨 invoke 保持完整工作流状态

    agent = create_deep_agent(
        model=model,
        system_prompt="""你是一个技术顾问助手。
你的工作流程：
1. 使用 write_todos 分解复杂任务
2. 使用 task 委托子代理进行专项研究
3. 使用 write_file 保存重要研究资料
4. 最终汇总生成结构化报告

请保持专业、系统性的工作方式。""",
    )

    config = {"callbacks": [langfuse_handler]}

    # 完整任务：技术选型研究
    print("\n--- 启动完整工作流：向量数据库选型研究 ---")
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """帮我做一次向量数据库的技术选型研究。

背景：我们需要为一个新的 RAG 项目选择向量数据库。
候选方案：Milvus、Chroma、Qdrant、Pinecone。

请完成以下工作：
1. 分解研究任务
2. 委托子代理研究每个数据库的特点
3. 保存研究笔记
4. 生成一份包含对比表格的选型报告

报告应包括：核心特性、性能对比、成本分析、最终推荐。""",
                )
            ]
        },
        config=config,
    )

    print(f"\n技术选型报告:\n{result['messages'][-1].content}")
    print("\n" + "=" * 60)
    print("Deep Agent 完整工作流执行完成！")
    print("=" * 60)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 课程预告
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 本课仅介绍了 create_deep_agent 的基础用法。
    # 后续课程将深入讲解：
    #
    #   Lesson 21: Backend 系统详解
    #     - StateBackend、FilesystemBackend、StoreBackend
    #     - 各 Backend 的对比和选择指南
    #
    #   Lesson 22: 子代理与技能系统
    #     - subagents 预定义子代理配置
    #     - skills 技能目录加载
    #
    #   Lesson 23: 记忆系统
    #     - memory 参数自动记忆
    #     - StoreBackend 手动存储
    #
    #   Lesson 24: 生产级实战
    #     - HITL 人类介入
    #     - 沙箱环境
    #     - 监控与部署
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十课：Deep Agents 入门")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    # 默认运行示例 1，可通过参数切换
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(1)
