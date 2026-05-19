"""
Deep Agents 子代理Subagents系统
========================
第二十二课：Subagents详解
模块：6.2
短标题：子代理与技能系统
目标：掌握 subagents 配置方法，实现上下文隔离和专业化代理
知识点：
  - Subagents 配置详解（字典方式和 CompiledSubAgent）
  - 通用子代理（general-purpose subagent）
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal
from langchain.tools import tool

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 核心导入：deepagents 包的子代理和工具组件
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from deepagents import create_deep_agent, CompiledSubAgent

load_dotenv()
langfuse_handler = CallbackHandler()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 示例工具：互联网搜索（用于子代理演示）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@tool
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
):
    """运行互联网搜索"""
    # 模拟搜索结果
    return f"搜索结果：关于 '{query}' 的前 {max_results} 条{topic}信息..."


@tool
def format_document(content: str) -> str:
    """格式化文档"""
    return f"格式化后的文档:\n{content}"


# ══════════════════════════════════════════════════════════════════════════════
# 示例 1：Subagents 基础配置
# ══════════════════════════════════════════════════════════════════════════════
def example_1():
    """
    示例 1：Subagents 基础配置

    目标：理解 Subagents 的配置方法和核心概念
    知识点：
      - SubAgent 字典格式配置
      - 子代理的字段说明
      - 主代理如何调用子代理
    """
    print("\n===== 示例 1：Subagents 基础配置 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 核心概念：什么是 Subagents？
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Subagents 是 Deep Agents 中用于委托工作的子代理
    #
    # 工作原理：
    #   1. 主代理调用内置 task 工具，传入子任务描述
    #   2. Deep Agents 框架自动 spawn 一个临时子代理
    #   3. 子代理在隔离上下文中执行任务
    #   4. 子代理返回简洁的结果报告
    #   5. 主代理汇总多个子代理的结果
    #
    # 核心优势：
    #   ✅ 上下文隔离（Context Quarantine）
    #      子代理的详细工具调用不污染主上下文
    #      只返回最终结果，节省 token
    #
    #   ✅ 专业化分工
    #      不同子代理可配置不同指令、工具、模型
    #      适合多领域复杂任务
    #
    #   ✅ Token 优化
    #      避免长上下文导致的性能下降
    #      保持主代理上下文简洁
    #
    #   ✅ 并行执行（高级特性）
    #      多个子代理可同时运行
    #      适合独立子任务
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 配置子代理：字典格式（推荐）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 大多数场景使用字典格式，简单直观
    # 每个字段都有明确的作用
    model_sub = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)
    research_subagent = {
        "name": "research-agent",
        "description": "用于深入研究问题，执行互联网搜索并综合信息",
        "system_prompt": """你是一名优秀的研究员。你的职责：

1. 理解研究问题，分解为可搜索的查询
2. 使用 internet_search 工具查找相关信息
3. 综合搜索结果，形成全面的摘要
4. 引用信息来源

输出格式：
- 研究摘要（2-3 段）
- 关键发现（要点列表）
- 信息来源（带 URL）

保持回答简洁，不超过 500 字。""",
        "tools": [internet_search],
        "model": model_sub,  # 可选：覆盖主代理模型
    }
    # subagents 参数（list[dict | CompiledSubAgent] | None）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 配置子代理列表，每个子代理是一个字典或 CompiledSubAgent 对象
    #
    # 字典格式 SubAgent 字段：
    #   name (str, 必填)
    #     子代理的唯一标识符，主代理通过 task 工具调用时使用此名称
    #     元数据：AIMessage 和 streaming 中会包含 lc_agent_name 元数据
    #
    #   description (str, 必填)
    #     子代理的功能描述，主代理根据此描述决定何时委托任务
    #     要具体、可操作，避免模糊描述
    #
    #   system_prompt (str, 必填)
    #     子代理的指令，不继承自主代理
    #     应包含工具使用指导和输出格式要求
    #
    #   tools (list[Callable], 可选)
    #     子代理可使用的工具列表，不继承自主代理
    #     保持最小化，只包含必需工具
    #
    #   model (str | BaseChatModel, 可选)
    #     覆盖主代理的模型，省略则使用主代理的模型
    #     可传标识符字符串（如 "openai:gpt-5"）或 LangChain 模型对象
    #
    #   middleware (list[Middleware], 可选)
    #     额外的中间件，用于自定义行为、日志、速率限制等
    #     不继承自主代理
    #
    #   interrupt_on (dict[str, bool], 可选)
    #     配置特定工具的人工审核（HITL）
    #     子代理值会覆盖主代理设置，需要 checkpointer
    #
    #   skills (list[str], 可选)
    #     子代理的技能目录路径，不继承自主代理
    #     仅通用子代理自动继承主代理的 skills
    #
    # CompiledSubAgent 格式（复杂场景）：
    #   name (str, 必填)
    #   description (str, 必填)
    #   runnable (Runnable, 必填) - 预编译的 LangGraph 图
    ## 1. 先定义并编译一个 LangGraph 图
    # subgraph = StateGraph(...)
    # # ... 添加节点和边 ...
    # compiled_graph = subgraph.compile()

    # # 2. 将编译后的图传入 CompiledSubAgent
    # subagent = CompiledSubAgent(
    #     name="research-agent",
    #     description="用于深入研究问题",
    #     runnable=compiled_graph,  # 传入已编译的图
    # )
    # 多个子代理配置示例
    subagents = [research_subagent]

    model = init_chat_model("glm-5", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        subagents=subagents,
        system_prompt="""你是一个研究协调员。
你可以通过 task 工具将专项研究委托给子代理。
子代理会返回简洁的报告，你负责汇总最终结果。

可用子代理：
- research-agent: 用于深入研究问题""",
    )

    config = {"callbacks": [langfuse_handler]}

    # 测试：委托研究任务
    print("\n--- 测试：委托子代理进行研究 ---")
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """请研究一下 LangChain 生态系统的发展现状。
这是一个复杂的研究任务，请委托给研究子代理完成。""",
                )
            ]
        },
        config=config,
    )

    print(f"\n研究结果:\n{result['messages'][-1].content}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 观察要点：
    #   1. 主代理会调用 task 工具委托给 research-agent
    #   2. 子代理在隔离上下文中执行搜索
    #   3. 主上下文只看到最终结果，看不到子代理的详细工具调用
    #   4. 在 Langfuse 追踪中可通过 lc_agent_name 元数据区分
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ══════════════════════════════════════════════════════════════════════════════
# 示例 2：多个专业化子代理
# ══════════════════════════════════════════════════════════════════════════════
def example_2():
    """
    示例 2：多个专业化子代理

    目标：掌握多子代理协作模式
    知识点：
      - 配置多个专业化子代理
      - 不同子代理使用不同工具和模型
      - 主代理协调多子代理工作流
    """
    print("\n===== 示例 2：多个专业化子代理 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 模式：多子代理流水线
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 复杂任务可分解为多个阶段，每个阶段由专门子代理负责
    #
    # 典型流程：
    #   1. 数据收集子代理 → 收集原始数据
    #   2. 数据分析子代理 → 分析数据提取洞察
    #   3. 报告撰写子代理 → 生成最终报告
    #
    # 每个子代理：
    #   - 专注单一职责
    #   - 使用专用工具集
    #   - 可配置不同模型
    #   - 返回简洁结果
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 子代理 1：数据收集
    data_collector = {
        "name": "data-collector",
        "description": "从各种来源收集原始数据，包括网络搜索、API 调用、数据库查询",
        "system_prompt": """你是数据收集专家。你的职责：

1. 理解数据需求
2. 使用可用工具收集全面的数据
3. 整理和去重数据
4. 返回结构化数据摘要

不要分析数据，只负责收集。保持客观。""",
        "tools": [internet_search],
    }

    # 子代理 2：数据分析
    data_analyzer = {
        "name": "data-analyzer",
        "description": "分析收集到的数据，提取关键洞察和模式",
        "system_prompt": """你是数据分析专家。你的职责：

1. 理解数据收集结果
2. 使用统计工具分析数据
3. 识别模式、趋势、异常
4. 提取 3-5 个关键洞察

输出格式：
- 数据概览
- 关键发现（要点）
- 置信度评估""",
    }

    # 子代理 3：报告撰写
    report_writer = {
        "name": "report-writer",
        "description": "根据分析结果撰写专业报告和文档",
        "system_prompt": """你是专业报告撰写人。你的职责：

1. 理解数据分析结果
2. 使用格式化工具创建结构化报告
3. 确保逻辑清晰、语言专业
4. 包含执行摘要、详细分析、建议

输出格式：
- 执行摘要
- 详细分析
- 结论与建议""",
        "tools": [format_document],
    }

    subagents = [data_collector, data_analyzer, report_writer]

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        subagents=subagents,
        system_prompt="""你是数据分析项目协调员。
你的工作流程：
1. 理解用户需求
2. 委托 data-collector 收集数据
3. 委托 data-analyzer 分析数据
4. 委托 report-writer 撰写报告
5. 汇总并交付最终报告

保持专业、系统性的工作方式。""",
    )

    config = {"callbacks": [langfuse_handler]}

    # 测试：完整数据分析流程
    print("\n--- 测试：完整数据分析流程 ---")
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """帮我分析 AI 编程助手市场。
请按流程完成：
1. 收集市场数据
2. 分析竞争格局
3. 生成市场分析报告""",
                )
            ]
        },
        config=config,
    )

    print(f"\n市场分析报告:\n{result['messages'][-1].content[:600]}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 最佳实践：
    #   ✅ 编写清晰的 description - 帮助主代理正确选择
    #   ✅ 保持工具集最小化 - 只给必需工具
    #   ✅ 选择合适模型 - 不同任务用不同模型
    #   ✅ 返回简洁结果 - 避免原始数据污染上下文
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ══════════════════════════════════════════════════════════════════════════════
# 示例 3：通用子代理（General-purpose Subagent）
# ══════════════════════════════════════════════════════════════════════════════
def example_3():
    """
    示例 3：通用子代理

    目标：理解通用子代理的作用和配置
    知识点：
      - 通用子代理的自动继承特性
      - 覆盖默认通用子代理
      - 上下文隔离 without 特殊行为
    """
    print("\n===== 示例 3：通用子代理 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 通用子代理（General-purpose Subagent）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Deep Agents 始终有一个可用的通用子代理
    #
    # 默认特性：
    #   - 与主代理相同的系统提示
    #   - 与主代理相同的工具集
    #   - 与主代理相同的模型（除非覆盖）
    #   - 自动继承主代理的 skills（如果配置）
    #
    # 使用场景：
    #   上下文隔离，但无需特殊行为
    #   复杂多步任务委托
    #   保持主上下文简洁
    #
    # 示例：
    #   主代理不直接执行
    #   而是委托给通用子代理：
    #   task(name="general-purpose", task="研究量子计算趋势")
    #   子代理内部执行所有搜索，只返回摘要
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    config = {"callbacks": [langfuse_handler]}
    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    # 方式 1：使用默认通用子代理（不配置 subagents 参数）
    agent_default = create_deep_agent(
        model=model,
        tools=[internet_search],
        system_prompt="""你是助手，可使用通用子代理处理复杂任务。""",
    )
    print("\n--- 测试：使用通用子代理处理复杂任务 ---")
    result = agent_default.invoke(
        {
            "messages": [
                (
                    "user",
                    """请研究一下 Python 异步编程的最佳实践。
    任务比较复杂，请委托给通用子代理完成。""",
                )
            ]
        },
        config=config,
    )

    # 方式 2：覆盖通用子代理配置
    # 例如：使用不同模型、不同工具集
    model_sub = init_chat_model("glm-4.7", model_provider="openai", temperature=0.3)
    custom_gp_subagent = {
        "name": "general-purpose",
        "description": "通用子代理，处理研究和多步任务",
        "system_prompt": """你是通用助手。
处理各种复杂任务，保持回答简洁。
使用可用工具完成任务。""",
        "tools": [format_document],
        "model": model_sub,  # 覆盖模型
    }

    agent_custom = create_deep_agent(
        model=model,
        tools=[internet_search],
        subagents=[custom_gp_subagent],  # 覆盖默认通用子代理
        system_prompt="""你是协调员，可委托任务给通用子代理。""",
    )

    # 测试：使用通用子代理
    print("\n--- 测试：使用覆盖的子代理处理复杂任务 ---")
    result = agent_custom.invoke(
        {
            "messages": [
                (
                    "user",
                    """请研究一下 Python 异步编程的最佳实践。
这个任务比较复杂，请委托给通用子代理完成。""",
                )
            ]
        },
        config=config,
    )

    print(f"\n研究结果:\n{result['messages'][-1].content[:400]}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 通用子代理 vs 自定义子代理
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # | 特性           | 通用子代理        | 自定义子代理      |
    # |----------------|-------------------|-------------------|
    # | 系统提示       | 继承自主代理      | 独立定义          |
    # | 工具集         | 继承自主代理      | 独立定义          |
    # | 模型           | 继承自主代理      | 可覆盖            |
    # | Skills         | 自动继承         | 需显式配置        |
    # | 使用场景       | 通用任务隔离      | 专业化任务        |
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ══════════════════════════════════════════════════════════════════════════════
# 示例 4：CompiledSubAgent - 复杂子代理
# ══════════════════════════════════════════════════════════════════════════════
def example_4():
    """
    示例 4：CompiledSubAgent - 复杂子代理

    目标：掌握使用预编译 LangGraph 图作为子代理
    知识点：
      - CompiledSubAgent 的使用场景
      - 创建自定义 LangGraph 图
      - 封装为子代理
    """
    print("\n===== 示例 4：CompiledSubAgent - 复杂子代理 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # CompiledSubAgent：复杂场景
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 当字典格式不足以满足需求时，可使用预编译的
    # LangGraph 图作为子代理
    #
    # 使用场景：
    #   - 需要复杂的状态管理
    #   - 需要自定义图结构
    #   - 需要条件分支、循环等高级流程
    #   - 复用已有的 LangGraph 应用
    #
    # 要求：
    #   - 图必须有 "messages" 状态键
    #   - 必须调用 .compile() 编译
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from langgraph.graph import StateGraph, START, END, add_messages
    from typing import TypedDict, Annotated
    import operator
    from langchain.messages import HumanMessage, AIMessage

    # 定义状态
    class AgentState(TypedDict):
        messages: Annotated[list, add_messages]  # operator.add
        analysis_result: str

    # 创建自定义图：数据分析专用
    def analyze_node(state: AgentState):
        """分析节点：执行复杂分析逻辑"""
        messages = state["messages"]
        last_message = messages[-1].content if messages else ""

        # 模拟复杂分析
        result = f"深度分析结果：{last_message[:50]}... [分析完成]"

        return {"analysis_result": result, "messages": [AIMessage(content=result)]}

    # 构建图
    workflow = StateGraph(AgentState)
    workflow.add_node("analyze", analyze_node)

    workflow.add_edge(START, "analyze")
    workflow.add_edge("analyze", END)

    # 编译图
    compiled_graph = workflow.compile()

    model = init_chat_model("glm-5", model_provider="openai", temperature=0.3)

    # 封装为 CompiledSubAgent
    data_analyzer_subagent = CompiledSubAgent(
        name="advanced-data-analyzer",
        description="专门用于复杂数据分析任务，使用自定义图结构",
        runnable=compiled_graph,
    )

    agent = create_deep_agent(
        model=model,
        subagents=[data_analyzer_subagent],
        system_prompt="""你是ai助手回答用户问题。
复杂数据分析任务请委托给 advanced-data-analyzer 子代理。""",
    )

    config = {"callbacks": [langfuse_handler]}

    # 测试：使用 CompiledSubAgent
    print("\n--- 测试：使用 CompiledSubAgent 进行复杂分析 ---")
    result = agent.invoke(
        {"messages": [HumanMessage("请查询2025 年 AI 创业情况，分析一下数据。")]},
        config=config,
    )

    print(f"\n分析结果:\n{result['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # CompiledSubAgent vs 字典 SubAgent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # | 特性         | CompiledSubAgent      | 字典 SubAgent    |
    # |--------------|-----------------------|------------------|
    # | 灵活性       | 高（自定义图结构）    | 中（标准配置）   |
    # | 复杂度       | 高（需定义状态/节点） | 低（简单字典）   |
    # | 适用场景     | 复杂工作流            | 大多数场景       |
    # | 代码量       | 多                    | 少               |
    # | 推荐度       | 高级用户              | 首选             |
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#     """
#     最佳实践总结

#     目标：总结 Subagents 和 Skills 的最佳实践
#     """
#     print("\n===== 最佳实践总结 =====")

#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ Subagents 最佳实践                                                           │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ ✅ 编写清晰的 description - 帮助主代理正确选择子代理                           │
# │    好："Analyzes financial data and generates investment insights"          │
# │    差："Does finance stuff"                                                  │
# │                                                                             │
# │ ✅ 保持系统提示详细 - 包含工具使用指导和输出格式要求                           │
# │    - 明确职责范围                                                            │
# │    - 规定输出格式                                                            │
# │    - 包含字数限制                                                            │
# │                                                                             │
# │ ✅ 最小化工具集 - 只给子代理必需的工具                                        │
# │    好：[send_email, validate_email]  # 聚焦                                  │
# │    差：[send_email, web_search, database_query, file_upload]  # 分散         │
# │                                                                             │
# │ ✅ 按任务选择模型 - 不同任务用不同模型                                        │
# │    - 大上下文任务 → claude-sonnet-4-6                                        │
# │    - 数值分析 → openai:gpt-5                                                 │
# │    - 代码任务 → codex                                                        │
# │                                                                             │
# │ ✅ 返回简洁结果 - 指示子代理返回摘要而非原始数据                              │
# │    - 关键洞察（3-5 点）                                                       │
# │    - 置信度评分                                                              │
# │    - 建议的下一步                                                            │
# │    - 字数限制（如 300 字以内）                                                 │
# └─────────────────────────────────────────────────────────────────────────────┘

# """


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十二课：Deep Agents 子代理与技能系统")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    # 默认运行示例 1，可通过参数切换
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(example_id)
