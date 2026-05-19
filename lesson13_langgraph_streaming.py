"""
第十三课：LangGraph 持久化与流式
=============================
模块：4.3
目标：掌握 LangGraph 的检查点持久化、流式输出和事件流
知识点：
  - 检查点持久化（PostgresSaver）
  - 流式输出（astream_events）
  - 事件流处理
  - 实时更新
  - 中断与恢复（interrupt_before）
  - 程序重启后恢复执行
  - 前端集成模式
  - create_agent vs StateGraph 范式转换
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row
from dotenv import load_dotenv
import asyncio

# 加载环境变量（从 .env 文件）
load_dotenv()

# 初始化 Langfuse 回调处理器（用于追踪和监控）
langfuse_handler = CallbackHandler()

# 数据库连接字符串
DB_URI = "postgresql://xiaoming:123123@localhost:5433/ai_memory"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 工具函数：创建 PostgresSaver 检查点保存器
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def get_checkpointer(db_uri: str = DB_URI, max_size: int = 5, setup: bool = True) -> PostgresSaver:
    """
    创建 PostgresSaver 检查点保存器（使用连接池）。

    参数:
        db_uri: 数据库连接字符串
        max_size: 连接池最大连接数
        setup: 是否执行 setup() 创建表结构（首次运行需要）

    返回:
        PostgresSaver 实例

    使用示例:
        checkpointer = get_checkpointer()
        agent = create_agent(model, tools=[...], checkpointer=checkpointer)
    """
    connection_kwargs = {
        "autocommit": True,  # 【必须】关闭隐式事务。因为 setup() 需要执行 CREATE INDEX CONCURRENTLY，该命令不能在事务块内运行
        "prepare_threshold": 0,  # 【推荐】关闭预编译语句。防止连接池在多进程/重启后出现 "Cached plan must not change result type" 报错
        "row_factory": dict_row,  # 【推荐】将查询结果转为字典格式（如 {"thread_id": "xxx"}），方便 LangGraph 底层按字段名读取
    }
    pool = ConnectionPool(
        conninfo=db_uri,
        max_size=max_size,  # 连接池最大连接数。限制并发请求数量，保护数据库连接资源
        kwargs=connection_kwargs,
    )

    checkpointer = PostgresSaver(pool)
    if setup:
        checkpointer.setup()  # 首次运行必须调用，创建 checkpoint 表结构

    return checkpointer


def example_1():
    """
    示例 1：检查点持久化 - PostgresSaver

    目标：掌握使用 PostgresSaver 实现对话状态持久化
    知识点：
      - PostgresSaver 在 PostgreSQL 中持久化检查点
      - 使用 thread_id 区分不同对话
      - 中断后恢复对话状态
    """
    print("\n===== 示例 1：检查点持久化 - PostgresSaver =====")

    from langchain.agents import create_agent
    from langchain.tools import tool

    # 定义工具
    @tool
    def get_user_info(user_id: str) -> str:
        """
        查询用户信息。

        参数:
            user_id: 用户 ID

        返回:
            用户详细信息
        """
        user_db = {
            "u001": {"name": "张三", "age": 30, "city": "北京", "level": "VIP"},
            "u002": {"name": "李四", "age": 25, "city": "上海", "level": "普通会员"},
            "u003": {"name": "王五", "age": 35, "city": "深圳", "level": "黄金会员"},
        }
        user = user_db.get(user_id, {})
        if user:
            return f"姓名: {user['name']}, 年龄: {user['age']}, 城市: {user['city']}, 等级: {user['level']}"
        return f"未找到用户 {user_id}"

    @tool
    def get_order_history(user_id: str, limit: int = 5) -> str:
        """
        查询用户的历史订单。

        参数:
            user_id: 用户 ID
            limit: 返回订单数量限制

        返回:
            订单历史列表
        """
        orders_db = {
            "u001": [
                {"order_id": "ORD1001", "product": "iPhone 15", "amount": 7999, "date": "2024-01-10"},
                {"order_id": "ORD1002", "product": "AirPods Pro", "amount": 1999, "date": "2024-02-15"},
                {"order_id": "ORD1003", "product": "MacBook Air", "amount": 9999, "date": "2024-03-20"},
            ],
            "u002": [
                {"order_id": "ORD2001", "product": "iPad Air", "amount": 4999, "date": "2024-01-20"},
            ],
        }
        orders = orders_db.get(user_id, [])
        if not orders:
            return f"用户 {user_id} 暂无订单记录"

        results = []
        for order in orders[:limit]:
            results.append(f"订单 {order['order_id']}: {order['product']} - ¥{order['amount']} ({order['date']})")
        return "\n".join(results)

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 初始化 PostgresSaver 检查点保存器（使用连接池）
    checkpointer = get_checkpointer()

    # 创建带持久化的 Agent
    agent = create_agent(
        model=model,
        tools=[get_user_info, get_order_history],
        system_prompt="你是一个电商客服助手，帮助用户查询个人信息和订单历史。",
        checkpointer=checkpointer,  # 直接传入 checkpointer
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：create_agent 内部封装 StateGraph 详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangChain v1 的高层 Agent API，内部封装了 StateGraph。
    #
    # ┌─────────────────────────────────────────────────┐
    # │         create_agent 内部的 StateGraph          │
    # │                                                 │
    # │    START                                        │
    # │      │                                          │
    # │      ▼                                          │
    # │  ┌──────────┐                                   │
    # │  │  agent   │  ← 模型调用节点                    │
    # │  │ (节点)   │    - 调用 LLM                      │
    # │  └──────────┘    - 决定是否调用工具               │
    # │      │                                          │
    # │      ▼                                          │
    # │  ┌──────────────────────┐                       │
    # │  │ should_continue?     │  ← 条件路由            │
    # │  │ (条件边)             │    - 有 tool_calls     │
    # │  └──────────────────────┘      → tools          │
    # │      │                      - 无 tool_calls     │
    # │      │                        → END             │
    # │      ├──── 有工具调用 ────▶ tools 节点           │
    # │      └─────────────────────────────────         │
    # │      └──── 无工具调用 ────▶ END                  │
    # │      │                                          │
    # │      ▼                                          │
    # │  ┌──────────┐                                   │
    # │  │  tools   │  ← 工具执行节点                    │
    # │  │ (节点)   │    - 执行 tool_calls               │
    # │  └──────────┘    - 结果追加到 messages           │
    # │      │                                          │
    # │      ▼                                          │
    # │  ┌──────────┐                                   │
    # │  │  agent   │  ← 循环回 agent（ReAct 循环）      │
    # │  └──────────┘                                   │
    # │      │                                          │
    # │      ... (循环直到无工具调用)                    │
    # │      │                                          │
    # │      ▼                                          │
    # │    END                                          │
    # │                                                 │
    # └─────────────────────────────────────────────────┘
    #
    # 内部状态定义：
    #   class AgentState(TypedDict):
    #       messages: Annotated[list[Message], add_messages]
    #
    # 内部节点名（固定）：
    #   "agent" → 模型调用节点（这就是 interrupt_before=["agent"] 的来源）
    #   "tools" → 工具执行节点（这就是 interrupt_before=["tools"] 的来源）
    #
    # ReAct 循环：
    #   Reason（agent 思考）→ Act（tools 执行）→ Observe（agent 观察结果）
    #   循环直到 agent 不再调用工具，直接回复用户
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 如果用 StateGraph 手动实现 create_agent：
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    #   from langgraph.graph import StateGraph, START, END
    #   from langgraph.graph.message import add_messages
    #
    #   class AgentState(TypedDict):
    #       messages: Annotated[list[Message], add_messages]
    #
    #   def agent_node(state):
    #       response = model.invoke(state["messages"])
    #       return {"messages": [response]}
    #
    #   def tools_node(state):
    #       tool_calls = state["messages"][-1].tool_calls
    #       # 执行工具，返回 ToolMessage...
    #       return {"messages": tool_messages}
    #
    #   def should_continue(state):
    #       if state["messages"][-1].tool_calls:
    #           return "tools"
    #       return END
    #
    #   builder = StateGraph(AgentState)
    #   builder.add_node("agent", agent_node)
    #   builder.add_node("tools", tools_node)
    #   builder.add_edge(START, "agent")
    #   builder.add_conditional_edges("agent", should_continue)
    #   builder.add_edge("tools", "agent")
    #   graph = builder.compile(checkpointer=checkpointer)
    #
    #   # ↑ 这 15+ 行代码 = create_agent 的 1 行代码
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # create_agent vs StateGraph 对比：
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # ┌──────────────────┬─────────────────────────┬─────────────────────────┐
    # │                  │ StateGraph（手动构建）    │ create_agent（预构建）  │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 代码量            │ ~15-30 行                │ 1 行                    │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 控制粒度          │ 细粒度，完全自定义         │ 粗粒度，开箱即用           │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 节点              │ 自定义任意节点名          │ 固定: "agent", "tools"  │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 状态              │ 自定义任意状态字段         │ 固定: messages          │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 路由逻辑          │ 自定义条件函数            │ 固定: ReAct 循环        │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 适用场景          │ 自定义工作流、审批流程     │ Agent 对话、工具调用     │
    # ├──────────────────┼─────────────────────────┼─────────────────────────┤
    # │ 学习曲线          │ 陡峭                     │ 平缓                    │
    # └──────────────────┴─────────────────────────┴─────────────────────────┘
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 课程设计逻辑：
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    #   Lesson 11-12: StateGraph（先学底层原理）
    #       ↓ 理解了图结构、节点、边、状态管理
    #
    #   Lesson 13: create_agent（再学高层 API）
    #       ↓ 知道它不是魔法，就是预构建的 StateGraph
    #
    #   未来实战:
    #       ↓ 根据需求选择
    #       - 简单 Agent → create_agent（快速）
    #       - 复杂工作流 → StateGraph（灵活）
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 定义配置（包含 thread_id）
    # thread_id 用于区分不同的对话会话
    config = {"configurable": {"thread_id": "session-1"}, "callbacks": [langfuse_handler]}

    # 第一轮对话
    print("\n--- 第一轮对话 ---")
    result1 = agent.invoke(
        {"messages": [("user", "帮我查询用户 u001 的信息")]},
        config=config,
    )
    print(f"AI: {result1['messages'][-1].content}")

    # 第二轮对话（使用相同的 thread_id，Agent 会记住之前的上下文）
    print("\n--- 第二轮对话（相同 thread_id，自动恢复上下文）---")
    result2 = agent.invoke(
        {"messages": [("user", "他的订单有哪些？")]},
        config=config,
    )
    print(f"AI: {result2['messages'][-1].content}")

    # 新对话（使用不同的 thread_id）
    print("\n--- 新对话（不同 thread_id，独立上下文）---")
    new_config = {"configurable": {"thread_id": "session-2"}, "callbacks": [langfuse_handler]}
    result3 = agent.invoke(
        {"messages": [("user", "他的订单有哪些？")]},
        config=new_config,
    )
    print(f"AI: {result3['messages'][-1].content}")


def example_2():
    """
    示例 2：流式输出 - astream

    目标：掌握 LangGraph 的流式输出能力
    知识点：
      - stream() 同步流式
      - stream_mode 参数详解
      - 实时获取生成内容
    """
    print("\n===== 示例 2：流式输出 - astream =====")

    from langchain.agents import create_agent
    from langchain.tools import tool

    @tool
    def write_essay(topic: str) -> str:
        """
        根据主题写一篇文章摘要。

        参数:
            topic: 文章主题

        返回:
            文章摘要内容
        """
        essay_db = {
            "人工智能": (
                "人工智能（AI）是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。\n"
                "近年来，深度学习技术的突破使 AI 在图像识别、自然语言处理和游戏等领域取得了显著成就。\n"
                "当前，大语言模型（LLM）正在改变人机交互方式，成为生产力的重要工具。\n"
                "未来，AI 将在医疗、教育、交通等领域发挥更大作用。"
            ),
            "气候变化": (
                "气候变化是当今世界面临的最大挑战之一。\n"
                "全球变暖导致极端天气频发、海平面上升和生态系统破坏。\n"
                "国际社会正在通过减少碳排放、发展可再生能源等方式应对这一挑战。\n"
                "每个人的行动都对减缓气候变化有重要意义。"
            ),
        }
        return essay_db.get(topic, f"关于 '{topic}' 的摘要：这是一个重要的话题，值得深入研究和讨论。")

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.5)

    # 创建 Agent
    agent = create_agent(
        model=model,
        tools=[write_essay],
        system_prompt="你是一个写作助手，帮助用户撰写文章摘要。",
    )

    # 同步流式输出
    print("\n--- 同步流式输出 ---")
    print("用户: 帮我写一篇关于人工智能的摘要")
    print("\nAI: ", end="", flush=True)

    # 使用 stream() 方法进行流式输出
    # stream_mode="messages" 按 token 流式输出（真正的逐字显示）
    first_chunk = True  # 标记是否是第一个 chunk
    for chunk in agent.stream(
        {"messages": [("user", "帮我写一篇关于人工智能的摘要")]},
        stream_mode="messages",
        config={"callbacks": [langfuse_handler]},
    ):
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：stream_mode="messages"
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # stream_mode 参数决定流式输出的粒度：
        #
        #   "values"     → 每次输出完整的状态快照（默认）
        #   "updates"    → 每次输出状态的增量更新
        #   "messages"   → 按 token 流式输出（真正的逐字显示）
        #   "debug"      → 输出调试信息
        #
        # "messages" 模式最适合前端实时显示，因为它是逐字推送的。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if first_chunk:
            print(f"\n\nchunk: {chunk}")
            first_chunk = False

        msg = chunk[0]
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：chunk["data"][0] 访问模式
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 在 stream_mode="messages" 模式下，chunk 的结构是：
        #
        #   {
        #     "data": [message_object],    # 消息对象列表
        #     "event": "on_chat_model_stream",
        #     "metadata": {...}
        #   }
        #
        # chunk["data"] 是一个列表，包含一个消息对象。
        # chunk["data"][0] 取出第一个（也是唯一一个）消息对象。
        # 然后通过 msg.content 获取实际的文本内容。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if msg.content:
            print(msg.content, end="", flush=True)

    print("\n\n--- 流式输出完成 ---")

    # 使用 stream_mode="messages" 获取更细粒度的流
    print("\n--- 使用 messages 模式的流式输出 ---")
    print("用户: 写一下气候变化的摘要")
    print("\nAI: ", end="", flush=True)

    first_chunk = True  # 标记是否是第一个 chunk
    for chunk in agent.stream(
        {"messages": [("user", "写一下气候变化的摘要")]},
        stream_mode="messages",
        version="v2",
        config={"callbacks": [langfuse_handler]},
    ):
        if first_chunk:
            print(f"\n\nchunk: {chunk}")
            first_chunk = False

        msg = chunk["data"][0]
        if msg.content:
            print(msg.content, end="", flush=True)

    print("\n\n--- messages 模式流式输出完成 ---")


def example_3():
    """
    示例 3：事件流 - astream_events

    目标：掌握使用事件流监控 Agent 执行过程
    知识点：
      - astream_events() 方法
      - 不同类型的事件处理
      - 实时监控工具调用和模型输出
    """
    print("\n===== 示例 3：事件流 - astream_events =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    import asyncio

    @tool
    def analyze_data(metric: str, region: str) -> str:
        """
        分析指定地区的业务指标数据。

        参数:
            metric: 指标名称（如 revenue、orders、users）
            region: 地区名称

        返回:
            数据分析结果
        """
        data_db = {
            ("revenue", "华东"): {"value": 1500000, "growth": 15.5, "rank": 1},
            ("revenue", "华南"): {"value": 1200000, "growth": 12.3, "rank": 2},
            ("orders", "华东"): {"value": 3200, "growth": 18.2, "rank": 1},
            ("orders", "华南"): {"value": 2800, "growth": 14.5, "rank": 2},
            ("users", "华东"): {"value": 50000, "growth": 22.1, "rank": 1},
            ("users", "华南"): {"value": 42000, "growth": 19.8, "rank": 2},
        }
        key = (metric, region)
        data = data_db.get(key)
        if data:
            return f"{region}地区 {metric} 指标: 值={data['value']}, 增长率={data['growth']}%, 排名=第{data['rank']}名"
        return f"暂无法查询 {region} 地区的 {metric} 指标数据"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建数据分析 Agent
    agent = create_agent(
        model=model,
        tools=[analyze_data],
        system_prompt="你是一个数据分析助手，帮助用户分析业务指标。",
    )

    # 使用 asyncio.run 运行异步事件流
    async def run_event_stream():
        """运行事件流监控"""
        print("\n--- 事件流监控开始 ---")
        print("用户: 分析一下华东地区的 revenue 指标")
        print("\n[事件流输出]")
        print("-" * 50)

        # 使用 astream_events 监控执行过程
        first_event = True  # 标记是否是第一个 event
        async for event in agent.astream_events(
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 代码解释：astream_events() 异步方法
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # astream_events() 是 LangGraph/LangChain 提供的异步事件流方法。
            #
            # 与 stream() 的对比：
            #   stream()        → 同步方法，输出图状态变化
            #   astream_events() → 异步方法，输出底层执行事件
            #
            # astream_events() 能捕获更细粒度的事件：
            #   - 模型开始/结束/流式输出
            #   - 工具开始/结束
            #   - 链开始/结束
            #   - 等等...
            #
            # 必须使用 async for 遍历，需要 async/await 环境。
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            {"messages": [("user", "帮我分析一下华东地区的 revenue 指标")]},
            version="v2",
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 代码解释：version="v2" 参数
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # astream_events() 的 version 参数指定事件格式的版本。
            #
            #   "v1" → 旧版事件格式（已废弃）
            #   "v2" → 新版事件格式（推荐使用）
            #
            # v2 版本的事件结构更一致、更清晰：
            #   {
            #     "event": "on_chat_model_stream",
            #     "name": "ChatModel",
            #     "data": {"chunk": ...},
            #     "metadata": {...}
            #   }
            #
            # 始终使用 version="v2"，除非有兼容旧代码的需求。
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            config={"callbacks": [langfuse_handler]},
        ):
            if first_event:
                print(f"\n完整内容: {event}")
                first_event = False

            event_type = event.get("event", "")
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 代码解释：事件类型字符串
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # event_type 是事件的核心标识，常见类型包括：
            #
            #   "on_chain_start"     → 链（节点）开始执行
            #   "on_chain_end"       → 链（节点）执行完成
            #   "on_chain_error"     → 链执行出错
            #
            #   "on_chat_model_start" → 模型开始生成
            #   "on_chat_model_stream" → 模型流式输出中
            #   "on_chat_model_end"    → 模型生成完成
            #
            #   "on_tool_start"   → 工具开始执行
            #   "on_tool_end"     → 工具执行完成
            #   "on_tool_error"   → 工具执行出错
            #
            #   "on_retriever_start" → 检索器开始
            #   "on_retriever_end"   → 检索器完成
            #
            # 通过监听这些事件，可以实时了解 Agent 的执行进度。
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            event_name = event.get("name", "")
            event_data = event.get("data", {})

            # 处理不同事件类型
            if event_type == "on_chain_start":
                print(f"[开始] 节点: {event_name}")

            elif event_type == "on_chain_end":
                print(f"[完成] 节点: {event_name}")

            elif event_type == "on_chat_model_start":
                print(f"[模型] 开始生成回复...")

            elif event_type == "on_chat_model_stream":
                # 获取流式文本
                chunk = event_data.get("chunk", {})
                if hasattr(chunk, "content") and chunk.content:
                    print(chunk.content, end="", flush=True)

            elif event_type == "on_tool_start":
                tool_input = event_data.get("input", {})
                print(f"\n[工具] 调用: {event_name}, 参数: {tool_input}")

            elif event_type == "on_tool_end":
                tool_output = event_data.get("output", {})
                if hasattr(tool_output, "content"):
                    print(f"[工具] 输出: {tool_output.content[:100]}...")

        print("\n" + "-" * 50)
        print("--- 事件流监控结束 ---")

    # 运行异步事件流
    asyncio.run(run_event_stream())


def example_4():
    """
    示例 4：实时更新 - 中断与恢复

    目标：掌握 LangGraph 的中断和恢复机制
    知识点：
      - interrupt_before / interrupt_after
      - 人工审批流程
      - 修改状态后继续执行
    """
    print("\n===== 示例 4：实时更新 - 中断与恢复 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    from langchain.messages import ToolMessage

    @tool
    def get_user_email(user_id: str) -> str:
        """
        查询用户邮箱。

        参数:
            user_id: 用户 ID

        返回:
            用户邮箱地址
        """
        email_db = {
            "u001": "zhangsan@example.com",
            "u002": "lisi@example.com",
        }
        return email_db.get(user_id, f"未找到用户 {user_id} 的邮箱")

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 初始化 PostgresSaver 检查点保存器（使用连接池）
    checkpointer = get_checkpointer()

    # 创建带中断的 Agent
    agent = create_agent(
        model=model,
        tools=[get_user_email],
        system_prompt="你是一个客服助手，可以查询用户邮箱。",
        checkpointer=checkpointer,
        interrupt_before=["tools"],
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：interrupt_before=["tools"] 与 create_agent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # interrupt_before 参数指定在哪些节点执行前中断。
    #
    # 在 create_agent 中，内部节点名是固定的：
    #   "agent" → 模型调用节点
    #   "tools" → 工具执行节点
    #
    # interrupt_before=["tools"] 的含义：
    #   在工具执行前中断，等待外部干预（如人工审批）。
    #
    # 典型应用场景：
    #   - 敏感操作（发邮件、删数据）前需要人工确认
    #   - 审批流程中需要上级批准
    #   - 高风险操作需要二次验证
    #
    # 中断后的恢复流程：
    #   1. agent.invoke() 执行到工具前中断，状态保存到 checkpoint
    #   2. 检查即将执行的工具和参数（从返回的 messages 中获取）
    #   3. 人工审批：输入 y 继续，输入 n 取消
    #   4. agent.invoke(None, config) 继续执行（传入 None 表示恢复）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 定义配置（包含 thread_id）
    config = {"configurable": {"thread_id": "interrupt-1"}, "callbacks": [langfuse_handler]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 阶段 1：发送邮件请求，执行到工具前中断
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 阶段 1：发送邮件请求 ---")

    result1 = agent.invoke(
        {"messages": [("user", "查询用户 u001 邮箱'")]},
        config=config,
    )

    # 检查最后一条消息，应该是 AIMessage 包含工具调用意图
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：中断时的状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 当 interrupt_before=["tools"] 触发中断时：
    #   - result1['messages'] 的最后一条是 AIMessage
    #   - AIMessage 包含 tool_calls（即将执行的工具调用信息）
    #   - 工具尚未执行，只是模型决定要调用
    #   - 状态已保存到 PostgreSQL checkpoint
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    last_msg = result1["messages"][-1]
    print(f"\n[中断] Agent 已决定执行操作，等待审批...")
    print(f"[状态] 最后消息类型: {type(last_msg).__name__}")

    # 检查是否有工具调用意图
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        print("\n[即将执行的工具]:")
        for tool_call in last_msg.tool_calls:
            tool_name = tool_call.get("name", "未知")
            tool_args = tool_call.get("args", {})
            print(f"  - 工具名: {tool_name}")
            print(f"  - 参数: {tool_args}")

            # 特殊处理 send_email 工具，显示详细信息
            if tool_name == "send_email":
                print(f"\n  📧 邮件详情:")
                print(f"     收件人: {tool_args.get('recipient', '未知')}")
                print(f"     主题: {tool_args.get('subject', '未知')}")
                print(f"     正文: {tool_args.get('body', '未知')[:50]}...")
    else:
        print("[警告] 没有检测到工具调用意图")
        print(f"[消息内容] {last_msg.content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 阶段 2：人工审批
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 阶段 2：人工审批 ---")
    print("系统: 以上操作即将执行，请确认是否继续...")

    # 等待用户输入
    user_input = input("请输入 y 确认执行，输入 n 取消: ").strip().lower()

    if user_input == "y":
        print("\n[审批结果] ✓ 已确认，继续执行...")

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 阶段 3：继续执行（传入 None 表示恢复中断的状态）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 关键点：agent.invoke(None, config)
        #   - None 表示不添加新消息，只恢复中断的状态
        #   - config 必须与之前相同（相同的 thread_id）
        #   - Agent 从 checkpoint 恢复，继续执行 tools 节点
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print("\n--- 阶段 3：继续执行 ---")
        result2 = agent.invoke(None, config=config)

        # 打印最终结果
        final_msg = result2["messages"][-1]
        print(f"\n[执行完成] 最终消息类型: {type(final_msg).__name__}")
        print(f"[AI 回复] {final_msg.content}")

        # 查看完整的消息历史
        print("\n--- 完整对话历史 ---")
        for i, msg in enumerate(result2["messages"]):
            msg_type = msg.type if hasattr(msg, "type") else type(msg).__name__
            if hasattr(msg, "content"):
                content_preview = msg.content[:80] if msg.content else "(空)"
            else:
                content_preview = str(msg)[:80]
            # 如果是 AIMessage 且有 tool_calls，显示工具调用信息
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tools_info = [tc["name"] for tc in msg.tool_calls]
                print(f"  [{i+1}] {msg_type}: {content_preview} [工具调用: {tools_info}]")
            else:
                print(f"  [{i+1}] {msg_type}: {content_preview}")

    elif user_input == "n":
        print("\n[审批结果] ✗ 已取消，操作未执行")
        print("[说明] 状态仍保存在 checkpoint 中，可以稍后恢复")

        # 可选：显示如何手动修改状态或清除
        print("\n--- 当前保存的状态 ---")
        state = agent.get_state(config)
        print(f"当前对话消息数: {len(state.values.get('messages', []))}")
        print(f"下一步将执行: {state.next}")

    else:
        print(f"\n[审批结果] 无效输入 '{user_input}'，操作未执行")


def example_5():
    """
    示例 5：检查点持久化 - 程序重启后恢复

    目标：演示 checkpoint 持久化的真实价值
    知识点：
      - 程序中断后状态保存在 PostgreSQL
      - 重启程序可以恢复到中断点
      - get_state() 检查当前状态
      - 从中断点继续执行
    """
    print("\n===== 示例 5：检查点持久化 - 程序重启后恢复 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：checkpoint 持久化的真实价值
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景：
    #   1. 第一次运行程序，执行到 interrupt_before=["tools"] 中断点
    #   2. 用户此时不输入，直接关闭程序（Ctrl+C 或关闭终端）
    #   3. 状态已保存在 PostgreSQL checkpoint 中
    #   4. 重启程序，从 checkpoint 恢复，继续等待用户审批
    #
    # 这展示了 checkpoint 的核心价值：
    #   - 状态不会因为程序重启而丢失
    #   - 长时间运行的流程可以在中断后恢复
    #   - 适合需要人工审批、跨天处理的工作流
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @tool
    def transfer_money(recipient: str, amount: float) -> str:
        """
        转账给用户。

        参数:
            recipient: 收款人账户
            amount: 转账金额

        返回:
            转账结果
        """
        # 模拟转账
        print(f"\n  >>> [模拟转账] 收款人: {recipient}")
        print(f"  >>> [模拟转账] 金额: ¥{amount}")
        return f"已成功转账 ¥{amount} 给 {recipient}"

    @tool
    def get_account_balance(user_id: str) -> str:
        """
        查询账户余额。

        参数:
            user_id: 用户 ID

        返回:
            账户余额
        """
        balance_db = {
            "u001": 10000.00,
            "u002": 5000.00,
        }
        balance = balance_db.get(user_id, 0.0)
        return f"用户 {user_id} 的账户余额为 ¥{balance}"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 初始化 PostgresSaver 检查点保存器（使用连接池）
    checkpointer = get_checkpointer()

    # 创建带中断的 Agent（在工具执行前中断） 
    agent = create_agent(
        model=model,
        tools=[transfer_money, get_account_balance],
        system_prompt="你是一个银行客服助手，可以查询余额和转账。",
        checkpointer=checkpointer,
        interrupt_before=["tools"],  # 在工具执行前中断，等待人工审批
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 关键：使用固定的 thread_id，这样重启后可以恢复
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    THREAD_ID = "bank-transfer-session1"
    config = {"configurable": {"thread_id": THREAD_ID}, "callbacks": [langfuse_handler]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 步骤 1：检查是否有已保存的状态（可能是上次中断的）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    state = agent.get_state(config)
    print(f"\n--- 步骤 1：检查是否有已保存的状态 ---\n{state}")
    if state.values and state.values.get("messages"):
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：state 结构
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # state.values → 当前保存的状态值（messages 等）
        # state.next → 下一步要执行的节点（如果是中断状态，会显示 ["tools"]）
        # state.created_at → 状态创建时间
        # state.config → 配置信息
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        print(f"[发现已保存的状态]")
        print(f"  - 消息数: {len(state.values.get('messages', []))}")
        print(f"  - 下一步: {state.next}")
        print(f"  - 状态时间: {state.created_at}")

        # 检查是否在中断状态（next 包含 "tools"）
        if state.next and "tools" in state.next:
            print("\n[检测到中断状态] 程序上次在工具执行前中断")

            # 获取最后一条消息，查看即将执行的工具
            last_msg = state.values["messages"][-1]
            print(f"\n[即将执行的操作]:")
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                for tool_call in last_msg.tool_calls:
                    tool_name = tool_call.get("name", "未知")
                    tool_args = tool_call.get("args", {})
                    print(f"  - 工具: {tool_name}")
                    print(f"  - 参数: {tool_args}")

                    if tool_name == "transfer_money":
                        print(f"\n  💰 转账详情:")
                        print(f"     收款人: {tool_args.get('recipient', '未知')}")
                        print(f"     金额: ¥{tool_args.get('amount', 0)}")

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 步骤 2：恢复执行（从 checkpoint 继续）
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            print("\n--- 步骤 2：恢复执行 ---")
            print("系统: 以上操作是上次中断的，请确认是否继续...")

            user_input = input("请输入 y 确认执行，输入 n 取消，输入 c 清除状态: ").strip().lower()

            if user_input == "y":
                print("\n[恢复执行] 继续执行上次中断的操作...")
                result = agent.invoke(None, config=config)  # None = 恢复中断状态

                final_msg = result["messages"][-1]
                print(f"\n[执行完成] {final_msg.content}")

            elif user_input == "n":
                print("\n[取消执行] 操作已取消，状态仍保留")

            elif user_input == "c":
                print("\n[清除状态] 正在清除保存的状态...")
                # 清除当前 thread_id 的状态
                agent.update_state(config, {"messages": []})
                print("状态已清除，下次运行将从头开始")

            else:
                print(f"\n[无效输入] '{user_input}'，状态保留")

        else:
            print("\n[状态已完成] 上次的对话已完成，开始新对话")
            # 开始新对话
            start_new_conversation(agent, config)

    else:
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 没有已保存的状态，开始新对话
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print("[没有已保存的状态] 开始新对话")
        start_new_conversation(agent, config)


def start_new_conversation(agent, config):
    """开始新对话，演示中断后重启恢复"""
    from langfuse.langchain import CallbackHandler

    print("\n--- 新对话：转账请求 ---")
    print("用户: 给用户 u002 转账 500 元")

    result1 = agent.invoke(
        {"messages": [("user", "给用户 u002 转账 500 元")]},
        config=config,
    )

    last_msg = result1["messages"][-1]
    print(f"\n[中断] Agent 已决定执行操作，等待审批...")

    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        print("\n[即将执行的工具]:")
        for tool_call in last_msg.tool_calls:
            tool_name = tool_call.get("name", "未知")
            tool_args = tool_call.get("args", {})
            print(f"  - 工具: {tool_name}")
            print(f"  - 参数: {tool_args}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示：此时不等待用户输入，而是告诉用户可以关闭程序
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 60)
    print("【演示场景】")
    print("现在程序已中断，状态保存在 PostgreSQL checkpoint 中。")
    print("你可以：")
    print("  1. 按 Ctrl+C 关闭程序")
    print("  2. 重新运行这个示例（main(5)）")
    print("  3. 程序会自动检测到中断状态，恢复执行")
    print("=" * 60)

    # 实际等待用户输入（演示时可以不输入直接关闭）
    user_input = input("\n或者现在就输入 y 确认执行: ").strip().lower()

    if user_input == "y":
        print("\n[继续执行]...")
        result2 = agent.invoke(None, config=config)
        print(f"[执行完成] {result2['messages'][-1].content}")
    else:
        print("\n[状态已保存] 下次运行程序时会检测到中断状态")


def main(example_number: int):
    """
    运行指定的示例

    参数:
        example_number: 示例编号（1-6）
    """
    print("=" * 60)
    print("第十三课：LangGraph 持久化与流式")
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
        print(f"错误：示例编号 {example_number} 不存在，请选择 1-5")


if __name__ == "__main__":
    # 修改这里的数字来运行不同的示例（1-6）
    main(5)
