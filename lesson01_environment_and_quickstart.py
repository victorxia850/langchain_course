"""
第一课：环境搭建与快速入门
=========================
模块：1.1
目标：创建第一个 LangChain Agent，掌握核心概念
知识点：
  - 环境配置与初始化
  - 模型初始化（init_chat_model）
  - Agent 创建与调用
  - 工具定义与使用
  - Langfuse 回调追踪
"""

# pip install -U langchain
# OpenAI API 配置
# OPENAI_API_KEY=
# OPENAI_API_BASE=https://ark.cn-beijing.volces.com/api/coding/v3

# # OPENAI_API_KEY=
# # OPENAI_API_BASE=https://coding.dashscope.aliyuncs.com/v1


# LANGFUSE_SECRET_KEY="sk-lf-de3db398-f41f-46cd-9d39-08b1725e8dcd"
# LANGFUSE_PUBLIC_KEY="pk-lf-7d926b8b-a829-457e-9d87-1115d948c82a"
# LANGFUSE_BASE_URL="http://localhost:3000"


from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.agents import create_agent
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

langfuse_handler = CallbackHandler()
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CallbackHandler：Langfuse 回调处理器
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Langfuse 是一个开源的 LLM 观测平台（类似 LangSmith），可以：
#   - 记录每次 LLM 调用的输入/输出
#   - 追踪工具调用链和耗时
#   - 分析 Agent 的执行路径
#
# 使用方式：
#   1. 部署 Langfuse 服务（或注册云服务）
#   2. 配置环境变量：LANGFUSE_PUBLIC_KEY,
#      LANGFUSE_SECRET_KEY, LANGFUSE_HOST
#   3. 创建 CallbackHandler 并传入 invoke() 的 config
#
# 没有 Langfuse 也没关系：
#   - Agent 完全不受影响，正常运行
#   - 只是没有外部监控和追踪
#   - 可以直接删除 langfuse_handler 相关代码
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# Python 数据类型 & 符号速查表
# 圆括号 () → 元组
# 方括号 [] → 列表
# 大括号 {} → 字典
# 单词括号 类名() → 对象

# 类型        标志符号    样子示例                      可修改    访问方式
# list 列表    [] 中括号   [1, "a", obj]                 可改      [索引] 仅数字下标
# tuple 元组   () 小括号   (1, "a", obj)                 不可改    [索引] 仅数字下标
# dict 字典    {} 大括号   {"k":v, "name":"x"}           可改      [键] / .get()
# object 对象  类名()      AIMessageChunk(a=1,b=2)       通常可改  .属性名

# 字典示例：results = news_db.get(keyword, ["暂无相关新闻"])


def example_1():
    """
    示例 1：最简单的 Agent - Hello World

    目标：创建一个能回答简单问题的 Agent
    知识点：
      - 初始化大模型
      - 创建基础 Agent
      - 调用 Agent 并获取结果
    """
    print("\n===== 示例 1：最简单的 Agent =====")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai")
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # init_chat_model：初始化聊天模型
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 返回 BaseChatModel 实例。
    #
    # 参数：
    #   - 第一个参数：模型名称
    #   - model_provider：API 提供商
    #     "openai" 表示使用 OpenAI 兼容的 API 格式
    #     豆包、通义千问等都支持这个格式
    #   - temperature：控制输出随机性
    #     0=完全确定  1=最大创意
    #   - max_tokens：最大输出长度
    #   - timeout：API 超时（秒）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    agent = create_agent(
        model=model,
        system_prompt="你是一个友好的助手，用简洁的方式回答问题。",
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # create_agent：创建 Agent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangChain 对 LangGraph 的高层封装，内部调用
    # create_react_agent。自动处理以下逻辑：
    #
    #   1. 工具绑定：model.bind_tools(tools)
    #   2. System Prompt 注入：在消息前插入
    #      SystemMessage
    #   3. ReAct 循环：Reason → Act → Observe
    #   4. 消息状态管理：自动维护对话历史
    #   5. 结构化输出：response_format 参数
    #   6. 中间件和回调：集成 LangGraph 执行
    #
    # system_prompt 参数：
    #   定义 Agent 的行为和角色
    #   内部会在消息列表最前面插入 SystemMessage
    #
    # 等价代码对比：
    #   # create_agent（1行）
    #   agent = create_agent(model, tools=[search],
    #       system_prompt="你是助手")
    #
    #   # 手动实现（约15行）
    #   from langgraph.prebuilt import create_react_agent
    #   graph = create_react_agent(
    #       model.bind_tools([search]))
    #   # 还需手动拼接 system_prompt ...
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    result = agent.invoke(
        {"messages": [("user", "你好，请介绍一下 LangChain")]},
        config={"callbacks": [langfuse_handler]},
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # agent.invoke()：调用 Agent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # 输入格式: {"messages": [...]}
    #   一个字典，包含消息列表
    #   消息写法:
    #     [("user", "你好")]      ← 简写元组
    #     [HumanMessage("你好")]  ← 消息类
    #   常见角色:
    #     "user"/"human"   → 用户消息
    #     "system"         → 系统消息
    #     "assistant"/"ai" → AI 回复
    #     "tool"           → 工具返回
    #
    # 输出格式: {"messages": [...]}
    #   同样是一个字典，包含完整对话历史
    #   包括工具调用记录
    #
    # 获取 AI 回复:
    #   result["messages"][-1].content
    #     [-1]     → 最后一条（最新回复）
    #     .content → 消息文本
    #
    # 为什么是 {"messages":[...]} 而不是字符串？
    #   LangGraph Agent 内部维护状态图（State Graph），
    #   "messages" 是状态核心字段。
    #   这种设计天然支持多轮对话、工具调用等。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # config={"callbacks": [...]}
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # config 全名: RunnableConfig
    # LangChain/LangGraph 的统一运行时配置。
    # 控制 Agent 的执行环境，而非输入数据。
    #
    # 常用配置项:
    #
    #   1. callbacks - 回调处理器列表
    #      → 追踪执行（工具调用、模型调用、耗时）
    #      → 不传也可以，Agent 仍正常工作
    #
    #   2. configurable - 运行时参数
    #      {"configurable": {"thread_id": "session_001"}}
    #      → thread_id: 会话标识符
    #      → 使用 checkpointer 时决定哪个会话
    #
    #   3. recursion_limit - 递归深度
    #      → 最多执行多少步（防无限循环）
    #      → 默认 25
    #
    # 完整示例:
    #   agent.invoke(
    #       {"messages": [("user", "你好")]},
    #       config={
    #           "callbacks": [langfuse_handler],
    #           "configurable": {"thread_id": "u123"},
    #           "recursion_limit": 25,
    #       },
    #   )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print(f"AI 回复: {result['messages'][-1].content}")


def example_2():
    """
    示例 2：带工具的 Agent - 天气查询

    目标：创建能调用工具的 Agent
    知识点：
      - 使用 @tool 装饰器定义工具
      - 工具列表传递给 Agent
      - Agent 自动选择合适的工具
    """
    print("\n===== 示例 2：带工具的 Agent =====")

    @tool
    def get_weather(city: str) -> str:
        """
        查询指定城市的天气情况。

        参数:
            city: 城市名称，例如 "北京"、"上海"

        返回:
            天气情况的描述字符串
        """
        weather_db = {
            "北京": "晴朗，25°C，适宜出行",
            "上海": "多云，22°C，建议带伞",
            "广州": "阵雨，28°C，注意防雨",
            "深圳": "晴天，30°C，注意防晒",
        }
        return weather_db.get(city, f"抱歉，暂无法查询 {city} 的天气")
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # @tool 装饰器：将函数转为 LangChain Tool
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        #
        # 工作原理：
        #   1. 函数名 → 工具名称
        #      "get_weather" → AI 看到的工具名
        #   2. 函数 docstring → 工具描述
        #      AI 通过它理解工具用途
        #   3. 参数类型注解 → JSON Schema
        #      city: str → {"city": {"type": "string"}}
        #   4. 函数体 → 实际执行的代码
        #
        # 最佳实践：
        #   - 函数名要有意义
        #   - docstring 要清晰描述功能和参数
        #   - 参数类型注解要准确
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai")

    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="你是一个天气助手，帮助用户查询天气信息。",
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # tools=[get_weather]：传入工具列表
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Agent 会自动：
    #   1. 将工具注册给模型（model.bind_tools）
    #   2. 在对话中决定何时调用哪个工具
    #   3. 执行工具并将结果反馈给模型
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    result = agent.invoke(
        {"messages": [("user", "北京的天气怎么样？")]},
        config={"callbacks": [langfuse_handler]},
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Agent 发现用户问天气时，会自动：
    #   1. 调用 get_weather(city="北京")
    #   2. 拿到工具返回结果
    #   3. 生成最终回答
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print(f"AI 回复: {result['messages'][-1].content}")


def example_3():
    """
    示例 3：多工具协作 Agent

    目标：掌握多工具 Agent 的创建和使用
    知识点：
      - 定义多个工具
      - Agent 自动选择合适工具
      - 工具组合使用
    """
    print("\n===== 示例 3：多工具协作 Agent =====")

    @tool
    def calculator(expression: str) -> str:
        """计算数学表达式的结果。"""
        try:
            return f"计算结果: {eval(expression)}"
        except Exception as e:
            return f"计算错误: {e}"

    @tool
    def get_current_time() -> str:
        """获取当前时间。"""
        from datetime import datetime

        return f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

    @tool
    def convert_temperature(value: float, unit: str) -> str:
        """在摄氏度和华氏度之间转换温度。"""
        if unit.upper() == "C":
            return f"{value}°C = {value * 9 / 5 + 32:.1f}°F"
        elif unit.upper() == "F":
            return f"{value}°F = {(value - 32) * 5 / 9:.1f}°C"
        return "错误：单位必须是 'C' 或 'F'"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai")

    agent = create_agent(
        model=model,
        tools=[calculator, get_current_time, convert_temperature],
        system_prompt="""你是一个实用助手，可以帮助用户：
- 进行数学计算
- 查询当前时间
- 转换温度单位

请根据用户的问题，选择合适的工具来帮忙。""",
    )

    print("\n--- 测试 1：数学计算 ---")
    result1 = agent.invoke(
        {"messages": [("user", "计算 25 加 37 乘以 2 等于多少？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"AI 回复: {result1['messages'][-1].content}")

    print("\n--- 测试 2：时间查询 ---")
    result2 = agent.invoke(
        {"messages": [("user", "现在几点了？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"AI 回复: {result2['messages'][-1].content}")

    print("\n--- 测试 3：温度转换 ---")
    result3 = agent.invoke(
        {"messages": [("user", "100 华氏度是多少摄氏度？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"AI 回复: {result3['messages'][-1].content}")


def example_4():
    """
    示例 4：消息类型与对话历史

    目标：理解不同类型的消息及其用法
    知识点：
      - SystemMessage、HumanMessage、AIMessage
      - 构建对话历史
      - 多轮对话
    """
    print("\n===== 示例 4：消息类型与对话历史 =====")

    from langchain.messages import SystemMessage, HumanMessage, AIMessage

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 消息类型
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # SystemMessage   → 系统指令（定义 Agent 行为）
    # HumanMessage    → 用户消息
    # AIMessage       → AI 回复
    # ToolMessage     → 工具返回结果
    #
    # 除了直接写 ("user", "内容") 元组外，
    # 也可以用这些类显式构建消息，更加清晰。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai")

    agent = create_agent(
        model=model,
        system_prompt="你是一个专业的中英翻译助手。",
    )

    print("\n--- 第一轮对话 ---")
    result1 = agent.invoke(
        {
            "messages": [
                SystemMessage("你是一个专业的中英翻译助手。"),
                HumanMessage("请翻译：Hello, World!"),
            ]
        },
        config={"callbacks": [langfuse_handler]},
    )
    print(f"用户: Hello, World!")
    print(f"AI: {result1['messages'][-1].content}")

    print("\n--- 第二轮对话 ---")
    result2 = agent.invoke(
        {
            "messages": [
                SystemMessage("你是一个专业的中英翻译助手。"),
                HumanMessage("请翻译：Hello, World!"),
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                # AIMessage：将上一轮的 AI 回复作为历史传入
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                # 这样 Agent 能看到之前的对话，
                # 做出连续的翻译。
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                AIMessage(result1["messages"][-1].content),
                HumanMessage("再翻译一下：Good morning!"),
            ]
        },
        config={"callbacks": [langfuse_handler]},
    )
    print(f"用户: Good morning!")
    print(f"AI: {result2['messages'][-1].content}")


def example_5():
    """
    示例 5：完整实战项目 - 智能助手

    目标：综合运用所有知识，创建生产级 Agent
    知识点：
      - 完整的工具定义流程
      - 模型参数配置
      - 系统提示词设计
      - 回调追踪
    """
    print("\n===== 示例 5：完整实战项目 - 智能助手 =====")

    @tool
    def search_knowledge_base(query: str, max_results: int = 3) -> str:
        """
        在知识库中搜索相关信息。

        参数:
            query: 搜索关键词
            max_results: 返回结果的最大数量，默认 3 条
        """
        knowledge_base = {
            "langchain": "LangChain 是用于构建 LLM 应用的开源框架。",
            "agent": "Agent 是结合 LLM 和工具的智能代理。",
            "tool": "Tool 是 Agent 可以调用的函数。",
            "rag": "RAG 是检索增强生成技术。",
        }
        results = []
        for key, value in knowledge_base.items():
            if key in query.lower() or query in key:
                results.append(value)
        if results:
            return "\n".join(results[:max_results])
        return f"未找到关于 '{query}' 的相关信息"

    @tool
    def get_weather(city: str) -> str:
        """查询指定城市的当前天气。"""
        weather_db = {
            "北京": "晴朗，25°C，湿度 40%",
            "上海": "多云，22°C，湿度 65%",
            "广州": "阵雨，28°C，湿度 80%",
            "深圳": "晴天，30°C，湿度 70%",
        }
        return weather_db.get(city, f"暂无法查询 {city} 的天气")

    @tool
    def get_current_time() -> str:
        """获取当前日期和时间。"""
        from datetime import datetime

        return f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

    model = init_chat_model(
        "doubao-seed-2.0-lite",
        model_provider="openai",
        temperature=0.5,
        timeout=30,
        max_tokens=500,
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # init_chat_model 带完整参数配置
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # temperature=0.5  → 中等创造性
    # timeout=30       → API 超时 30 秒
    # max_tokens=500   → 最多生成 500 个 token
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    agent = create_agent(
        model=model,
        tools=[search_knowledge_base, get_weather, get_current_time],
        system_prompt="""你是一个多功能智能助手，可以：
- 回答关于 AI 和编程的问题
- 查询天气信息
- 提供当前时间

请根据用户需求，选择合适的工具提供帮助。""",
    )

    print("\n--- 测试 1：知识问答 ---")
    result1 = agent.invoke(
        {"messages": [("user", "什么是 LangChain？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"用户: 什么是 LangChain？")
    print(f"AI: {result1['messages'][-1].content}")

    print("\n--- 测试 2：天气查询 ---")
    result2 = agent.invoke(
        {"messages": [("user", "上海今天天气如何？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"用户: 上海今天天气如何？")
    print(f"AI: {result2['messages'][-1].content}")

    print("\n--- 测试 3：时间查询 ---")
    result3 = agent.invoke(
        {"messages": [("user", "现在几点了？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"用户: 现在几点了？")
    print(f"AI: {result3['messages'][-1].content}")


def main(example_number: int):
    """
    运行指定的示例

    参数:
        example_number: 示例编号（1-5）
    """
    print("=" * 60)
    print("第一课：环境搭建与快速入门")
    print("=" * 60)

    examples = {1: example_1, 2: example_2, 3: example_3, 4: example_4, 5: example_5}

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在，请选择 1-5")


if __name__ == "__main__":
    main(1)
