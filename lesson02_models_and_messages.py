"""
第二课：核心组件 - 模型与消息
=============================
模块：1.2
目标：深入掌握模型配置、消息类型、结构化输出和流式输出
知识点：
  - 模型参数配置（temperature、max_tokens 等）
  - 消息类型详解（SystemMessage、HumanMessage、AIMessage）
  - 结构化输出（Structured Output）
  - 流式输出（Streaming）
  - 工具调用基础（Tool Calling）
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from dataclasses import dataclass
from dotenv import load_dotenv

# 加载环境变量（从 .env 文件）
load_dotenv()

# 初始化 Langfuse 回调处理器（用于追踪和监控）
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：模型参数配置详解

    目标：掌握模型的各种配置参数
    知识点：
      - temperature：控制输出随机性
      - max_tokens：限制输出长度
      - timeout：超时设置
      - 不同参数对输出的影响
    """
    print("\n===== 示例 1：模型参数配置详解 =====")

    # 配置 1：低温（确定性输出，适合精确任务）
    print("\n--- 配置 1：temperature=0（确定性输出）---")
    # model_deterministic = init_chat_model(
    #     "doubao-seed-2.0-lite", model_provider="openai", temperature=0  # 完全确定，每次输出相同
    # )
    # # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # # 代码解释：temperature=0
    # # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # # 控制输出随机性。0=完全确定（每次输出相同），
    # # 适合精确任务（数学、翻译）。
    # # 1=最大创意，适合创意写作。
    # # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # agent1 = create_agent(model=model_deterministic, system_prompt="你是一个数学助手，只返回计算结果，不添加其他内容。")

    # result1 = agent1.invoke({"messages": [("user", "2 + 2 = ?")]}, config={"callbacks": [langfuse_handler]})
    # print(f"回复: {result1['messages'][-1].content}")

    # # 配置 2：高温（创造性输出，适合创意任务）
    # print("\n--- 配置 2：temperature=0.9（创造性输出）---")
    # model_creative = init_chat_model(
    #     "doubao-seed-2.0-lite", model_provider="openai", temperature=0.9  # 高度随机，更有创意
    # )

    # agent2 = create_agent(model=model_creative, system_prompt="你是一个诗人，用诗意的语言回答任何问题。")

    # result2 = agent2.invoke({"messages": [("user", "描述一下春天的景色")]}, config={"callbacks": [langfuse_handler]})
    # print(f"回复: {result2['messages'][-1].content[:200]}...")

    # 配置 3：限制输出长度
    print("\n--- 配置 3：max_tokens=50（限制输出长度）---")
    model_short = init_chat_model(
        "doubao-seed-2.0-lite", model_provider="openai", max_tokens=50, extra_body={"thinking": {"type": "disabled"}}
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：max_tokens=50
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 限制模型输出的最大 token 数量。token 是文本的
    # 基本单位（英文约 1 token = 0.75 词，中文约
    # 1 token = 1.5-2 字）。50 tokens 大约 75-100 个
    # 中文字符。适合控制输出长度，防止模型长篇大论。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    agent3 = create_agent(model=model_short, system_prompt="你是一个简洁的助手，用最简短的语言回答问题。")

    result3 = agent3.invoke(
        {"messages": [("user", "什么是人工智能？")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(result3)
    print(f"回复: {result3['messages'][-1].content}")


def example_2():
    """
    示例 2：消息类型与多轮对话

    目标：深入理解不同类型的消息及其用法
    知识点：
      - SystemMessage：系统指令
      - HumanMessage：用户消息
      - AIMessage：AI 回复（可手动构建）
      - 多轮对话历史管理
    """
    print("\n===== 示例 2：消息类型与多轮对话 =====")

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai")

    # 创建翻译 Agent
    agent = create_agent(model=model, system_prompt="你是一个专业的翻译助手，擅长中英互译。")

    # 第一轮对话
    print("\n--- 第一轮对话 ---")
    result1 = agent.invoke(
        {"messages": [HumanMessage("请翻译：Hello, World!")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"用户: Hello, World!")
    print(f"AI: {result1['messages'][-1].content}")

    # 第二轮对话（手动添加 AI 回复到历史）
    print("\n--- 第二轮对话（使用 AIMessage 构建历史）---")
    result2 = agent.invoke(
        {
            "messages": [
                SystemMessage("你是一个专业的中英翻译助手。"),
                HumanMessage("请翻译：Hello, World!"),
                AIMessage(result1["messages"][-1].content),  # 上一轮的回复
                HumanMessage("再翻译一下：Good morning!"),
            ]
        },
        config={"callbacks": [langfuse_handler]},
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：消息类型
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # SystemMessage: 系统指令，设定 AI 的角色和行为。
    # HumanMessage: 用户发送的消息。
    # AIMessage: AI 的回复，可以手动构建用于维护
    # 对话历史。result1["messages"][-1].content 获取
    # 上一轮 AI 回复的文本内容。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(f"用户: Good morning!")
    print(f"AI: {result2['messages'][-1].content}")

    # 查看完整对话历史
    print("\n--- 完整对话历史 ---")
    for i, msg in enumerate(result2["messages"]):
        print(f"消息 {i+1}: [{msg.type}] {msg.content[:80]}...")


def example_3():
    """
    示例 3：结构化输出（Structured Output）

    目标：让 AI 按照指定格式返回数据
    知识点：
      - 使用 dataclass 定义输出格式
      - response_format 参数
      - 结构化数据的应用场景
    """
    print("\n===== 示例 3：结构化输出 =====")

    # 定义输出格式（使用 dataclass）
    @dataclass
    class WeatherResponse:
        """天气查询的结构化响应格式。"""

        city: str  # 城市名称
        temperature: float  # 温度（摄氏度）
        condition: str  # 天气状况（如：晴朗、多云、雨天）
        suggestion: str  # 出行建议

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：@dataclass
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # @dataclass 是 Python 的装饰器，自动为类生成
    # __init__、__repr__ 等方法。这里定义了一个结构
    # 化的响应格式，LangChain 会将其转换为 JSON Schema
    # 并通过模型的工具调用机制（function calling）要求
    # 模型返回符合格式的 JSON 数据。
    # 也可以用 Pydantic BaseModel 或 TypedDict。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 定义天气工具
    @tool
    def get_weather(city: str) -> str:
        """
        查询指定城市的天气情况。

        参数:
            city: 城市名称

        返回:
            天气描述
        """
        weather_db = {
            "北京": {"temp": 25, "condition": "晴朗"},
            "上海": {"temp": 22, "condition": "多云"},
            "广州": {"temp": 28, "condition": "阵雨"},
            "深圳": {"temp": 30, "condition": "晴天"},
        }
        data = weather_db.get(city, {"temp": 20, "condition": "未知"})
        return f"{city} {data['condition']}，{data['temp']}°C"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.5)

    # 创建带结构化输出的 Agent
    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="你是一个天气助手",
        response_format=WeatherResponse,  # 指定响应格式
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：response_format=WeatherResponse
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 告诉 Agent 必须按照 WeatherResponse dataclass
    # 定义的格式返回数据。LangChain 会将 dataclass 转换
    # 为 JSON Schema，通过模型的 function calling 机制
    # 要求模型返回 JSON 格式数据，并自动解析为 Python 对象。
    # 注意：模型需要支持 function calling。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 调用 Agent
    result = agent.invoke({"messages": [("user", "北京的天气怎么样？")]}, config={"callbacks": [langfuse_handler]})

    # 打印结果
    print(f"用户: 北京的天气怎么样？")
    print(f"AI 回复: {result['messages'][-1].content}")

    # 打印结构化响应
    if "structured_response" in result:
        structured = result["structured_response"]
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：result["structured_response"]
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 当设置了 response_format 后，invoke() 返回的
        # result 字典中会新增 structured_response 键，
        # 其值是解析后的 WeatherResponse 对象。
        # 可以直接访问字段：structured.city、
        # structured.temperature 等。
        # 建议用 if "structured_response" in result: 安全访问。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        print("\n===== 结构化响应 =====")
        print(f"城市: {structured.city}")
        print(f"温度: {structured.temperature}°C")
        print(f"天气: {structured.condition}")
        print(f"建议: {structured.suggestion}")


def example_4():
    """
    示例 4：流式输出（Streaming）

    目标：实现实时输出，提升用户体验
    知识点：
      - stream() 方法
      - 实时显示生成内容
      - 流式输出的应用场景
    """
    print("\n===== 示例 4：流式输出 =====")

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai")

    # 创建 Agent
    agent = create_agent(model=model, system_prompt="你是一个有创意的作家，擅长写短篇故事。")

    # 流式调用 Agent
    print("\n--- 流式输出开始 ---")
    print("用户: 写一个关于 AI 的短篇故事（流式显示）")
    print("\nAI: ", end="", flush=True)

    # 使用 stream() 方法实现流式输出
    for chunk in agent.stream(
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：agent.stream() 方法
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # invoke() 是阻塞式，等待完整输出后才返回。
        # stream() 是流式，在模型生成过程中逐步返回中间结果。
        # 适合实时展示、聊天界面等需要即时反馈的场景。
        # 返回值是一个生成器，需要用 for 循环迭代。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        {"messages": [("user", "写一个关于 AI 的短篇故事，20 字以内")]},
        stream_mode="messages",
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：stream_mode="messages"
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 指定流式输出的模式。可选值：
        #   "messages" - 每次返回完整的消息对象（含工具调用、最终回复）
        #   "updates"  - 每次返回状态图的增量更新（按节点分组）
        #   "values"   - 每次返回完整的当前状态
        #   "costom"
        #   "debug"    - 返回调试信息（节点名、执行时间等）
        # "messages" 是最常用模式，逐字/逐句显示内容。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        version="v2",
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：version="v2"
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # LangGraph 流式 API 的版本标识。v2 是当前推荐
        # 版本，提供更一致的数据结构。如果省略，可能使用
        # 旧版 v1（数据结构不同）。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        config={"callbacks": [langfuse_handler]},
    ):
        # print(chunk)
        # {
        #     "type": "messages",
        #     "ns": (),
        #     "data": (
        #         AIMessageChunk(
        #             content="",
        #             additional_kwargs={"reasoning_content": "一共"},
        #             response_metadata={"model_provider": "openai"},
        #             id="lc_run--019d729f-ebe6-7992-9b3c-df8b1daf9303",
        #             tool_calls=[],
        #             invalid_tool_calls=[],
        #             tool_call_chunks=[],
        #         ),
        #         {
        #             "ls_integration": "langchain_chat_model",
        #             "langgraph_step": 1,
        #             "langgraph_node": "model",
        #             "langgraph_triggers": ("branch:to:model",),
        #             "langgraph_path": ("__pregel_pull", "model"),
        #             "langgraph_checkpoint_ns": "model:bae59fa4-95b9-b206-cdc5-6c07c96ba89d",
        #             "checkpoint_ns": "model:bae59fa4-95b9-b206-cdc5-6c07c96ba89d",
        #             "ls_provider": "openai",
        #             "ls_model_name": "doubao-seed-2.0-lite",
        #             "ls_model_type": "chat",
        #             "ls_temperature": None,
        #         },
        #     ),
        # }
        msg = chunk["data"][0]
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：chunk["data"][0] 结构
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # stream_mode="messages" 时，chunk 的结构是：
        #   chunk = {"data": [message1, message2, ...], "metadata": {...}}
        # chunk["data"] 是一个消息列表（通常只有 1 条消息）
        # chunk["data"][0] 是最新消息对象
        # chunk["data"][0].content 是文本内容
        # 如果是 stream_mode="updates"，chunk["data"]
        # 则是字典，键是节点名，值是该节点的输出。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if msg.content:
            print(msg.content, end="", flush=True)

    print("\n\n--- 流式输出结束 ---")


def example_5():
    """
    示例 5：综合实战 - 智能数据分析助手

    目标：综合运用所有知识，创建生产级 Agent
    知识点：
      - 模型参数配置
      - 多工具协作
      - 结构化输出
      - 流式输出
      - 完整的实战项目
    """
    print("\n===== 示例 5：综合实战 - 智能数据分析助手 =====")

    # 工具 1：计算器
    @tool
    def calculator(expression: str) -> str:
        """
        计算数学表达式。

        参数:
            expression: 数学表达式，如 "2 + 3 * 4"

        返回:
            计算结果
        """
        try:
            result = eval(expression)
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {e}"

    # 工具 2：数据查询
    @tool
    def query_sales_data(region: str) -> str:
        """
        查询指定地区的销售数据。

        参数:
            region: 地区名称（如 "华东"、"华南"、"华北" 等）

        返回:
            销售数据摘要
        """
        sales_db = {
            "华东": {"revenue": 1500000, "orders": 3200, "growth": 15.5},
            "华南": {"revenue": 1200000, "orders": 2800, "growth": 12.3},
            "华北": {"revenue": 980000, "orders": 2100, "growth": 8.7},
            "西南": {"revenue": 750000, "orders": 1600, "growth": 18.2},
        }
        data = sales_db.get(region)
        if data:
            return (
                f"{region}销售数据:\n"
                f"  - 营收: ¥{data['revenue']:,}\n"
                f"  - 订单数: {data['orders']:,}\n"
                f"  - 增长率: {data['growth']}%"
            )
        return f"未找到 {region} 的销售数据"

    # 工具 3：增长率计算
    @tool
    def calculate_growth(current: float, previous: float) -> str:
        """
        计算增长率。

        参数:
            current: 当前值
            previous: 上期值

        返回:
            增长率百分比
        """
        if previous == 0:
            return "错误：上期值不能为 0"
        growth = ((current - previous) / previous) * 100
        return f"从 {previous} 到 {current} 的增长率为 {growth:.2f}%"

    # 初始化模型（带参数配置）
    model = init_chat_model(
        "doubao-seed-2.0-lite",
        model_provider="openai",
        temperature=0.3,  # 较低的温度，适合数据分析
        max_tokens=800,
        timeout=30,
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：timeout=30
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 设置请求超时时间（秒）。如果模型在 30 秒内
    # 没有返回结果，则抛出超时异常。防止程序无限等待。
    # 生产环境中建议始终设置超时。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 创建数据分析 Agent
    agent = create_agent(
        model=model,
        tools=[calculator, query_sales_data, calculate_growth],
        system_prompt="""你是一个专业的数据分析助手，擅长：
- 查询销售数据
- 进行数学计算
- 分析业务指标

请根据用户的问题，选择合适的工具进行分析，并给出专业建议。""",
    )

    # 测试场景 1：查询销售数据
    # print("\n--- 测试 1：查询华东地区销售数据 ---")
    # result1 = agent.invoke(
    #     {"messages": [("user", "帮我查询一下华东地区的销售情况")]}, config={"callbacks": [langfuse_handler]}
    # )
    # print(f"用户: 帮我查询一下华东地区的销售情况")
    # print(f"AI: {result1['messages'][-1].content}")

    # # 测试场景 2：计算增长
    # print("\n--- 测试 2：计算增长 ---")
    # result2 = agent.invoke(
    #     {"messages": [("user", "如果上期营收是 100 万，本期是 150 万，增长率是多少？")]},
    #     config={"callbacks": [langfuse_handler]},
    # )
    # print(f"用户: 如果上期营收是 100 万，本期是 150 万，增长率是多少？")
    # print(f"AI: {result2['messages'][-1].content}")

    # 测试场景 3：综合分析（流式输出）
    print("\n--- 测试 3：综合分析（流式输出）---")
    print("用户: 对比华东和华南的销售数据，哪个更好？")
    print("\nAI: ", end="", flush=True)

    for chunk in agent.stream(
        {"messages": [("user", "对比华东和华南的销售数据，分析哪个地区表现更好")]},
        stream_mode="messages",
        version="v2",
        config={"callbacks": [langfuse_handler]},
    ):
        print(chunk)
        # msg = chunk["data"][0]
        # if msg.content:
        #     print(msg.content, end="", flush=True)

    print("\n\n--- 分析完成 ---")


def main(example_number: int):
    """
    运行指定的示例

    参数:
        example_number: 示例编号（1-5）
    """
    print("=" * 60)
    print("第二课：核心组件 - 模型与消息")
    print("=" * 60)

    examples = {1: example_1, 2: example_2, 3: example_3, 4: example_4, 5: example_5}

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在，请选择 1-5")


if __name__ == "__main__":
    # 修改这里的数字来运行不同的示例（1-5）
    main(5)
