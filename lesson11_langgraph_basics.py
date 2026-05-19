"""
LangGraph 图 API 基础
====================
第十一课：LangGraph 深度掌握 - 图 API 基础
模块：4.1
目标：掌握 LangGraph 图 API 的核心概念
知识点：
  - 节点（Nodes）与边（Edges）
  - 状态图（StateGraph）
  - 消息图（MessageGraph）
  - Thinking in LangGraph
  - 状态定义：Annotated + Reducer
  - 节点部分更新语义
  - MessagesState 内置结构

"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from typing import TypedDict, Annotated, List
import operator
from dotenv import load_dotenv

load_dotenv()
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：最简图 - Hello World

    目标：理解 LangGraph 图的基本结构
    知识点：
      - StateGraph 创建
      - 添加节点
      - 添加边
      - 编译和运行
    """
    print("\n===== 示例 1：最简图 - Hello World =====")

    # 定义状态
    class SimpleState(TypedDict):
        messages: Annotated[List[str], operator.add]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：Annotated[..., operator.add] - Reducer 模式
    #     Annotated[type, reducer] 是 Python 的类型提示扩展
    # 第一个参数：类型（如 List[str]）
    # 第二个参数：Reducer 函数（告诉 LangGraph 如何合并更新）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangGraph 图的核心是"状态"。每个节点可以读取和修改状态。
    # 但多个节点可能同时修改状态，如何合并这些修改？
    #
    # 答案：Reducer（归约函数）。
    #
    #   class SimpleState(TypedDict):
    #       messages: Annotated[List[str], operator.add]
    #                                  ↑
    #                          Reducer 函数
    #
    # Reducer 的作用：
    #   - 当节点返回 {"messages": ["hello"]} 时
    #   - LangGraph 不会用 ["hello"] 替换整个 messages 列表
    #   - 而是调用 operator.add(old_messages, ["hello"]) 来追加
    #   - 结果: ["hello"] 被追加到现有列表
    #
    # 常用 Reducer：
    #   - operator.add: 追加到列表（最常用）
    #   - lambda x, y: y: 完全替换（不用 Annotated 时的默认行为）

    # l = [lambda x: x ** 2, lambda x: x ** 3, lambda x: x ** 4]

    # for f in l:
    #     print(f(2))

    #     def f1(x):
    #     return x ** 2

    # def f2(x):
    #     return x ** 3

    # def f3(x):
    #     return x ** 4

    # l = [f1, f2, f3]

    # for f in l:
    #     print(f(2))

    # 如果没有 Annotated：
    #   class SimpleState(TypedDict):
    #       messages: List[str]
    #   → 节点返回 {"messages": ["hello"]} 会完全替换 messages
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 定义节点函数
    def node_greeting(state: SimpleState) -> dict:
        """问候节点。"""
        print("[节点] 执行问候节点")
        return {"messages": ["你好！欢迎使用 LangGraph!"]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：节点的部分更新语义
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 节点函数返回一个 dict，这个 dict 是**部分更新**：
    #
    #   def my_node(state) -> dict:
    #       return {"field_a": "new_value"}
    #       # 只更新 field_a，其他字段保持不变
    #
    #   这等价于:
    #   new_state = {**state, "field_a": "new_value"}
    #
    # 重要：
    #   - 节点不需要返回完整状态
    #   - 只返回它修改的字段
    #   - 未返回的字段保持原值
    #   - 返回 {} 表示不修改任何状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def node_farewell(state: SimpleState) -> dict:
        """告别节点。"""
        print("[节点] 执行告别节点")
        return {"messages": ["再见！期待下次见面！"]}

    # 构建图
    graph_builder = StateGraph(SimpleState)

    # 添加节点
    graph_builder.add_node("greeting", node_greeting)
    graph_builder.add_node("farewell", node_farewell)

    # 添加边
    graph_builder.add_edge(START, "greeting")
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：START 和 END 哨兵值
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # START 和 END 是 LangGraph 的特殊节点（实际上是哨兵值）：
    #
    #   graph.add_edge(START, "greeting")   # 图从 greeting 节点开始
    #   graph.add_edge("farewell", END)      # farewell 执行后结束图
    #
    # 它们不是普通的字符串节点名，而是 LangGraph 内部用于标记
    # 图入口和出口的特殊标识符。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    graph_builder.add_edge("greeting", "farewell")
    graph_builder.add_edge("farewell", END)

    # 编译图
    graph = graph_builder.compile()

    # 运行图
    print("\n--- 执行图 ---")
    result = graph.invoke({"messages": []}, config={"callbacks": [langfuse_handler]})
    print(f"\n最终状态: {result}")


def example_2():
    """
    示例 2：条件边 - 分支逻辑

    目标：掌握条件路由
    知识点：
      - 条件边（Conditional Edges）
      - 动态路由
      - 分支逻辑
    """
    print("\n===== 示例 2：条件边 - 分支逻辑 =====")

    class RouteState(TypedDict):
        question: str
        answer: str

    # 路由函数
    def route_question(state: RouteState) -> str:
        """根据问题类型路由。"""
        question = state["question"].lower()
        if "天气" in question:
            print("[路由] → 天气节点")
            return "weather_node"
        elif "时间" in question:
            print("[路由] → 时间节点")
            return "time_node"
        else:
            print("[路由] → 默认节点")
            return "default_node"

    # 节点
    def weather_node(state: RouteState) -> dict:
        return {"answer": "今天天气晴朗，25°C"}

    def time_node(state: RouteState) -> dict:
        from datetime import datetime

        return {"answer": f"当前时间: {datetime.now().strftime('%H:%M:%S')}"}

    def default_node(state: RouteState) -> dict:
        return {"answer": "抱歉，我只能回答天气和时间相关的问题"}

    # 构建图
    builder = StateGraph(RouteState)

    builder.add_node("weather_node", weather_node)
    builder.add_node("time_node", time_node)
    builder.add_node("default_node", default_node)

    # 条件边
    builder.add_conditional_edges(
        START,
        route_question,
        {"weather_node": "weather_node", "time_node": "time_node", "default_node": "default_node"},
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：add_conditional_edges 路由字典
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # add_conditional_edges 的第三个参数是一个路由字典：
    #
    #   builder.add_conditional_edges(
    #       "source_node",          # 从哪个节点出发
    #       route_function,         # 路由函数（返回字符串）
    #       {"key": "target_node"}  # 路由字典：将返回值映射到实际节点名
    #   )
    #
    # 工作流程：
    #   1. route_function 返回一个字符串（如 "weather_node"）
    #   2. 字典将返回值映射到实际节点名
    #   3. 如果返回的值不在字典的键中，会报错
    #
    # 字典的值也可以是 START 或 END：
    #   {"yes": "process_node", "no": END}
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    builder.add_edge("weather_node", END)
    builder.add_edge("time_node", END)
    builder.add_edge("default_node", END)

    graph = builder.compile()

    # 测试不同问题
    print("\n--- 测试 1：天气问题 ---")
    result1 = graph.invoke({"question": "今天天气怎么样？", "answer": ""}, config={"callbacks": [langfuse_handler]})
    print(f"回答: {result1['answer']}")

    print("\n--- 测试 2：时间问题 ---")
    result2 = graph.invoke({"question": "现在几点了？", "answer": ""}, config={"callbacks": [langfuse_handler]})
    print(f"回答: {result2['answer']}")

    print("\n--- 测试 3：其他问题 ---")
    result3 = graph.invoke({"question": "什么是量子力学？", "answer": ""}, config={"callbacks": [langfuse_handler]})
    print(f"回答: {result3['answer']}")


def example_3():
    """
    示例 3：消息图 - 对话流程

    目标：使用 MessagesState 构建对话图
    知识点：
      - MessagesState
      - 多轮对话
      - 消息历史
    """
    print("\n===== 示例 3：消息图 - 对话流程 =====")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0)

    # 定义节点
    def call_model(state: MessagesState) -> dict:
        """调用 LLM。"""
        print(f"[节点] 调用 LLM...{state}")
        response = model.invoke(state["messages"])
        return {"messages": [response]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：MessagesState 内置结构
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MessagesState 是 LangGraph 提供的内置状态类：
    #
    #   class MessagesState(TypedDict):
    #       messages: Annotated[List[BaseMessage], add_messages]
    #
    #   - messages: 消息列表，使用 add_messages 作为 Reducer
    #   - add_messages: LangGraph 专用的消息合并函数
    #     → 自动去重（通过消息 ID）
    #     → 追加新消息
    #     → 处理 ToolMessage 与 AIMessage 的关联
    #
    # 相比 operator.add，add_messages 更智能：
    #   - 它理解消息的语义结构
    #   - 能正确处理工具调用/响应的配对
    #   - 支持消息更新（同 ID 覆盖）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 构建图
    builder = StateGraph(MessagesState)
    builder.add_node("llm", call_model)

    builder.add_edge(START, "llm")
    builder.add_edge("llm", END)

    graph = builder.compile()

    # 运行
    print("\n--- 测试 ---")
    result = graph.invoke(
        {"messages": [HumanMessage("你好，请简单介绍一下 LangGraph")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"AI: {result['messages'][-1].content}")


def example_4():
    """
    示例 4：多节点流水线

    目标：构建多步骤处理流水线
    知识点：
      - 节点串联
      - 数据流转
      - 状态累积
    """
    print("\n===== 示例 4：多节点流水线 =====")

    class PipelineState(TypedDict):
        input_text: str
        processed_text: str
        summary: str

    # 节点 1：预处理
    def preprocess(state: PipelineState) -> dict:
        """预处理文本。"""
        text = state["input_text"]
        processed = text.strip().lower()
        print(f"[节点 1] 预处理: {state}")

        return {"processed_text": processed}

    # 节点 2：分析
    def analyze(state: PipelineState) -> dict:
        """分析文本。"""
        text = state["processed_text"]
        word_count = len(text.split())
        char_count = len(text)
        analysis = f"词数: {word_count}, 字符数: {char_count}"
        print(f"[节点 2] 分析完成: {state}")
        return {"summary": analysis}

    # 节点 3：生成报告
    def generate_report(state: PipelineState) -> dict:
        """生成最终报告。"""
        report = f"📊 文本分析报告:\n"
        report += f"原文: {state['input_text']}\n"
        report += f"处理后: {state['processed_text']}\n"
        report += f"统计: {state['summary']}"
        print(f"[节点 3] 报告生成完成{state}")
        return {"summary": report}

    # 构建图
    builder = StateGraph(PipelineState)

    builder.add_node("preprocess", preprocess)
    builder.add_node("analyze", analyze)
    builder.add_node("report", generate_report)

    builder.add_edge(START, "preprocess")
    builder.add_edge("preprocess", "analyze")
    builder.add_edge("analyze", "report")
    builder.add_edge("report", END)

    graph = builder.compile()

    # 运行
    print("\n--- 测试流水线 ---")
    result = graph.invoke(
        {"input_text": "  Hello World! This is a LangGraph Tutorial  ", "processed_text": "", "summary": ""},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"\n{result['summary']}")


def example_5():
    """
    示例 5：综合实战 - 客服路由系统

    目标：创建完整的客服路由图
    知识点：
      - 复杂图结构
      - 多条件路由
      - 节点组合
      - 生产级实现
    """
    print("\n===== 示例 5：综合实战 - 客服路由系统 =====")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0)

    class CustomerState(MessagesState):
        category: str

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：通过继承 MessagesState 添加自定义字段
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MessagesState 已经包含 messages 字段（带 add_messages Reducer）。
    # 通过继承，我们可以添加自定义字段：
    #
    #   class CustomerState(MessagesState):
    #       category: str
    #
    # 规则：
    #   - 继承的字段（messages）保留原有的 Reducer 行为
    #   - 新字段（category）不需要 Annotated → 直接替换旧值
    #   - 如果新字段也需要追加语义，手动加 Annotated：
    #       scores: Annotated[list, operator.add]
    #
    # 这是 LangGraph 推荐的扩展状态的方式。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 分类节点
    def classify_request(state: CustomerState) -> dict:
        """分类用户请求。"""
        last_msg = state["messages"][-1].content.lower()

        if "订单" in last_msg or "物流" in last_msg:
            category = "order"
        elif "退款" in last_msg or "退货" in last_msg:
            category = "refund"
        else:
            category = "general"

        print(f"[分类节点] 类别: {category}")
        return {"category": category}

    # 订单处理节点
    def handle_order(state: CustomerState) -> dict:
        """处理订单查询。"""
        response = AIMessage("您好！关于订单查询，请提供订单号，我将为您查询物流信息。")
        print("[订单节点] 处理订单查询")
        return {"messages": [response]}

    # 退款处理节点
    def handle_refund(state: CustomerState) -> dict:
        """处理退款请求。"""
        response = AIMessage("您好！关于退款，请告知您的订单号和退款原因。")
        print("[退款节点] 处理退款请求")
        return {"messages": [response]}

    # 通用处理节点
    def handle_general(state: CustomerState) -> dict:
        """通用处理。"""
        print("[通用节点] 调用 LLM...")
        response = model.invoke(state["messages"])
        return {"messages": [response]}

    # 路由函数
    def route_by_category(state: CustomerState) -> str:
        """根据分类路由。"""
        return state["category"]

    # 构建图
    builder = StateGraph(CustomerState)

    builder.add_node("classify", classify_request)
    builder.add_node("order", handle_order)
    builder.add_node("refund", handle_refund)
    builder.add_node("general", handle_general)

    builder.add_edge(START, "classify")

    builder.add_conditional_edges(
        "classify", route_by_category, {"order": "order", "refund": "refund", "general": "general"}
    )

    builder.add_edge("order", END)
    builder.add_edge("refund", END)
    builder.add_edge("general", END)

    graph = builder.compile()

    # 测试
    print("\n--- 测试 1：订单查询 ---")
    result1 = graph.invoke({"messages": [HumanMessage("我的订单到哪了？")]}, config={"callbacks": [langfuse_handler]})
    print(f"AI: {result1['messages'][-1].content}")

    print("\n--- 测试 2：退款请求 ---")
    result2 = graph.invoke({"messages": [HumanMessage("我要申请退款")]}, config={"callbacks": [langfuse_handler]})
    print(f"AI: {result2['messages'][-1].content}")

    print("\n--- 测试 3：通用咨询 ---")
    result3 = graph.invoke(
        {"messages": [HumanMessage("你们的产品有哪些优势？")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"AI: {result3['messages'][-1].content}")


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第十一课：LangGraph 图 API 基础")
    print("=" * 60)

    examples = {1: example_1, 2: example_2, 3: example_3, 4: example_4, 5: example_5}

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    main(5)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LangGraph 工作流图解
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 【整体架构】

#   ┌─────────────────────────────────────────────────────────┐
#   │                    LangGraph 引擎                         │
#   │                                                         │
#   │  ┌──────┐    ┌──────────┐    ┌──────────┐    ┌──────┐  │
#   │  │START │───▶│ 节点 A    │───▶│ 节点 B    │───▶│ END  │  │
#   │  └──────┘    └──────────┘    └──────────┘    └──────┘  │
#   │                    │                                    │
#   │                    ▼                                    │
#   │              ┌──────────┐                               │
#   │              │ 节点 C    │（条件分支）                      │
#   │              └──────────┘                               │
#   └─────────────────────────────────────────────────────────┘


# 【状态流转】

#   初始状态                      执行过程                      最终状态
#   ┌──────────────┐         ┌──────────────────┐         ┌──────────────┐
#   │ messages: [] │ ──────▶ │ 节点逐步修改状态   │ ──────▶ │ messages:    │
#   │ category: "" │         │                  │         │  ["你好",    │
#   │              │         │ 状态像接力棒一样   │         │   "再见"]    │
#   │              │         │ 在节点间传递       │         │ category:    │
#   └──────────────┘         └──────────────────┘         │  "order"     │
#                                                         └──────────────┘


# 【节点工作细节】

#   ┌─────────────────────────────────────────────────────────┐
#   │  节点函数示例                                             │
#   │                                                         │
#   │  def node_greeting(state: MyState) -> dict:             │
#   │      │                                                  │
#   │      ├── ① 读取: name = state["name"]                   │
#   │      ├── ② 处理: msg = f"你好, {name}!"                 │
#   │      └── ③ 返回: return {"messages": [msg]}             │
#   │                                                         │
#   │  返回值是**部分更新**:                                    │
#   │  ┌──────────────────────────────────────────────┐      │
#   │  │ 旧状态: {"messages": [], "name": "张三"}       │      │
#   │  │ 返回:   {"messages": ["你好, 张三!"]}          │      │
#   │  │ ─────────────────────────────────────────── │      │
#   │  │ 新状态: {"messages": ["你好, 张三!"],         │      │
#   │  │          "name": "张三"}  ← name 未变         │      │
#   │  └──────────────────────────────────────────────┘      │
#   └─────────────────────────────────────────────────────────┘


# 【条件路由】

#                     ┌───▶ 天气节点 ───┐
#                     │                 │
#   START ──▶ 分类 ───┼───▶ 退款节点 ───┼───▶ END
#                     │                 │
#                     └───▶ 默认节点 ───┘


# 【完整执行流程示例】

#   用户输入: {"messages": [HumanMessage("我的订单到哪了?")]}

#      │
#      ▼
#   ┌─────────────┐
#   │   START     │
#   └──────┬──────┘
#          │
#          ▼
#   ┌─────────────────────┐
#   │ classify 节点        │  分析消息内容
#   │ 返回: {"category":   │  判断为 "order"
#   │         "order"}    │
#   └──────────┬──────────┘
#              │
#       ┌──────┴──────┐
#       ▼             ▼
#   order 节点     refund 节点    ← 条件路由，只走 order 分支
#       │
#       ▼
#   ┌─────────────────────┐
#   │ 返回: {"messages":   │  生成订单查询响应
#   │   [AIMessage(...)]}  │
#   └──────────┬──────────┘
#              │
#              ▼
#   ┌─────────────┐
#   │    END      │  执行完成
#   └─────────────┘
#      │
#      ▼
#   返回完整状态给调用者

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
