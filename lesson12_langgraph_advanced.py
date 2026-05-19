"""
LangGraph 高级图用法
====================
第十二课：LangGraph 深度掌握 - 高级图用法
模块：4.2
目标：掌握子图、时间旅行、中断等高级功能
知识点：
  - 子图（Subgraphs）
  - 时间旅行（Time Travel）
  - 中断机制（Interrupts）
  - 图嵌套与状态传递
  - Checkpointer 机制
  - thread_id 与会话管理
  - update_state 和状态恢复
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt
from typing import TypedDict, Annotated, List
import operator
from dotenv import load_dotenv

load_dotenv()
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：子图 - 图嵌套

    目标：理解子图的概念和使用
    知识点：
      - 创建子图
      - 子图与主图集成
      - 状态隔离与传递
    """
    print("\n===== 示例 1：子图 - 图嵌套 =====")

    # 子图状态
    class SubGraphState(TypedDict):
        input_data: str
        sub_result: str

    # 主图状态
    class MainState(TypedDict):
        input_data: str
        final_result: str

    # 构建子图
    def sub_process(state: SubGraphState) -> dict:
        """子图处理节点。"""
        print("  [子图] 处理中...")
        return {"sub_result": f"子图处理结果: 处理了 '{state['input_data']}'"}

    subgraph = StateGraph(SubGraphState)
    subgraph.add_node("process", sub_process)

    subgraph.add_edge(START, "process")
    subgraph.add_edge("process", END)

    # 子图编译
    compiled_subgraph = subgraph.compile()

    # 构建主图
    def main_node(state: MainState) -> dict:
        """主图节点，调用子图。"""
        print("[主图] 调用子图...")
        result = compiled_subgraph.invoke({"input_data": state["input_data"]}, config={"callbacks": [langfuse_handler]})
        return {"final_result": result["sub_result"]}

    main_graph = StateGraph(MainState)
    main_graph.add_node("process_node", main_node)

    main_graph.add_edge(START, "process_node")
    main_graph.add_edge("process_node", END)

    graph = main_graph.compile()

    # 运行
    print("\n--- 测试：主图调用子图 ---")
    result = graph.invoke({"input_data": "测试数据", "final_result": ""}, config={"callbacks": [langfuse_handler]})
    print(f"最终结果: {result['final_result']}")


def example_2():
    """
    示例 2：状态快照

    目标：掌握状态快照
    知识点：
      - 检查点系统
      - 状态历史
    """
    print("\n===== 示例 2：时间旅行 - 状态快照 =====")

    from langgraph.checkpoint.memory import InMemorySaver

    class TimeTravelState(TypedDict):
        step: int
        data: str

    def step_1(state: TimeTravelState) -> dict:
        print("[步骤 1] 执行...")
        return {"step": 1, "data": "步骤 1 的结果"}

    def step_2(state: TimeTravelState) -> dict:
        print("[步骤 2] 执行...")
        return {"step": 2, "data": state["data"] + " + 步骤 2 的结果"}

    def step_3(state: TimeTravelState) -> dict:
        print("[步骤 3] 执行...")
        return {"step": 3, "data": state["data"] + " + 步骤 3 的结果"}

    # 构建图（带检查点）
    builder = StateGraph(TimeTravelState)
    builder.add_node("step1", step_1)
    builder.add_node("step2", step_2)
    builder.add_node("step3", step_3)

    builder.add_edge(START, "step1")
    builder.add_edge("step1", "step2")
    builder.add_edge("step2", "step3")
    builder.add_edge("step3", END)

    # 使用检查点保存状态
    checkpointer = InMemorySaver()
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：InMemorySaver
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangGraph 的检查点持久化机制。
    #
    # 没有 checkpointer:
    #   graph.invoke(...) → 状态丢失
    #
    # 有 checkpointer:
    #   graph.invoke(..., config={"configurable":
    #       {"thread_id": "abc"}})
    #   → 状态被保存，可用同一 thread_id 继续
    #
    # 常见实现：
    #   InMemorySaver: 内存（开发测试）
    #   AsyncSqliteStore: SQLite（生产）
    #   PostgresSaver: PostgreSQL（生产）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    graph = builder.compile(checkpointer=checkpointer)

    # 执行图
    config = {"configurable": {"thread_id": "time_travel_001"}}
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：thread_id
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # thread_id 是会话的唯一标识。
    # Checkpointer 用它来区分不同会话的状态。
    #
    #   thread_id="user_A" → 保存/读取用户 A 的状态
    #   thread_id="user_B" → 保存/读取用户 B 的状态
    #
    # 如果不提供 thread_id：
    #   → Checkpointer 无法知道保存哪个会话的状态
    #   → 可能报错，或使用默认 thread_id（行为不确定）
    #   → 总是显式提供 thread_id 是最佳实践
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- 执行图 ---")
    result = graph.invoke({"step": 0, "data": "初始数据"}, config={**config, "callbacks": [langfuse_handler]})
    print(f"最终结果: {result['data']}")

    # 查看历史

    states = list(graph.get_state_history(config))
    print(f"\n--- 状态历史 ---\n{states}")
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：get_state_history
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 返回该 thread_id 下所有历史 checkpoint 的迭代器。
    #
    #   history = list(graph.get_state_history(config))
    #   for snap in history:
    #       print(snap.values)  # 该步骤的完整状态
    #
    # 每个快照包含：
    #   - values: 该步骤的完整状态字典
    #   - next:   下一步要执行的节点名
    #   - metadata: 执行元信息（时间戳等）
    #
    # 可用于审计、调试、或回溯到任意步骤
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    for i, state in enumerate(states):
        print(f"状态 {i}: step={state.values.get('step')}, data={state.values.get('data', '')}")


def example_3():
    """
    示例 3：中断机制 - 人工审核

    目标：掌握 interrupt() 函数实现 Human-in-the-Loop
    知识点：
      - interrupt() 函数（动态中断）
      - Command(resume=...) 恢复执行 
      - 人工审核交互（通过/不通过两种情况）
    """
    print("\n===== 示例 3：中断机制 - 人工审核 =====")

    class ReviewState(TypedDict):
        action_details: str
        status: str

    def approval_node(state: ReviewState):
        """审核节点 - 使用 interrupt() 暂停等待人工决策。"""
        # interrupt() 会暂停执行，payload 会返回给调用方
        decision = interrupt(
            {
                "question": "审批此操作？",
                "details": state["action_details"],
            }
        )
        print(f"拿到审核结果{decision}")
        # 根据审核结果路由到不同节点
        if decision:
            return Command(goto="approve")
        else:
            return Command(goto="reject")

    def approve_node(state: ReviewState) -> dict:
        """审批通过节点。"""
        print("✅ 审批通过")
        return {"status": "已批准"}

    def reject_node(state: ReviewState) -> dict:
        """审批拒绝节点。"""
        print("❌ 审批拒绝")
        return {"status": "已拒绝"}

    # 构建图
    builder = StateGraph(ReviewState)
    builder.add_node("approval", approval_node)
    builder.add_node("approve", approve_node)
    builder.add_node("reject", reject_node)

    builder.add_edge(START, "approval")
    builder.add_edge("approve", END)
    builder.add_edge("reject", END)

    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # interrupt() 用法
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. interrupt() 在节点内调用，实现动态暂停
    # 2. 首次 invoke 会命中中断并返回，result["__interrupt__"] 包含 payload
    # 3. 使用 Command(resume=value) 恢复执行，value 成为 interrupt() 的返回值
    # 4. 必须使用相同的 thread_id
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 情况 1：审批通过
    print("\n" + "=" * 60)
    print("【情况 1：审批通过】")
    print("=" * 60)

    config1 = {"configurable": {"thread_id": "review_pass_001"}, "callbacks": [langfuse_handler]}

    # 首次执行：命中 interrupt() 并暂停
    print("\n--- 步骤 1：提交审批 ---")
    result1 = graph.invoke(
        {"action_details": "申请购买办公用品 ¥500", "status": "待审批"},
        config=config1,
    )
    print(f"中断信息: {result1}")

    # 模拟人工审批
    print("\n--- 步骤 2：人工审批 ---")
    print("📋 申请内容: 申请购买办公用品 ¥500")
    confirm = input("是否批准？(y/n, 默认 y): ").strip().lower()
    approved = confirm == "" or confirm == "y"

    if approved:
        print("✅ 人工审批：通过")
    else:
        print("❌ 人工审批：拒绝")

    # 使用 Command(resume=...) 恢复执行
    print("\n--- 步骤 3：继续执行 ---")
    result1 = graph.invoke(Command(resume=approved), config=config1)
    print(f"最终结果: {result1['status']}")

    #    首次 invoke:
    #   graph.invoke(input, config)
    #     ↓
    #   interrupt("是否批准？")
    #     ↓
    #   返回 result["__interrupt__"]

    # 恢复执行:
    #   graph.invoke(Command(resume=你的决定值), config)
    #     ↓
    #   interrupt() 返回你的决定值
    #     ↓
    #   节点继续执行

    # 情况 2：审批拒绝
    print("\n" + "=" * 60)
    print("【情况 2：审批拒绝】")
    print("=" * 60)

    config2 = {"configurable": {"thread_id": "review_reject_001"}, "callbacks": [langfuse_handler]}

    # 首次执行：命中 interrupt() 并暂停
    print("\n--- 步骤 1：提交审批 ---")
    result2 = graph.invoke(
        {"action_details": "申请购买高端设备 ¥50000", "status": "待审批"},
        config=config2,
    )
    print(f"中断信息: {result2.get('__interrupt__')}")

    # 模拟人工审批
    print("\n--- 步骤 2：人工审批 ---")
    print("📋 申请内容: 申请购买高端设备 ¥50000")
    confirm2 = input("是否批准？(y/n, 默认 n): ").strip().lower()
    approved2 = confirm2 == "y"

    if approved2:
        print("✅ 人工审批：通过")
    else:
        print("❌ 人工审批：拒绝")

    # 使用 Command(resume=...) 恢复执行
    print("\n--- 步骤 3：继续执行 ---")
    result2 = graph.invoke(Command(resume=approved2), config=config2)
    print(f"最终结果: {result2['status']}")


def example_4():
    """
    示例 4：综合实战 - 审批工作流

    目标：创建完整的审批工作流系统
    知识点：
      - 多阶段审批
      - 条件分支
      - interrupt() 实现人工审核
      - Command(resume=...) 恢复执行
    """
    print("\n===== 示例 4：综合实战 - 审批工作流 =====")

    class ApprovalState(TypedDict):
        request: str
        amount: int
        approval_status: str
        final_decision: str

    def submit_request(state: ApprovalState) -> dict:
        """提交申请。"""
        print(f"[提交] 收到申请: {state['request']}, 金额: ¥{state['amount']:,}")
        return {"approval_status": "已提交"}

    def manager_review(state: ApprovalState) -> Command:
        """经理审核 - 自动审核。"""
        amount = state["amount"]
        if amount <= 1000:
            print("[经理审核] 金额较小，自动通过")
            return {"approval_status": "经理审核通过"}
        else:
            print("[经理审核] 金额较大，需要总监审核")
            return Command(goto="director_review")
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Command 完整用法说明
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Command 是 LangGraph 的控制流原语，用于控制图的执行流程。
        #
        # 1. Command(resume=value) - 恢复中断（用于 invoke 输入）
        #    ┌─────────────────────────────────────────────┐
        #    │ graph.invoke(Command(resume=True), config)  │
        #    │                                             │
        #    │ 作用：恢复被 interrupt() 暂停的执行         │
        #    │ resume 值成为 interrupt() 的返回值           │
        #    │ 必须使用相同的 thread_id                    │
        #    └─────────────────────────────────────────────┘
        #
        # 2. Command(goto="node_name") - 节点路由（用于节点内返回）
        #    ┌─────────────────────────────────────────────┐
        #    │ def my_node(state):                         │
        #    │     if condition:                           │
        #    │         return Command(goto="node_a")       │
        #    │     else:                                   │
        #    │         return Command(goto="node_b")       │
        #    │                                             │
        #    │ 作用：动态路由到指定节点                     │
        #    │ 替代静态条件边，更灵活                       │
        #    └─────────────────────────────────────────────┘
        #
        # 3. Command(update={"field": value}) - 更新状态（用于节点内返回）
        #    ┌─────────────────────────────────────────────┐
        #    │ def my_node(state):                         │
        #    │     return Command(update={"status": "ok"}) │
        #    │                                             │
        #    │ 作用：更新状态但不移动到下一节点             │
        #    │ 等价于 return {"status": "ok"}              │
        #    │ 通常与 goto 或 resume 配合使用               │
        #    └─────────────────────────────────────────────┘
        #
        # 4. Command(goto="node", update={"field": value}) - 组合用法
        #    ┌─────────────────────────────────────────────┐
        #    │ def my_node(state):                         │
        #    │     return Command(                         │
        #    │         goto="next_node",                   │
        #    │         update={"status": "done"}           │
        #    │     )                                       │
        #    │                                             │
        #    │ 作用：更新状态并路由到指定节点               │
        #    └─────────────────────────────────────────────┘
        #
        # 5. Command(resume=value, update={"field": value}) - 恢复并更新
        #    ┌─────────────────────────────────────────────┐
        #    │ graph.invoke(                               │
        #    │     Command(resume=True, update={"k": "v"}),│
        #    │     config=config                           │
        #    │ )                                           │
        #    │                                             │
        #    │ 作用：恢复执行并同时更新状态                 │
        #    └─────────────────────────────────────────────┘
        #
        # ┌─────────────────────────────────────────────────┐
        # │ 使用场景区分                                     │
        # ├─────────────────────────────────────────────────┤
        # │ invoke 输入：只能用 Command(resume=...)         │
        # │ 节点返回：可以用 Command(goto=...) / update=... │
        # │ 不能混用：不要把 Command(update=...) 传给 invoke │
        # └─────────────────────────────────────────────────┘
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def director_review(state: ApprovalState):
        """总监审核 - 使用 interrupt() 实现人工审核。"""
        print("[总监审核] 等待人工审核...")

        # interrupt() 暂停，等待人工决策
        decision = interrupt(
            {
                "question": "请审核此申请",
                "request": state["request"],
                "amount": state["amount"],
            }
        )

        # decision 是 Command(resume=...) 传入的值
        if decision:
            print("[总监审核] 审核通过")
            return {"approval_status": "总监审核通过"}
        else:
            print("[总监审核] 审核拒绝")
            return {"approval_status": "总监审核拒绝"}

    def final_decision(state: ApprovalState) -> dict:
        """最终决定。"""
        status = state["approval_status"]
        if "拒绝" in status:
            decision = "申请被拒绝"
        else:
            decision = "申请已批准"

        print(f"[最终决定] {decision}")
        return {"final_decision": decision}

    # 构建图
    builder = StateGraph(ApprovalState)

    builder.add_node("submit", submit_request)
    builder.add_node("manager_review", manager_review)
    builder.add_node("director_review", director_review)
    builder.add_node("final_decision", final_decision)

    builder.add_edge(START, "submit")
    builder.add_edge("submit", "manager_review")
    builder.add_edge("manager_review", "final_decision")
    builder.add_edge("director_review", "final_decision")
    builder.add_edge("final_decision", END)

    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    # 测试 1：小额申请（经理自动通过）
    print("\n" + "=" * 60)
    print("【测试 1：小额申请（¥800）- 经理自动通过】")
    print("=" * 60)

    config1 = {"configurable": {"thread_id": "approval_001"}, "callbacks": [langfuse_handler]}
    result1 = graph.invoke(
        {"request": "购买办公用品", "amount": 800, "approval_status": "", "final_decision": ""}, config1
    )
    print(f"结果: {result1['final_decision']}")

    # 测试 2：大额申请（需要总监人工审核）
    print("\n" + "=" * 60)
    print("【测试 2：大额申请（¥5000）- 需要总监审核】")
    print("=" * 60)

    config2 = {"configurable": {"thread_id": "approval_002"}, "callbacks": [langfuse_handler]}

    # 首次执行：执行到 director_review 节点时命中 interrupt()
    print("\n--- 步骤 1：提交申请 ---")
    result2 = graph.invoke(
        {"request": "购买设备", "amount": 5000, "approval_status": "", "final_decision": ""}, config2
    )

    # 检查是否中断
    if result2.get("__interrupt__"):
        interrupt_info = result2["__interrupt__"][0].value
        print(f"\n📋 中断信息:")
        print(f"  申请内容: {interrupt_info['request']}")
        print(f"  金额: ¥{interrupt_info['amount']:,}")
        print(f"  问题: {interrupt_info['question']}")

        # 模拟人工审核
        print("\n--- 步骤 2：总监审核 ---")
        confirm = input("是否批准？(y/n, 默认 y): ").strip().lower()
        approved = confirm == "" or confirm == "y"

        if approved:
            print("✅ 总监审核：通过")
        else:
            print("❌ 总监审核：拒绝")

        # 使用 Command(resume=...) 恢复执行
        print("\n--- 步骤 3：继续执行 ---")
        result2 = graph.invoke(Command(resume=approved), config=config2)
        print(f"结果: {result2['final_decision']}")
    else:
        print("未命中中断，直接完成")
        print(f"结果: {result2['final_decision']}")


def example_5():
    """
    示例 5：update_state 恢复执行

    目标：掌握使用 update_state 修改状态并恢复执行
    知识点：
      - update_state 修改 checkpoint 状态
      - invoke(None, config) 从暂停点继续
      - 状态检查与修正
    """
    print("\n===== 示例 5：update_state 恢复执行 =====")

    class EditState(TypedDict):
        draft: str
        review_comment: str
        final_content: str

    def write_draft(state: EditState) -> dict:
        """编写初稿。"""
        print("[编写] 正在编写内容...")
        return {"draft": "这是一份初稿，需要审核修改"}

    def review_draft(state: EditState) -> dict:
        """审核初稿。"""
        comment = state.get("review_comment", "")
        if comment:
            print(f"[审核] 审核意见: {comment}")
            return {"final_content": f"审核后的内容: {state['draft']} (已根据意见修改)"}
        else:
            print("[审核] 无审核意见，等待人工修改")
            return {"final_content": state["draft"]}

    def finalize(state: EditState) -> dict:
        """定稿。"""
        print(f"[定稿] 最终内容: {state['final_content']}")
        return {"final_content": state["final_content"]}

    # 构建图
    builder = StateGraph(EditState)
    builder.add_node("write", write_draft)
    builder.add_node("review", review_draft)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "write")
    builder.add_edge("write", "review")
    builder.add_edge("review", "finalize")
    builder.add_edge("finalize", END)

    # 使用 interrupt_before 在审核节点前暂停
    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer, interrupt_before=["review"])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # update_state 用法
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # update_state 用于在暂停后修改图的状态。
    #
    # 工作流程:
    #   1. graph.invoke(input, config) → 执行到中断点暂停
    #   2. graph.update_state(config, {"field": "new_value"})
    #      → 修改当前 checkpoint 的状态
    #   3. graph.invoke(None, config)
    #      → 从暂停点继续，使用修改后的状态
    #
    # 典型场景:
    #   - 人工编辑内容
    #   - 修正错误数据
    #   - 注入额外信息
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    config = {"configurable": {"thread_id": "edit_session_001"}, "callbacks": [langfuse_handler]}

    # 首次执行：在 review 节点前暂停
    print("\n--- 步骤 1：编写初稿 ---")
    result = graph.invoke(
        {"draft": "", "review_comment": "", "final_content": ""},
        config=config,
    )
    print(f"初稿内容: {result['draft']}")

    # 等待用户审核决定
    print("\n--- 步骤 2：人工审核 ---")
    print(f"📋 当前初稿: {result['draft']}")
    choice = input("是否审核通过？(y/n, 默认 y): ").strip().lower()

    if choice == "" or choice == "y":
        # 审核通过：提供修改意见
        print("\n✅ 审核通过")
        comment = input("请输入修改意见（直接回车跳过）: ").strip()
        if comment:
            print(f"修改意见: {comment}")
            # 修改审核意见和初稿
            graph.update_state(
                config,
                {
                    "review_comment": comment,
                    "draft": f"{result['draft']}（已根据审核意见修改）",
                },
            )
        else:
            print("无修改意见，直接通过")
            # 只标记通过，不修改内容
            graph.update_state(
                config,
                {"review_comment": "审核通过，无需修改"},
            )
    else:
        # 审核不通过：打回重写
        print("\n❌ 审核不通过，需要重写")
        comment = input("请输入打回原因: ").strip()
        # 修改初稿为打回状态
        graph.update_state(
            config,
            {
                "review_comment": f"打回: {comment or '内容不符合要求'}",
                "draft": "初稿已打回，需要重新编写",
            },
        )

    # 继续执行：使用 None 表示从暂停点继续
    print("\n--- 步骤 3：继续执行 ---")
    result = graph.invoke(None, config=config)
    print(f"最终内容: {result['final_content']}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # update_state vs Command(resume=...) 区别
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 两者都能实现"修改状态并继续"，但适用场景不同：
    #
    # update_state + invoke(None, config):
    #   ├─ 适用: interrupt_before=["node"] 暂停
    #   ├─ 作用: 修改 checkpoint 状态值
    #   ├─ 继续: invoke(None, config) 从暂停点继续
    #   └─ 特点: 不传值给节点，节点读取修改后的状态
    #
    # invoke(Command(resume=value), config):
    #   ├─ 适用: interrupt() 函数暂停
    #   ├─ 作用: value 成为 interrupt() 的返回值
    #   ├─ 继续: 节点从 interrupt() 返回处继续
    #   └─ 特点: 直接传值给 interrupt() 调用
    #
    # 简单记忆:
    #   interrupt_before → update_state → invoke(None)
    #   interrupt()      → Command(resume=value)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 演示：查看状态历史
    print("\n--- 状态历史（按执行顺序） ---")
    states = list(graph.get_state_history(config))
    states.reverse()  # 按时间正序显示
    for i, state in enumerate(states):
        draft = state.values.get("draft", "")
        final = state.values.get("final_content", "")
        node = state.metadata.get("step", "?")
        print(f"Checkpoint {i} (step={node}):")
        print(f"  draft: {draft or '(空)'}")
        print(f"  final_content: {final or '(空)'}")


def example_6():
    """
    示例 6：时间旅行 - 状态回滚

    目标：掌握使用 update_state 回滚到历史 checkpoint
    知识点：
      - get_state_history 查看历史状态
      - 获取指定 checkpoint 的 ID
      - update_state 指定 checkpoint 回滚
      - 从回滚点重新执行
    """
    print("\n===== 示例 6：时间旅行 - 状态回滚 =====")

    class TravelState(TypedDict):
        step: int
        data: str
        result: str

    def step_a(state: TravelState) -> dict:
        """步骤 A。"""
        print("[步骤 A] 处理数据...")
        return {"step": 1, "data": "步骤 A 的结果"}

    def step_b(state: TravelState) -> dict:
        """步骤 B。"""
        print("[步骤 B] 继续处理...")
        return {"step": 2, "data": f"{state['data']} → 步骤 B 的结果"}

    def step_c(state: TravelState) -> dict:
        """步骤 C。"""
        print("[步骤 C] 最终处理...")
        return {"step": 3, "result": f"{state['data']} → 步骤 C 的结果"}

    # 构建图
    builder = StateGraph(TravelState)
    builder.add_node("a", step_a)
    builder.add_node("b", step_b)
    builder.add_node("c", step_c)

    builder.add_edge(START, "a")
    builder.add_edge("a", "b")
    builder.add_edge("b", "c")
    builder.add_edge("c", END)

    checkpointer = InMemorySaver()
    graph = builder.compile(checkpointer=checkpointer)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 时间旅行（状态回滚）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangGraph 保存了每个节点执行后的 checkpoint。
    # 通过 update_state 可以回滚到任意 checkpoint，
    # 并从该点重新执行图。
    #
    # 步骤:
    #   1. 完整执行图，生成多个 checkpoint
    #   2. 使用 get_state_history 查看历史
    #   3. 选择要回滚的 checkpoint
    #   4. 使用 update_state 回滚到该 checkpoint
    #   5. 从回滚点重新执行
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    config = {"configurable": {"thread_id": "travel_001"}, "callbacks": [langfuse_handler]}

    # 首次执行：完整运行
    print("\n--- 首次执行：完整运行 ---")
    result = graph.invoke({"step": 0, "data": "初始数据", "result": ""}, config=config)
    print(f"最终结果: {result['result']}")

    # 查看状态历史
    print("\n--- 状态历史 ---")
    states = list(graph.get_state_history(config))

    print(f"最终状态历史: {states}")

    states.reverse()  # 按时间正序
    for i, state in enumerate(states):
        # print(f"最终状态: {state}")
        step = state.values.get("step", "?")
        data = state.values.get("data", "")
        result_val = state.values.get("result", "")
        print(f"Checkpoint {i}: step={step}, data={data if data else '(空)'}")
        if result_val:
            print(f"  result={result_val}")

    # 选择要回滚的 checkpoint（回滚到步骤 A 之后）
    checkpoint_to_rollback = states[2]  # 步骤 A 完成后的状态
    print(f"\n--- 回滚到 Checkpoint 2（步骤 A 完成后） ---")
    print(f"回滚时状态: step={checkpoint_to_rollback.values['step']}, data={checkpoint_to_rollback.values['data']}")

    # 回滚并修改数据（模拟重新处理）
    print("\n--- 回滚到 Checkpoint 2 并修改数据 ---")
    # 可以一步完成：回滚到节点 A 之后，同时设置新数据
    graph.update_state(
        config,
        {
            "step": checkpoint_to_rollback.values["step"],
            "data": "修改后的数据",  # 直接用新数据，而不是历史数据
        },
        as_node="a",  # 指定回滚的节点，从该节点之后继续执行
    )

    # 查看当前状态位置
    current_state = graph.get_state(config)
    print(f"修改数据后当前状态: step={current_state.values.get('step')}, data={current_state.values.get('data')}")
    print(f"下一个要执行的节点: {current_state.next}")

    # 从回滚点重新执行
    print("\n--- 从回滚点重新执行 ---")
    result2 = graph.invoke(None, config=config)
    print(f"重新执行结果: {result2}")


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第十二课：LangGraph 高级图用法")
    print("=" * 60)

    examples = {1: example_1, 2: example_2, 3: example_3, 4: example_4, 5: example_5, 6: example_6}

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    main(6)
