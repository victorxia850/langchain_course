"""
代理交接与协作
==============
第十六课：LangChain 多代理系统 - 代理交接机制
模块：5.2
目标：掌握多代理之间的交接与协作机制
知识点：
  - 代理交接的概念与架构
  - 客户支持工作流中的多级交接
  - 代理状态转换与传递
  - 多阶段处理流程设计
  - 电商客服系统实战
  - Command 对象与 ToolMessage 配对（补充）
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()
langfuse_handler = CallbackHandler()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 模块级别的类定义（供 example_4 和 example_5 使用）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from langgraph.graph import START
from pydantic import BaseModel, Field
from typing import Literal, Optional


class RequestCategory(BaseModel):
    """用户请求分类结果（强制五选一）。"""

    category: Literal["refund", "exchange", "inquiry", "complaint", "technical"] = Field(
        description="请求类别，必须是以下之一"
    )
    confidence: float = Field(description="分类置信度", ge=0.0, le=1.0)
    reason: str = Field(description="分类理由")
    order_id: Optional[str] = Field(default=None, description="订单 ID")


class CustomerContext(BaseModel):
    """客户上下文状态（所有代理共享）。"""

    current_stage: Literal["pre_sale", "in_sale", "after_sale"] = "pre_sale"
    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    product_id: Optional[str] = None
    issue_type: Optional[str] = None


def example_1():
    """
    示例 1：基础代理交接（客服转技术）

    目标：理解代理交接的基本概念
    知识点：
      - 客服代理与技术代理的职责分离
      - 交接条件的判断逻辑
      - 交接时的上下文传递
    """
    print("\n===== 示例 1：基础代理交接（客服转技术） =====")

    # 定义客服工具
    @tool
    def check_order_status(order_id: str) -> str:
        """查询订单状态。"""
        orders = {
            "ORD001": {"status": "已发货", "date": "2024-04-01"},
            "ORD002": {"status": "处理中", "date": "2024-04-05"},
            "ORD003": {"status": "已完成", "date": "2024-03-28"},
        }
        return str(orders.get(order_id, {"status": "订单不存在"}))

    @tool
    def check_refund_status(order_id: str) -> str:
        """查询退款状态。"""
        refunds = {
            "ORD001": {"status": "退款中", "amount": 199.00},
            "ORD002": {"status": "无退款记录"},
        }
        return str(refunds.get(order_id, {"status": "无退款记录"}))

    # 定义技术工具
    @tool
    def diagnose_connection_issue(error_code: str) -> str:
        """诊断连接问题。"""
        errors = {
            "E001": "网络超时，建议检查防火墙设置",
            "E002": "DNS 解析失败，建议更换 DNS 服务器",
            "E003": "SSL 证书过期，请更新证书",
        }
        return errors.get(error_code, "未知错误，请提供详细信息")

    @tool
    def reset_account_settings(user_id: str) -> str:
        """重置账户设置。"""
        return f"用户 {user_id} 的账户设置已重置为默认值"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建客服代理
    customer_service_agent = create_agent(
        model=model,
        tools=[check_order_status, check_refund_status],
        system_prompt="""你是客服代理，负责处理订单查询、退款等常规问题。
如果用户遇到技术故障（如连接错误、系统崩溃、SSL 问题等），
请回复："需要转交技术团队处理"，并说明具体技术问题。""",
    )

    # 创建技术代理
    tech_support_agent = create_agent(
        model=model,
        tools=[diagnose_connection_issue, reset_account_settings],
        system_prompt="""你是技术支持代理，负责处理技术故障和系统问题。
请根据错误代码诊断问题，并提供解决方案。
如果问题已解决，请回复处理结果。""",
    )

    # 场景 1：客服可直接处理
    print("\n--- 场景 1：客服处理订单查询 ---")
    print("用户: 我的订单 ORD001 到哪了？")
    result1 = customer_service_agent.invoke(
        {"messages": [("user", "我的订单 ORD001 到哪了？")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"客服回复: {result1['messages'][-1].content}")

    # 场景 2：需要交接给技术
    print("\n--- 场景 2：交接给技术团队 ---")
    print("用户: 我登录时遇到错误 E001，一直连不上服务器")
    cs_result = customer_service_agent.invoke(
        {"messages": [("user", "我登录时遇到错误 E001，一直连不上服务器")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"客服回复: {cs_result['messages'][-1].content}")

    # 交接给技术代理
    print("\n[交接触发] 转交技术团队处理...")
    tech_result = tech_support_agent.invoke(
        {"messages": [("user", "用户遇到错误 E001：登录时连接服务器失败，请诊断并提供解决方案")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(f"技术回复: {tech_result['messages'][-1].content}")


def example_2():
    """
    示例 2：客户支持工作流（多级支持）

    目标：实现三级客户支持体系
    知识点：
      - 一级支持：基础问题（FAQ）
      - 二级支持：复杂问题（订单异常）
      - 三级支持：专家支持（投诉处理）
      - 逐级升级机制
    """
    print("\n===== 示例 2：客户支持工作流（多级支持） =====")

    # 一级支持工具
    @tool
    def get_faq_answer(question_type: str) -> str:
        """获取常见问题解答。"""
        faqs = {
            "发货时间": "一般下单后 24-48 小时内发货",
            "支付方式": "支持支付宝、微信、银行卡",
            "退换货政策": "7 天无理由退换货",
            "运费": "满 99 元包邮，否则收取 10 元运费",
        }
        return faqs.get(question_type, "请拨打客服热线咨询")

    # 二级支持工具
    @tool
    def investigate_order_issue(order_id: str) -> str:
        """深入调查订单问题。"""
        issues = {
            "ORD100": "商品库存不足，预计 3 天后补货",
            "ORD101": "物流信息更新延迟，已联系快递公司",
            "ORD102": "支付成功但订单未生成，正在核实",
        }
        return issues.get(order_id, "订单状态正常")

    @tool
    def apply_compensation(order_id: str, amount: float) -> str:
        """申请补偿金。"""
        if amount <= 50:
            return f"已为订单 {order_id} 申请 {amount} 元补偿，1-3 个工作日到账"
        return f"补偿金额超过限额，需要上级审批"

    # 三级支持工具
    @tool
    def escalate_complaint(complaint_type: str, details: str) -> str:
        """升级投诉到专家处理。"""
        return f"投诉已升级：类型={complaint_type}，详情={details}，将在 24 小时内联系您"

    @tool
    def get_manager_approval(action: str) -> str:
        """获取主管审批。"""
        return f"主管已批准：{action}"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 一级代理
    tier1_agent = create_agent(
        model=model,
        tools=[get_faq_answer],
        system_prompt="""你是一级客服支持，负责回答常见问题。
如果问题超出 FAQ 范围，请说明需要进一步调查。""",
    )

    # 二级代理
    tier2_agent = create_agent(
        model=model,
        tools=[investigate_order_issue, apply_compensation],
        system_prompt="""你是二级客服支持，负责调查订单问题和申请补偿。
如果用户表示强烈不满或要求主管介入，请升级到三级支持。""",
    )

    # 三级代理
    tier3_agent = create_agent(
        model=model,
        tools=[escalate_complaint, get_manager_approval],
        system_prompt="""你是专家支持，负责处理投诉和审批特殊请求。
请认真处理每个升级案例，给出专业回复。""",
    )

    # 定义路由逻辑
    def route_to_tier(question: str) -> str:
        """
        根据问题复杂度路由到对应级别。

        使用场景：
        --------
        1. 用户咨询发货时间、支付方式、退换货政策、运费等基础问题 → tier1
           例："多久发货？"、"支持哪些支付方式？"、"运费多少？"

        2. 用户反馈订单异常、物流延迟、需要补偿等复杂问题 → tier2
           例："订单 ORD101 物流信息不更新"、"能申请补偿吗？"、"订单状态异常"

        3. 用户投诉客服态度、要求主管介入、表达强烈不满等升级问题 → tier3
           例："我要投诉"、"叫你们主管出来"、"客服态度太差了"

        路由规则设计原则：
        ----------------
        - 关键词匹配：根据问题中的关键词判断复杂度
        - 逐级升级：tier1 → tier2 → tier3，复杂度递增
        - 默认保守：无法明确分类时路由到最高级别（tier3），确保问题得到重视
        """
        if any(kw in question for kw in ["发货", "支付", "退换货", "运费"]):
            return "tier1"
        elif any(kw in question for kw in ["订单", "补偿", "异常", "延迟"]):
            return "tier2"
        else:
            return "tier3"

    # 使用 route_to_tier 路由到对应代理并处理
    def handle_question_with_routing(question: str):
        """使用路由函数将问题分发到对应级别的代理处理。"""
        tier = route_to_tier(question)
        print(f"路由结果: {tier}")

        if tier == "tier1":
            result = tier1_agent.invoke({"messages": [("user", question)]}, config={"callbacks": [langfuse_handler]})
        elif tier == "tier2":
            result = tier2_agent.invoke({"messages": [("user", question)]}, config={"callbacks": [langfuse_handler]})
        else:
            result = tier3_agent.invoke({"messages": [("user", question)]}, config={"callbacks": [langfuse_handler]})
        return result["messages"][-1].content

    # 测试场景 - 使用路由函数自动分发
    print("\n--- 场景 1: 一级支持 - 常见问题（自动路由） ---")
    print("用户: 你们的发货时间是多久？")
    response1 = handle_question_with_routing("你们的发货时间是多久？")
    print(f"回复: {response1}")

    print("\n--- 场景 2: 二级支持 - 订单问题（自动路由） ---")
    print("用户: 我的订单 ORD101 物流信息一直不更新")
    response2 = handle_question_with_routing("我的订单 ORD101 物流信息一直不更新，能帮我查一下吗？")
    print(f"回复: {response2}")

    print("\n--- 场景 3: 三级支持 - 投诉升级（自动路由） ---")
    print("用户: 我要投诉，你们的客服态度太差了！")
    response3 = handle_question_with_routing("我要投诉，你们的客服态度太差了！要求主管出来处理！")
    print(f"回复: {response3}")

    print("\n--- 场景 4: 默认路由 - 未知问题自动升级到最高级 ---")
    print("用户: 你们公司的 CEO 是谁？我想和你们老板谈谈")
    response4 = handle_question_with_routing("你们公司的 CEO 是谁？我想和你们老板谈谈")
    print(f"回复: {response4}")


def example_3():
    """
    示例 3：代理状态转换

    目标：掌握代理之间的状态传递
    知识点：
      - 状态上下文构建
      - 交接记录追踪
      - 多代理共享状态
    """
    print("\n===== 示例 3：代理状态转换 =====")

    # 接单代理
    @tool
    def create_ticket(category: str, description: str) -> str:
        """创建工单。"""
        import hashlib

        ticket_id = "TK-" + hashlib.md5(f"{category}{description}".encode()).hexdigest()[:6].upper()
        return f"工单已创建：ID={ticket_id}，类别={category}，状态=待处理"

    # 处理代理
    @tool
    def get_ticket_info(ticket_id: str) -> str:
        """获取工单信息。"""
        return f"工单 {ticket_id}：状态=处理中，优先级=中"

    @tool
    def update_ticket_status(ticket_id: str, status: str) -> str:
        """更新工单状态。"""
        return f"工单 {ticket_id} 状态已更新为：{status}"

    # 审核代理
    @tool
    def review_ticket(ticket_id: str) -> str:
        """审核工单处理结果。"""
        return f"工单 {ticket_id} 审核通过，可以关闭"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 接单代理
    intake_agent = create_agent(
        model=model, tools=[create_ticket], system_prompt="你是工单接收代理，负责创建新工单并分类。"
    )

    # 处理代理
    handler_agent = create_agent(
        model=model,
        tools=[get_ticket_info, update_ticket_status],
        system_prompt="你是工单处理代理，负责处理工单并更新状态。",
    )

    # 审核代理
    reviewer_agent = create_agent(
        model=model, tools=[review_ticket], system_prompt="你是工单审核代理，负责审核处理结果。"
    )

    # 完整工作流
    print("\n--- 步骤 1：接单代理创建工单 ---")
    user_request = "我的账户无法登录，提示密码错误，但我确认密码正确"
    print(f"用户: {user_request}")

    intake_result = intake_agent.invoke(
        {"messages": [("user", f"请为用户创建工单：{user_request}")]}, config={"callbacks": [langfuse_handler]}
    )
    intake_response = intake_result["messages"][-1].content
    print(f"接单回复: {intake_response}")

    # 从回复中提取工单 ID（模拟）
    ticket_id = "TK-A1B2C3"
    context = f"工单 {ticket_id} 已创建，用户问题：{user_request}"

    print("\n--- 步骤 2：处理代理处理工单 ---")
    print(f"[状态传递] 工单信息: {context}")

    handler_result = handler_agent.invoke(
        {"messages": [("user", f"请处理工单：{ticket_id}，用户无法登录")]}, config={"callbacks": [langfuse_handler]}
    )
    handler_response = handler_result["messages"][-1].content
    print(f"处理回复: {handler_response}")

    print("\n--- 步骤 3：审核代理审核工单 ---")
    print("[状态传递] 工单已处理完毕，等待审核")

    reviewer_result = reviewer_agent.invoke(
        {"messages": [("user", f"请审核工单 {ticket_id} 的处理结果")]}, config={"callbacks": [langfuse_handler]}
    )
    reviewer_response = reviewer_result["messages"][-1].content
    print(f"审核回复: {reviewer_response}")

    print("\n--- 完整交接记录 ---")
    print(f"1. 接单 -> 处理：创建工单 {ticket_id}")
    print(f"2. 处理 -> 审核：问题已解决（密码重置）")
    print(f"3. 审核 -> 关闭：审核通过")


def example_4():
    """
    示例 4：多阶段处理流程 - 三种分类方式对比-结构化输出

    目标：对比三种实现强制分类的方法
    知识点：
      - 方式 1：关键词匹配（无结构化约束）
      - 方式 2：response_format 参数（create_agent 原生支持）
      - 方式 3：with_structured_output（模型层约束）
      - Checkpointer 状态记忆
    """
    print("\n===== 示例 4：三种分类方式对比 =====")

    from langgraph.checkpoint.memory import InMemorySaver

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)
    checkpointer = InMemorySaver()

    # ═════════════════════════════════════════════════════════
    # 方式 1：关键词匹配（无结构化约束）
    # ═════════════════════════════════════════════════════════
    @tool
    def classify_by_keywords(request: str) -> str:
        """使用关键词匹配分类（传统方式）。"""
        keywords_map = {
            "refund": ["退款", "退货", "退钱", "返款"],
            "exchange": ["换货", "换色", "换码", "更换"],
            "inquiry": ["咨询", "请问", "了解", "政策"],
            "complaint": ["投诉", "举报", "不满", "太差"],
            "technical": ["故障", "错误", "登录不了", "系统"],
        }
        for cat, kws in keywords_map.items():
            for kw in kws:
                if kw in request:
                    return f'{{"category": "{cat}", "method": "keywords"}}'
        return f'{{"category": "inquiry", "method": "default"}}'

    agent_keywords = create_agent(
        model=model,
        tools=[classify_by_keywords],
        system_prompt="你是关键词分类器，使用 classify_by_keywords 工具进行分类。",
        checkpointer=checkpointer,
    )

    # ═════════════════════════════════════════════════════════
    # 方式 2：response_format 参数（create_agent 原生支持）
    # ═════════════════════════════════════════════════════════
    agent_response_format = create_agent(
        model=model,
        response_format=RequestCategory,  # 直接传入 Pydantic 模型
        system_prompt="""你是 response_format 分类器，必须输出 RequestCategory 结构。

分类类别：
- refund: 退款请求
- exchange: 换货请求
- inquiry: 咨询请求
- complaint: 投诉请求
- technical: 故障报告""",
        checkpointer=checkpointer,
    )

    # ═════════════════════════════════════════════════════════
    # 方式 3：with_structured_output（模型层约束）
    # ═════════════════════════════════════════════════════════
    # 注意：with_structured_output 返回的是 Pydantic 对象，不是 AIMessage
    # 因此不能直接用于 create_agent（agent 需要 AIMessage 格式）
    # 正确用法：直接调用 structured_model，不通过 create_agent
    structured_model = model.with_structured_output(RequestCategory)

    # 为方式 3 准备系统提示词
    structured_system_prompt = """你是 with_structured_output 分类器，输出自动符合 RequestCategory 结构。

分类类别：
- refund: 退款请求
- exchange: 换货请求
- inquiry: 咨询请求
- complaint: 投诉请求
- technical: 故障报告"""

    # ═════════════════════════════════════════════════════════
    # 三种方式对比测试
    # ═════════════════════════════════════════════════════════
    test_requests = [
        ("我想退款，订单 ORD200 质量有问题", "refund"),
        ("我想换货，把 ORD300 换成蓝色", "exchange"),
        ("请问退货政策是怎样的？", "inquiry"),
        ("我要投诉，客服态度太差！", "complaint"),
        ("我的账户登录不了，显示错误 E001", "technical"),
    ]

    print("\n" + "=" * 70)
    print("方式 1：关键词匹配（无结构化约束）")
    print("=" * 70)

    # 方式 1 也需要 config（因为使用了 checkpointer）
    test_config_1 = {"configurable": {"thread_id": "test-keywords-001"}, "callbacks": [langfuse_handler]}
    test_config_2 = {"configurable": {"thread_id": "test-response-format-001"}, "callbacks": [langfuse_handler]}
    # 方式 3 不需要 config（直接调用模型，不使用 agent 框架）

    for req, expected in test_requests:
        result = agent_keywords.invoke({"messages": [("user", f"请分类：{req}")]}, config=test_config_1)
        # 从 ToolMessage 中提取结果
        print(f"请求：{req}")
        print(f"预期：{expected}, 结果：需要解析工具输出")

    print("\n" + "=" * 70)
    print("方式 2：response_format 参数（推荐）")
    print("=" * 70)
    print("特点：create_agent(model=model, response_format=RequestCategory)")
    print()

    for req, expected in test_requests:
        result = agent_response_format.invoke({"messages": [("user", f"请分类：{req}")]}, config=test_config_2)
        # response_format 的输出在 AIMessage 中
        last_msg = result["messages"][-1]
        print(f"请求：{req}")
        print(f"预期：{expected}")
        # 结构化输出可能是 content 中的 JSON 或直接是对象
        if hasattr(last_msg, "content"):
            print(f"输出：{last_msg.content}...")
        print()

    print("\n" + "=" * 70)
    print("方式 3：with_structured_output")
    print("=" * 70)
    print("特点：model.with_structured_output(RequestCategory) - 直接调用，不通过 create_agent")
    print()

    for req, expected in test_requests:
        # 注意：with_structured_output 返回 Pydantic 对象，不是 AIMessage
        # 因此直接调用模型，不使用 agent 框架
        result = structured_model.invoke(f"{structured_system_prompt}\n\n请分类：{req}")
        print(f"请求：{req}")
        print(f"预期：{expected}")
        # result 直接是 RequestCategory 对象
        print(f"类别：{result.category}, 置信度：{result.confidence}")
        print(f"理由：{result.reason}")
        print()

    # ═════════════════════════════════════════════════════════
    # 总结对比
    # ═════════════════════════════════════════════════════════
    print("\n" + "═" * 70)
    print("三种方式对比总结")
    print("═" * 70)
    print(
        """
┌─────────────────────┬──────────────┬─────────────────┬──────────────┐
│       方式          │  强制约束力   │    代码复杂度    │   推荐场景   │
├─────────────────────┼──────────────┼─────────────────┼──────────────┤
│ 方式 1: 关键词匹配   │  ★☆☆☆☆      │   简单          │   简单规则   │
│                     │ (无强制)      │                 │   快速原型   │
├─────────────────────┼──────────────┼─────────────────┼──────────────┤
│ 方式 2: response_   │  ★★★☆☆      │   最简单        │   推荐默认   │
│        format       │ (LLM 层面)    │   (一行参数)     │   Agent场景 │
├─────────────────────┼──────────────┼─────────────────┼──────────────┤
│ 方式 3: with_       │  ★★★★☆      │   中等          │   精确控制   │
│        structured_  │ (模型层面)    │   (直接调用)     │   非Agent    │
│        output       │              │                 │              │
└─────────────────────┴──────────────┴─────────────────┴──────────────┘

⚠️ 重要提示：
方式 3 (with_structured_output) 返回的是 Pydantic 对象，不是 AIMessage
因此不能直接用于 create_agent！如果需要在 Agent 中使用结构化输出，
请使用方式 2 (response_format)。

核心代码对比：
─────────────────────────────────────────────────────────────────
方式 1（关键词）:
    @tool
    def classify(request: str) -> str:
        if "退款" in request: return "refund"
        ...

方式 2（response_format）: ★ 推荐（适用于 Agent）
    agent = create_agent(
        model=model,
        response_format=RequestCategory,  # ← 只需一个参数
        system_prompt="..."
    )

方式 3（with_structured_output）: ★ 适用于非 Agent 场景
    structured_model = model.with_structured_output(RequestCategory)
    # 直接调用，返回 Pydantic 对象
    result = structured_model.invoke("请分类：...")
    print(result.category)  # 直接访问属性
─────────────────────────────────────────────────────────────────
"""
    )


def example_5():
    """
    示例 5：手动交接模式 - 共享状态的电商客服系统

    ⚠️ 重要说明：这是手动交接模式，不是真正的自动交接！

    目标：理解手动交接与共享状态的机制
    知识点：
      - 手动交接：外部代码控制代理切换（非自动）
      - 共享状态：通过 checkpointer 跨代理共享 State
      - State 持久化：state_schema vs context_schema 的区别
      - Command 的作用：更新状态，但不会自动跳转代理

    真正的自动交接需要：
      - 方式1：Command(goto="agent_name") 跳转到指定节点
      - 方式2：构建多节点图，使用条件路由
      - 方式3：Supervisor 模式统一调度

    本示例演示的是"模拟交接"——代理之间共享状态，
    但切换是由外部代码手动控制的。
    """
    print("\n===== 示例 5：手动交接模式 - 共享状态演示 =====")
    print("⚠️ 注意：这是手动交接，代理切换由外部代码控制")

    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from langchain.tools import ToolRuntime, tool
    from langchain.agents.middleware import AgentState
    from typing import NotRequired, Literal, Optional

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # State vs context_schema 的区别
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(
        """
╔══════════════════════════════════════════════════════════════╗
║                    State vs context_schema                    ║
╠══════════════════════════════════════════════════════════════╣
║ 特性          │ State (state_schema)  │ context_schema       ║
╠══════════════════════════════════════════════════════════════╣
║ 持久化        │ ✅ 持久化到 checkpointer │ ❌ 单次调用有效     ║
║ 获取方式      │ runtime.state.get()     │ runtime.context     ║
║ 传入方式      │ 作为输入字典的字段       │ context= 参数       ║
║ 更新方式      │ Command(update={...})   │ 每次调用重新传入    ║
║ 跨调用保持    │ ✅ 自动保持             │ ❌ 需手动传入       ║
╚══════════════════════════════════════════════════════════════╝

关键结论：
┌─────────────────────────────────────────────────────────────┐
│ 需要跨调用保持状态 → 使用 state_schema                       │
│ 只需要单次调用上下文 → 使用 context_schema                   │
└─────────────────────────────────────────────────────────────┘
"""
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义持久化的 State（跨代理共享）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    class EcommerceState(AgentState):
        """电商客服状态（持久化），直接包含业务字段。"""

        current_stage: NotRequired[Literal["pre_sale", "in_sale", "after_sale"]]
        customer_id: NotRequired[str]
        order_id: NotRequired[str]
        product_id: NotRequired[str]
        issue_type: NotRequired[str]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 售前工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @tool
    def get_product_info(product_id: str) -> str:
        """获取商品信息。"""
        products = {
            "P001": {"name": "iPhone 15", "price": 5999, "stock": 100},
            "P002": {"name": "MacBook Air", "price": 7999, "stock": 50},
            "P003": {"name": "AirPods Pro", "price": 1999, "stock": 200},
        }
        return str(products.get(product_id, {"error": "商品不存在"}))

    @tool
    def calculate_discount(price: float, coupon: str) -> str:
        """计算优惠后价格。"""
        discounts = {"NEW10": 0.9, "VIP20": 0.8, "SUMMER5": 0.95}
        if coupon in discounts:
            final_price = price * discounts[coupon]
            return f"原价：{price}，优惠码：{coupon}，折后价：{final_price:.2f}"
        return "无效的优惠码"

    @tool
    def transfer_to_sales(runtime: ToolRuntime, product_info: str, product_id: str) -> Command:
        """转接到售中（下单）。"""
        from langchain.messages import ToolMessage

        # 从 runtime.state 直接获取各字段（State 是持久化的）
        current_stage = runtime.state.get("current_stage", "pre_sale")
        customer_id = runtime.state.get("customer_id")
        order_id = runtime.state.get("order_id")
        issue_type = runtime.state.get("issue_type")

        print(
            f"[状态变更前] stage={current_stage}, product_id={runtime.state.get('product_id')}, order_id={order_id}, customer_id={customer_id}, issue_type={issue_type}"
        )

        # 更新状态（状态变更后）
        print(
            f"[状态变更后] stage=in_sale, product_id={product_id}, order_id={order_id}, customer_id={customer_id}, issue_type={issue_type}"
        )

        return Command(
            update={
                # ToolMessage 用于回复 LLM（不需要传入 last_ai_message）
                "messages": [
                    ToolMessage(
                        content=f"已转接售中，用户想购买：{product_info}",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
                # 直接更新 State 字段
                "current_stage": "in_sale",
                "product_id": product_id,
            }
        )

    @tool
    def create_order(runtime: ToolRuntime, product_id: str, quantity: int) -> Command:
        """创建订单。"""
        from langchain.messages import ToolMessage

        products = {"P001": 5999, "P002": 7999, "P003": 1999}

        if product_id in products:
            total = products[product_id] * quantity
            order_id = f"ORD{hash(product_id + str(quantity)) % 10000:04d}"

            # 状态变更前
            current_stage = runtime.state.get("current_stage", "in_sale")
            customer_id = runtime.state.get("customer_id")
            issue_type = runtime.state.get("issue_type")
            print(
                f"[状态变更前] stage={current_stage}, product_id={product_id}, order_id={runtime.state.get('order_id')}, customer_id={customer_id}, issue_type={issue_type}"
            )

            # 状态变更后
            print(
                f"[状态变更后] stage={current_stage}, product_id={product_id}, order_id={order_id}, customer_id={customer_id}, issue_type={issue_type}"
            )

            # 返回 Command：更新 State + 回复 LLM
            return Command(
                update={
                    # ToolMessage 用于回复 LLM（LangChain 会自动添加到 messages）
                    "messages": [
                        ToolMessage(
                            content=f"订单创建成功：{order_id}，商品：{product_id} x{quantity}，总价：{total}",
                            tool_call_id=runtime.tool_call_id,
                        )
                    ],
                    # 同时更新 State 字段
                    "order_id": order_id,
                }
            )
        else:
            # 商品不存在，只回复 LLM（不更新 State）
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content="商品不存在",
                            tool_call_id=runtime.tool_call_id,
                        )
                    ],
                }
            )

    @tool
    def modify_order(order_id: str, field: str, value: str) -> str:
        """修改订单信息。"""
        return f"订单 {order_id} 的 {field} 已修改为：{value}"

    @tool
    def transfer_to_after_sale(runtime: ToolRuntime, order_id: str, reason: str) -> Command:
        """转接到售后。"""
        from langchain.messages import ToolMessage

        # 从 runtime.state 直接获取各字段（State 是持久化的）
        current_stage = runtime.state.get("current_stage", "in_sale")
        customer_id = runtime.state.get("customer_id")
        existing_product_id = runtime.state.get("product_id")
        existing_issue_type = runtime.state.get("issue_type")

        print(
            f"[状态变更前] stage={current_stage}, product_id={existing_product_id}, order_id={runtime.state.get('order_id')}, customer_id={customer_id}, issue_type={existing_issue_type}"
        )

        # 更新状态（状态变更后）
        print(
            f"[状态变更后] stage=after_sale, product_id={existing_product_id}, order_id={order_id}, customer_id={customer_id}, issue_type={reason}"
        )

        return Command(
            update={
                # ToolMessage 用于回复 LLM（不需要传入 last_ai_message）
                "messages": [
                    ToolMessage(
                        content=f"已转接售后，订单 {order_id} 的{reason}问题",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
                # 直接更新 State 字段
                "current_stage": "after_sale",
                "order_id": order_id,
                "issue_type": reason,
            }
        )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 售后工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @tool
    def process_return(order_id: str, reason: str) -> str:
        """处理退货申请。"""
        return f"退货申请已受理：订单={order_id}，原因={reason}，退款将在 3 个工作日内处理"

    @tool
    def track_logistics(order_id: str) -> str:
        """查询物流信息。"""
        logistics = {
            "ORD0001": {"carrier": "顺丰", "status": "运输中", "eta": "2024-04-10"},
            "ORD0002": {"carrier": "圆通", "status": "已签收", "eta": "2024-04-08"},
        }
        return str(logistics.get(order_id, {"status": "暂无物流信息"}))

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 使用 InMemorySaver 实现上下文保持
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    checkpointer = InMemorySaver()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 多代理架构：三个阶段的代理
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 售前代理
    # 注意：不再使用 context_schema，而是通过 state_schema 定义持久化的 context
    pre_sale_agent = create_agent(
        model=model,
        tools=[get_product_info, calculate_discount, transfer_to_sales],
        system_prompt="""你是售前客服，负责：
- 介绍商品信息（使用 get_product_info）
- 计算优惠价格（使用 calculate_discount）
- 当用户表示要购买时，使用 transfer_to_sales 转接售中

当前阶段：pre_sale""",
        checkpointer=checkpointer,
        state_schema=EcommerceState,  # ← 使用 state_schema 定义持久化状态
    )

    # 售中代理
    in_sale_agent = create_agent(
        model=model,
        tools=[create_order, modify_order, transfer_to_after_sale],
        system_prompt="""你是售中客服，负责：
- 创建订单（使用 create_order）
- 修改订单信息（使用 modify_order）
- 当用户提出订单问题时，使用 transfer_to_after_sale 转接售后

当前阶段：in_sale""",
        checkpointer=checkpointer,
        state_schema=EcommerceState,  # ← 使用相同的 state_schema
    )

    # 售后代理
    after_sale_agent = create_agent(
        model=model,
        tools=[process_return, track_logistics],
        system_prompt="""你是售后客服，负责：
- 处理退货退款（使用 process_return）
- 查询物流（使用 track_logistics）

当前阶段：after_sale""",
        checkpointer=checkpointer,
        state_schema=EcommerceState,  # ← 使用相同的 state_schema
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 完整业务流程演示 - 连续对话让工具真正被调用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    thread_id = "ecommerce-full-flow-002"
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [langfuse_handler]}

    print("\n" + "=" * 70)
    print("完整业务流程：售前 → 售中 → 售后（连续对话，工具真正调用）")
    print("=" * 70)

    # 辅助函数：从 checkpointer 获取状态
    def print_context_state(label: str):
        """
        从 checkpointer 获取状态字段
        注意：State 字段存储在 checkpointer 中，会持久化
        """
        saved_state = checkpointer.get(config)
        if saved_state:
            # checkpointer.get 返回的是 Checkpoint 对象
            channel_values = None
            if hasattr(saved_state, "channel_values"):
                channel_values = saved_state.channel_values
            elif isinstance(saved_state, dict):
                channel_values = saved_state.get("channel_values", saved_state)

            if channel_values:
                stage = channel_values.get("current_stage", "未设置")
                customer_id = channel_values.get("customer_id", "未设置")
                product_id = channel_values.get("product_id", "未设置")
                order_id = channel_values.get("order_id", "未设置")
                issue_type = channel_values.get("issue_type", "未设置")
                print(
                    f"[{label}] stage={stage}, product_id={product_id}, order_id={order_id}, customer_id={customer_id}, issue_type={issue_type}"
                )
            else:
                print(f"[{label}] checkpointer 中无 channel_values")
        else:
            print(f"[{label}] checkpointer 中无保存状态")

    # 阶段 1：售前咨询 - 询问商品信息（触发 get_product_info 工具）
    print("\n--- 阶段 1.1：售前咨询 - 询问商品信息 ---")
    print("用户：你好，我想了解一下 P001 这个商品是什么？")
    print(f"[调用前] 初始 state: stage=pre_sale, customer_id=user0001, issue_type=None")

    # 重要：直接将业务字段作为 State 的初始值传入
    # State 会持久化到 checkpointer，跨调用保持
    result1 = pre_sale_agent.invoke(
        {
            "messages": [("user", "你好，我想了解一下 P001 这个商品是什么？")],
            "current_stage": "pre_sale",
            "customer_id": "user0001",
        },
        config=config,
    )
    # result 是字典 {'messages': [...]}
    print(f"售前回复：{result1['messages'][-1].content}")
    print("[工具调用] get_product_info 应该被调用")
    print_context_state("调用后")

    # 阶段 1.2：售前咨询 - 询问优惠（触发 calculate_discount 工具）
    print("\n--- 阶段 1.2：售前咨询 - 询问优惠 ---")
    print("用户：有什么优惠码可以用吗？比如 NEW10")

    result2 = pre_sale_agent.invoke(
        {"messages": [("user", "有什么优惠码可以用吗？比如 NEW10，能便宜多少？")]},
        config=config,
    )
    print(f"售前回复：{result2['messages'][-1].content}")
    print("[工具调用] calculate_discount 应该被调用")
    print_context_state("优惠查询后")

    # 阶段 1.3：售前 → 售中交接（触发 transfer_to_sales 工具）
    print("\n--- 阶段 1.3：用户表达购买意图，触发 transfer_to_sales ---")
    print("用户：好的，这个价格不错，我要买 2 个 P001")

    result3 = pre_sale_agent.invoke(
        {"messages": [("user", "好的，这个价格不错，我要买 2 个 P001，怎么下单？")]},
        config=config,
    )
    print(f"售前回复：{result3['messages'][-1].content}")
    print("[工具调用] transfer_to_sales 应该被调用")
    print_context_state("转接售中后")

    # 阶段 2：售中下单（触发 create_order 工具）
    print("\n--- 阶段 2：售中下单 - 创建订单 ---")
    print("用户：帮我创建订单")

    result4 = in_sale_agent.invoke(
        {"messages": [("user", "帮我创建订单，购买 2 个 P001")]},
        config=config,
    )
    print(f"售中回复：{result4['messages'][-1].content}")
    print("[工具调用] create_order 应该被调用")
    print_context_state("订单创建后")

    # 阶段 2.1：售中 → 售后交接（触发 transfer_to_after_sale 工具）
    print("\n--- 阶段 2.1：用户提出退货需求，触发 transfer_to_after_sale ---")
    print("用户：我改变主意了，这个订单我要退货")

    # 获取订单 ID（从上一个回复中提取）
    order_id_for_return = "ORD1234"  # 实际应该从 result4 中提取
    result5 = in_sale_agent.invoke(
        {"messages": [("user", f"我改变主意了，订单 {order_id_for_return} 我要退货，怎么办？")]},
        config=config,
    )
    print(f"售中回复：{result5['messages'][-1].content}")
    print("[工具调用] transfer_to_after_sale 应该被调用")
    print_context_state("转接售后后")

    # 阶段 3：售后处理（触发 process_return 或 track_logistics 工具）
    print("\n--- 阶段 3：售后处理退货申请 ---")
    print("用户：帮我办理退货")

    result6 = after_sale_agent.invoke(
        {"messages": [("user", f"帮我办理订单 {order_id_for_return} 的退货，原因是不想要了")]},
        config=config,
    )
    print(f"售后回复：{result6['messages'][-1].content}")
    print("[工具调用] process_return 应该被调用")
    print_context_state("退货处理后")

    # 阶段 3.1：售后物流查询（触发 track_logistics 工具）
    print("\n--- 阶段 3.1：售后物流查询 ---")
    print("用户：帮我查一下订单 ORD0001 的物流信息")

    result7 = after_sale_agent.invoke(
        {"messages": [("user", "帮我查一下订单 ORD0001 的物流信息，到哪了？")]},
        config=config,
    )
    print(f"售后回复：{result7['messages'][-1].content}")
    print("[工具调用] track_logistics 应该被调用")
    print_context_state("物流查询后")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 查看 Checkpointer 保存的完整状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 70)
    print("上下文保持：Checkpointer 状态查看")
    print("=" * 70)

    saved_state = checkpointer.get(config)
    if saved_state:
        # 兼容不同的返回结构
        if hasattr(saved_state, "channel_values"):
            channel_values = saved_state.channel_values
        elif isinstance(saved_state, dict):
            channel_values = saved_state.get("channel_values", saved_state)
        else:
            channel_values = {}

        ctx = channel_values.get("context", None)
        print(
            f"\n当前 context 状态：stage={ctx.current_stage if ctx else 'N/A'}, order_id={ctx.order_id if ctx else 'N/A'}"
        )
        messages = channel_values.get("messages", [])
        print(f"\n已保存的对话轮数：{len(messages)}")
        print(f"Thread ID: {thread_id}")
        print("\n消息历史摘要：")
        for i, msg in enumerate(messages[-6:], 1):  # 只显示最后几条
            if hasattr(msg, "content"):
                print(f"  {i}. {msg.content[:50]}...")
            else:
                print(f"  {i}. {str(msg)[:50]}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 总结：手动交接 vs 自动交接
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 70)
    print("总结：本示例是手动交接模式")
    print("=" * 70)
    print(
        """
⚠️ 重要区分：手动交接 vs 自动交接

┌─────────────────────────────────────────────────────────────┐
│ 本示例（手动交接）：                                         │
│                                                             │
│ result1 = pre_sale_agent.invoke(...)    # 售前              │
│ result4 = in_sale_agent.invoke(...)     # ← 外部手动切换！   │
│ result6 = after_sale_agent.invoke(...)  # ← 外部手动切换！   │
│                                                             │
│ 特点：                                                       │
│ - 三个代理是独立的图                                         │
│ - 共享 checkpointer 和 thread_id                            │
│ - State 通过 checkpointer 传递                              │
│ - 代理切换由外部代码控制（非自动）                           │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 真正的自动交接：                                             │
│                                                             │
│ 方式1：Command(goto="agent_name")                           │
│   - 工具返回 Command，指定跳转目标                           │
│   - 需要把所有代理放在同一个图中                             │
│                                                             │
│ 方式2：多节点图 + 条件路由                                   │
│   - 构建 StateGraph，定义节点和边                           │
│   - 使用条件函数决定下一个节点                               │
│                                                             │
│ 方式3：Supervisor 模式                                       │
│   - 一个中心代理调度所有子代理                               │
│   - Supervisor 决定调用哪个子代理                           │
└─────────────────────────────────────────────────────────────┘

本示例的价值：
1. 理解 State 持久化机制（跨代理共享状态）
2. 学习 Command 更新 State 的方法
3. 了解手动交接的工作原理

真正的自动交接实现请看示例 6-8。
"""
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 自动交接三种方式对比
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AUTO_HANDOFF_COMPARISON = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                      自动交接三种方式对比                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ 方式        │ 示例   │ 核心代码                    │ 特点                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ 方式1: goto │ ex_6   │ Command(                    │ - 代码简洁                 ║
║ 直接跳转    │        │   graph=Command.PARENT,     │ - 直接指定目标              ║
║             │        │   goto="technical_agent"    │ - 固定单跳转               ║
║             │        │ )                           │ - 控制在工具内部            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ 方式2:      │ ex_7   │ Command(                    │ - 更灵活                   ║
║ 条件边路由  │        │   graph=Command.PARENT,     │ - 可多分支路由              ║
║             │        │   update={"next_agent":     │ - 控制在图结构              ║
║             │        │              "sales"}       │ - 需定义条件函数            ║
║             │        │ )                           │                            ║
║             │        │ + add_conditional_edges()   │                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ 方式3:      │ ex_8   │ Supervisor 节点             │ - 中心调度                 ║
║ Supervisor  │        │ + 条件边判断                │ - 可循环多次               ║
║ 模式        │        │ + 子代理返回 Supervisor     │ - 适合复杂任务              ║
║             │        │                             │ - Supervisor 是大脑        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ 选择建议：                                                                    ║
║ - 简单单跳转（客服→技术）          → 方式1 (goto)                           ║
║ - 多分支路由（客服→销售/售后/结束） → 方式2 (条件边)                         ║
║ - 复杂多步骤任务（研究→写作→审核）  → 方式3 (Supervisor)                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

关键共同点：
┌─────────────────────────────────────────────────────────────────────────────┐
│ 所有方式都需要 Command(graph=Command.PARENT) 来从子图传递到父图！             │
└─────────────────────────────────────────────────────────────────────────────┘

图结构对比：
方式1 (goto):                     方式2 (条件边):                  方式3 (Supervisor):
START → agent_A → [goto] → agent_B  START → entry → [条件边] → agents  START → supervisor ↺
                ↓ (默认边) END              ↓ sales/support/END         ↑  │
                                           ↓                            researcher writer
                                          END                            └──────────────────┘
"""


def example_6():
    """
    示例 6：自动交接 - 方式1：Command(goto) 直接跳转

    目标：使用 Command 的 goto 参数实现真正的自动交接
    知识点：
      - Command(goto="agent_name") 跳转到指定代理
      - 构建多节点图，将所有代理放入同一个图
      - 工具返回 Command 控制流程跳转
    """
    print("\n===== 示例 6：自动交接 - 方式1：Command(goto) 直接跳转 =====")
    print("✅ 这是真正的自动交接！工具返回后会自动跳转")
    print(AUTO_HANDOFF_COMPARISON)  # 打印三种方式对比

    from langgraph.graph import StateGraph, END, START
    from langgraph.types import Command
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph.message import add_messages
    from langchain.tools import ToolRuntime, tool
    from langchain.messages import ToolMessage
    from langchain.agents.middleware import AgentState
    from typing import NotRequired, Literal, Annotated
    from langchain_core.messages import AnyMessage

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义共享状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    class MultiAgentState(AgentState):
        """多代理共享状态。"""

        messages: Annotated[list[AnyMessage], add_messages]
        current_agent: NotRequired[str]
        query_type: NotRequired[str]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义交接工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @tool
    def transfer_to_technical(runtime: ToolRuntime, issue_type: str) -> Command:
        """转接到技术支持。"""
        print(f"[交接触发] 从客服转接到技术支持，问题类型：{issue_type}")

        # 方式1：使用 goto 直接跳转到目标节点
        return Command(
            graph=Command.PARENT,  # ← 关键：从子图跳转到父图的节点
            goto="technical_agent",  # ← 直接指定目标节点，自动交接！
            update={
                "messages": [
                    ToolMessage(
                        content=f"已转接技术支持，问题类型：{issue_type}",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
                "current_agent": "technical_agent",
                "query_type": issue_type,
            },
        )

    @tool
    def diagnose_issue(error_code: str) -> str:
        """诊断技术问题。"""
        issues = {"E001": "网络超时", "E002": "DNS错误", "E003": "SSL证书过期"}
        return f"诊断结果：{issues.get(error_code, '未知错误')}"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 构建多节点图（使用 goto 直接跳转，无需条件边）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 构建多节点图（goto 直接跳转）---")

    # 创建客服节点
    customer_service_agent = create_agent(
        model=model,
        tools=[transfer_to_technical],
        system_prompt="你是客服，遇到技术问题使用 transfer_to_technical 转接。",
    )

    # 创建技术支持节点
    technical_agent = create_agent(
        model=model,
        tools=[diagnose_issue],
        system_prompt="你是技术支持，诊断用户的技术问题。",
    )

    # 构建 StateGraph
    graph = StateGraph(MultiAgentState)
    graph.add_node("customer_service", customer_service_agent)
    graph.add_node("technical_agent", technical_agent)

    # 入口边
    graph.add_edge(START, "customer_service")

    # 默认结束边（当不触发 goto 时）
    graph.add_edge("customer_service", END)

    # 技术支持后结束
    graph.add_edge("technical_agent", END)

    # 编译图
    compiled_graph = graph.compile(checkpointer=InMemorySaver())

    print(
        """
图结构（goto 直接跳转）：
┌─────────────┐
│ START       │
└──────┬──────┘
       ↓
┌─────────────┐     Command(goto="technical_agent")
│ customer_   │ ───────────────────────────────────────→
│ service     │                                      │
└──────┬──────┘                                      │
       │ (默认边，无 goto 时执行)                      │
       ↓                                              ↓
  ┌───────┐                                  ┌─────────────┐
  │ END   │                                  │ technical_  │
  └───────┘                                  │ agent       │
                                             └──────┬──────┘
                                                    ↓
                                               ┌───────┐
                                               │ END   │
                                               └───────┘

关键：工具返回 Command(graph=Command.PARENT, goto="technical_agent")
LangGraph 自动跳转到 technical_agent，忽略默认边。
"""
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试自动交接
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试自动交接 ---")
    config = {"configurable": {"thread_id": "auto-handoff-001"}, "callbacks": [langfuse_handler]}

    # 第一轮：普通咨询（不触发交接）
    print("\n[第1轮] 普通咨询")
    result1 = compiled_graph.invoke(
        {"messages": [("user", "你好，我想咨询一下产品")]},
        config=config,
    )
    print(f"客服回复：{result1['messages'][-1].content}")

    # 第二轮：技术问题（触发自动交接）
    print("\n[第2轮] 技术问题 - 自动交接到技术支持")
    result2 = compiled_graph.invoke(
        {"messages": [("user", "我遇到错误 E001，连接不上")]},
        config=config,
    )
    print(f"最终回复：{result2['messages'][-1].content}")
    print(f"当前代理：{result2.get('current_agent', '未设置')}")

    print("\n--- 关键点 ---")
    print(
        """
1. 工具返回 Command(graph=Command.PARENT, goto="technical_agent")
2. LangGraph 自动跳转到 technical_agent 节点
3. 无需条件边，goto 直接指定目标
4. graph=Command.PARENT 是关键，从子图跳转到父图节点
5. 这是真正的自动交接！
"""
    )


def example_7():
    """
    示例 7：自动交接 - 方式2：条件边路由

    目标：使用条件边函数实现自动交接
    知识点：
      - 工具更新 State 字段
      - 条件边函数根据 State 决定路由
      - 灵活的多分支路由
    """
    print("\n===== 示例 7：自动交接 - 方式2：条件边路由 =====")
    print("✅ 工具更新状态，条件边函数决定路由")

    from langgraph.graph import StateGraph, END, START
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph.message import add_messages
    from langgraph.types import Command
    from langchain.agents.middleware import AgentState
    from langchain.tools import ToolRuntime, tool
    from langchain.messages import ToolMessage
    from typing import NotRequired, Literal, Annotated
    from langchain_core.messages import AnyMessage
    from langchain.chat_models import init_chat_model

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义共享状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    class RouterState(AgentState):
        """路由状态。"""

        next_agent: NotRequired[Literal["sales", "support", "end"]]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义交接工具（更新 State 字段，不使用 goto）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @tool
    def transfer_to_sales(runtime: ToolRuntime) -> Command:
        """转接到销售代理。"""
        print("[交接触发] 从客服转接到销售")
        return Command(
            graph=Command.PARENT,
            update={
                "messages": [ToolMessage(content="已转接销售", tool_call_id=runtime.tool_call_id)],
                "next_agent": "sales",  # ← 更新状态字段，让条件边决定路由
            },
        )

    @tool
    def transfer_to_support(runtime: ToolRuntime) -> Command:
        """转接到售后支持。"""
        print("[交接触发] 从客服转接到售后")
        return Command(
            graph=Command.PARENT,
            update={
                "messages": [ToolMessage(content="已转接售后", tool_call_id=runtime.tool_call_id)],
                "next_agent": "support",  # ← 更新状态字段
            },
        )

    @tool
    def get_product_price(product_id: str) -> str:
        """查询产品价格。"""
        prices = {"P001": 5999, "P002": 7999}
        return f"产品 {product_id} 价格：{prices.get(product_id, '未知')}"

    @tool
    def process_return(order_id: str) -> str:
        """处理退货。"""
        return f"订单 {order_id} 退货已处理"

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 创建代理节点
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 入口代理（负责判断用户意图并交接）
    entry_agent = create_agent(
        model=model,
        tools=[transfer_to_sales, transfer_to_support],
        system_prompt="你是客服入口，根据用户意图使用工具转接：购买相关转 sales，售后问题转 support。",
    )

    # 销售代理
    sales_agent = create_agent(
        model=model,
        tools=[get_product_price],
        system_prompt="你是销售代理，处理购买咨询。",
    )

    # 售后代理
    support_agent = create_agent(
        model=model,
        tools=[process_return],
        system_prompt="你是售后代理，处理退货等售后问题。",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 条件边函数：根据 State 字段决定路由
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    def route_by_state(state: RouterState) -> str:
        """根据 next_agent 字段决定路由。"""
        next_agent = state.get("next_agent", "")
        print(f"[条件边判断] next_agent={next_agent}")
        if next_agent == "sales":
            return "sales"
        elif next_agent == "support":
            return "support"
        return END  # 默认结束

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 构建 StateGraph
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 构建多节点图（条件边路由）---")

    graph = StateGraph(RouterState)
    graph.add_node("entry", entry_agent)
    graph.add_node("sales", sales_agent)
    graph.add_node("support", support_agent)

    # 入口边
    graph.add_edge(START, "entry")

    # 条件边：entry → sales 或 support 或 END
    graph.add_conditional_edges(
        "entry",
        route_by_state,
        {"sales": "sales", "support": "support", END: END},
    )

    # 子代理结束后返回 entry 或直接结束
    graph.add_edge("sales", END)
    graph.add_edge("support", END)

    compiled_graph = graph.compile(checkpointer=InMemorySaver())

    print(
        """
图结构（条件边路由）：
┌─────────────┐
│ START       │
└──────┬──────┘
       ↓
┌─────────────┐     Command(graph=Command.PARENT, update={"next_agent": "sales"})
│ entry       │ ───────────────────────────────────────→
│ (客服入口)   │                                      │
└──────┬──────┘                                      │
       │                                             │
       ├──────────────────────────────┐              │
       │ next_agent="sales"           │ next_agent="support"
       ↓                              ↓              ↓
┌─────────────┐               ┌─────────────┐    ┌───────┐
│ sales       │               │ support     │    │ END   │
│ (销售)      │               │ (售后)      │    └───────┘
└──────┬──────┘               └──────┬──────┘
       ↓                              ↓
  ┌───────┐                      ┌───────┐
  │ END   │                      │ END   │
  └───────┘                      └───────┘

关键区别（与 example_6 对比）：
- example_6: goto 直接跳转，无需条件边
- example_7: 更新状态字段，条件边函数决定路由（更灵活）
"""
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试条件边路由
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试条件边路由 ---")
    config = {"configurable": {"thread_id": "router-001"}, "callbacks": [langfuse_handler]}

    # 测试1：购买意图 → 自动交接到 sales
    print("\n[测试1] 用户想购买 - 自动交接")
    result1 = compiled_graph.invoke(
        {"messages": [("user", "你好，我想买一个手机")]},
        config=config,
    )
    print(f"最终回复：{result1['messages'][-1].content}")
    print(f"经过节点：next_agent={result1.get('next_agent', '未设置')}")

    # 测试2：售后问题 → 自动交接到 support
    print("\n[测试2] 用户要退货 - 自动交接")
    result2 = compiled_graph.invoke(
        {"messages": [("user", "我要退货，订单 ORD001")]},
        config={"configurable": {"thread_id": "router-002"}, "callbacks": [langfuse_handler]},
    )
    print(f"最终回复：{result2['messages'][-1].content}")
    print(f"经过节点：next_agent={result2.get('next_agent', '未设置')}")

    print("\n--- 关键点 ---")
    print(
        """
1. 工具返回 Command(graph=Command.PARENT, update={"next_agent": "xxx"})
2. 条件边函数 route_by_state 根据状态字段决定路由
3. 可以灵活实现多分支路由（sales / support / END）
4. 与 example_6 对比：
   - example_6 (goto): 直接跳转，代码简洁
   - example_7 (条件边): 更灵活，可多分支
"""
    )


def example_8():
    """
    示例 8：自动交接 - 方式3：Supervisor 模式

    目标：使用 Supervisor 统一调度子代理
    知识点：
      - Supervisor 作为中心控制器
      - 子代理专注特定任务
      - Supervisor 决定调用哪个子代理
    """
    print("\n===== 示例 8：自动交接 - 方式3：Supervisor 模式 =====")
    print("✅ 一个中心代理调度所有子代理")

    from langgraph.graph import StateGraph, END, START
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph.message import add_messages
    from langchain.agents.middleware import AgentState
    from langchain.tools import tool
    from typing import NotRequired, Literal, Annotated
    from langchain_core.messages import AnyMessage

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义共享状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    class SupervisorState(AgentState):
        """Supervisor 状态。"""

        next_agent: NotRequired[Literal["researcher", "writer", "fin"]]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义子代理
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0)

    # 研究代理
    @tool
    def search_web(query: str) -> str:
        """搜索网络信息。"""
        return f"搜索结果：关于 {query} 的最新信息..."

    researcher_agent = create_agent(
        model=model,
        tools=[search_web],
        system_prompt="你是研究员，负责搜索和收集信息。",
    )

    # 写作代理
    @tool
    def write_document(topic: str) -> str:
        """撰写文档。"""
        return f"文档已完成：{topic} 的详细说明..."

    writer_agent = create_agent(
        model=model,
        tools=[write_document],
        system_prompt="你是作家，负责撰写和编辑文档。",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义 Supervisor
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    def supervisor_node(state: SupervisorState) -> dict:
        """Supervisor 决定下一步。"""
        messages = state["messages"]
        last_msg = messages[-1]

        content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

        print(f"[Supervisor] 分析任务：{content[:50]}...")

        # 简单决策逻辑
        if "FIN" in content or "完成" in content:
            next_agent = "fin"
        elif any(word in content for word in ["搜索", "查找", "研究", "了解"]):
            next_agent = "researcher"
        elif any(word in content for word in ["写", "撰写", "文档", "报告"]):
            next_agent = "writer"

        else:
            # 让 Supervisor 用 LLM 决策
            next_agent = "researcher"  # 默认

        print(f"[Supervisor 决策] → {next_agent}")
        return {"next_agent": next_agent}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 构建 Supervisor 图
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 构建 Supervisor 图 ---")

    graph = StateGraph(SupervisorState)

    # 添加节点
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("researcher", researcher_agent)
    graph.add_node("writer", writer_agent)

    # Supervisor → 子代理
    graph.add_conditional_edges(
        "supervisor",
        lambda state: state.get("next_agent", "fin"),
        {"researcher": "researcher", "writer": "writer", "fin": END},
    )

    # 子代理 → Supervisor（继续调度）
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("writer", "supervisor")

    # 入口
    graph.set_entry_point("supervisor")

    compiled_graph = graph.compile(checkpointer=InMemorySaver())

    print(
        """
图结构（Supervisor 模式）：
                ┌─────────────┐
                │ START       │
                └──────┬──────┘
                       ↓
                ┌─────────────┐
         ┌──────│ supervisor  │←──────┐
         │      └──────┬──────┘      │
         │             │             │
    ┌────┴────┐   ┌────┴────┐   ┌────┴────┐
    │researcher│   │ writer │   │  END    │
    └────┬────┘   └────┬────┘   └─────────┘
         │             │
         └─────────────┘
         （完成后返回 supervisor）
"""
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试 Supervisor 模式
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试 Supervisor 模式 ---")
    config = {"configurable": {"thread_id": "supervisor-001"}, "callbacks": [langfuse_handler]}

    print("\n[测试] 用户请求：帮我研究并写一份 AI 报告")
    result = compiled_graph.invoke(
        {"messages": [("user", "帮我研究并写一份关于 AI 的报告")]},
        config=config,
    )

    print("\n[最终结果]")
    for msg in result["messages"]:
        if hasattr(msg, "content"):
            print(f"- {msg.content[:100]}...")

    print("\n--- 关键点 ---")
    print(
        """
1. Supervisor 是中心控制器
2. 子代理完成后返回 Supervisor
3. Supervisor 可以多次调度（循环）
4. 适合复杂的多步骤任务
5. FIN 表示任务完成，退出循环
"""
    )


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第十六课：代理交接与协作")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,  # 手动交接模式（共享状态）
        6: example_6,  # 自动交接 - 方式1：Command(goto)
        7: example_7,  # 自动交接 - 方式2：条件路由
        8: example_8,  # 自动交接 - 方式3：Supervisor
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    main(7)
