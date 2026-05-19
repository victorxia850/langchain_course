"""
路由器与动态路由
================
第十七课：LangChain 多代理系统 - 智能路由系统
模块：5.3
目标：掌握路由器模式与动态路由决策
知识点：
  - 基础路由器设计与实现
  - 多源知识库路由
  - 动态路由决策机制
  - 路由策略优化
  - 智能咨询系统实战
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：基础路由器（按问题类型路由）

    目标：实现按问题类型路由到不同代理
    知识点：
      - 路由器代理的设计模式
      - 意图识别与分类
      - 目标代理选择逻辑
    """
    print("\n===== 示例 1：基础路由器（按问题类型路由） =====")

    # 技术问题工具
    @tool
    def solve_code_issue(language: str, error_desc: str) -> str:
        """解决编程问题。"""
        solutions = {
            "python": "检查缩进、导入语句和变量名拼写",
            "java": "检查类名、包声明和依赖配置",
            "javascript": "检查语法错误、异步处理和 DOM 操作",
        }
        return f"针对 {language} 的建议: {solutions.get(language.lower(), '请提供详细错误信息')}"

    # 文档问题工具
    @tool
    def search_documentation(keyword: str) -> str:
        """搜索技术文档。"""
        docs = {
            "安装": "请参考安装文档：pip install package-name",
            "配置": "配置文件位于 /etc/config.yaml",
            "API": "API 文档地址：https://api.example.com/docs",
            "部署": "部署文档：支持 Docker、K8s、传统部署",
        }
        for kw, doc in docs.items():
            if kw in keyword:
                return doc
        return "未找到相关文档，请联系技术支持"

    # 计费问题工具
    @tool
    def query_billing(account_id: str) -> str:
        """查询账单信息。"""
        bills = {
            "ACC001": {"amount": 299.00, "status": "已支付", "date": "2024-04-01"},
            "ACC002": {"amount": 599.00, "status": "待支付", "date": "2024-04-05"},
        }
        return str(bills.get(account_id, {"status": "账户不存在"}))

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 路由器代理
    router_agent = create_agent(
        model=model,
        tools=[],
        system_prompt="""你是一个路由器，请分析用户问题并决定路由到哪个代理：
- 如果是编程/代码问题，回复："ROUTE:tech_support"
- 如果是文档/使用说明问题，回复："ROUTE:docs"
- 如果是账单/付费问题，回复："ROUTE:billing"
- 如果无法判断，回复："ROUTE:general"

只需回复 ROUTE 指令，不需要额外解释。""",
    )

    # 技术支持代理
    tech_agent = create_agent(
        model=model, tools=[solve_code_issue], system_prompt="你是技术支持工程师，负责解决编程问题。"
    )

    # 文档代理
    docs_agent = create_agent(
        model=model, tools=[search_documentation], system_prompt="你是文档助手，负责回答产品使用问题。"
    )

    # 计费代理
    billing_agent = create_agent(
        model=model, tools=[query_billing], system_prompt="你是计费助手，负责处理账单和付费相关问题。"
    )

    # 路由映射
    route_map = {
        "tech_support": tech_agent,
        "docs": docs_agent,
        "billing": billing_agent,
    }

    def execute_route(question: str, route_response: str):
        """根据 route_map 动态匹配并执行对应的 agent"""
        # 从路由响应中提取 route key
        route_key = None
        for key in route_map.keys():
            if key in route_response:
                route_key = key
                break

        if route_key:
            print(f"[执行路由] -> {route_key}")
            result = route_map[route_key].invoke(
                {"messages": [("user", question)]}, config={"callbacks": [langfuse_handler]}
            )
            return result["messages"][-1].content
        else:
            print("[执行路由] -> 未匹配到路由，使用通用处理")
            return "抱歉，无法识别您的问题类型"

    # 测试场景 1：技术问题
    print("\n--- 场景 1：路由到技术支持 ---")
    question1 = "我的 Python 代码报错了，提示缩进错误"
    print(f"用户：{question1}")
    route_result = router_agent.invoke({"messages": [("user", question1)]}, config={"callbacks": [langfuse_handler]})
    route = route_result["messages"][-1].content
    print(f"路由决定：{route}")
    response = execute_route("我的 Python 代码提示缩进错误，请帮我解决", route)
    print(f"技术回复：{response}")

    # 测试场景 2：文档问题
    print("\n--- 场景 2：路由到文档查询 ---")
    question2 = "这个软件怎么安装？"
    print(f"用户：{question2}")
    route_result = router_agent.invoke({"messages": [("user", question2)]}, config={"callbacks": [langfuse_handler]})
    route = route_result["messages"][-1].content
    print(f"路由决定：{route}")
    response = execute_route("请告诉我如何安装这个软件", route)
    print(f"文档回复：{response}")

    # 测试场景 3：计费问题
    print("\n--- 场景 3：路由到计费查询 ---")
    question3 = "我想知道账户 ACC002 的账单状态"
    print(f"用户：{question3}")
    route_result = router_agent.invoke({"messages": [("user", question3)]}, config={"callbacks": [langfuse_handler]})
    route = route_result["messages"][-1].content
    print(f"路由决定：{route}")
    response = execute_route("查询账户 ACC002 的账单", route)
    print(f"计费回复：{response}")


def example_2():
    """
    示例 2：多源知识库路由

    目标：根据问题来源路由到不同知识库
    知识点：
      - 多知识库架构
      - 知识源识别
      - 跨库检索策略
    """
    print("\n===== 示例 2：多源知识库路由 =====")

    # 产品知识库
    @tool
    def query_product_knowledge(topic: str) -> str:
        """查询产品知识库。"""
        kb = {
            "功能": "产品支持实时聊天、文件处理、代码生成等功能",
            "价格": "基础版免费，专业版 ¥99/月，企业版 ¥999/月",
            "安全": "采用端到端加密，通过 ISO27001 认证",
            "集成": "支持 API 接入、Webhook、第三方插件",
        }
        for kw, info in kb.items():
            if kw in topic:
                return info
        return "暂无相关信息"

    # 技术知识库
    @tool
    def query_tech_knowledge(topic: str) -> str:
        """查询技术知识库。"""
        kb = {
            "架构": "系统采用微服务架构，基于 Kubernetes 部署",
            "性能": "单实例支持 1000 并发 QPS，平均响应 < 200ms",
            "数据库": "主数据库使用 PostgreSQL，缓存使用 Redis",
            "监控": "使用 Prometheus + Grafana 进行监控",
        }
        for kw, info in kb.items():
            if kw in topic:
                return info
        return "暂无相关信息"

    # 运营知识库
    @tool
    def query_ops_knowledge(topic: str) -> str:
        """查询运营知识库。"""
        kb = {
            "活动": "当前活动：新用户首月 5 折，截止 4 月 30 日",
            "公告": "系统将于 4 月 15 日凌晨 2-4 点维护",
            "反馈": "意见反馈渠道：feedback@example.com",
        }
        for kw, info in kb.items():
            if kw in topic:
                return info
        return "暂无相关信息"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 路由器
    router_agent = create_agent(
        model=model,
        tools=[],
        system_prompt="""你是一个知识库路由器，请将问题路由到正确的知识库：
- 产品功能/价格/安全/集成 -> "ROUTE:product"
- 系统架构/性能/数据库/监控 -> "ROUTE:tech"
- 活动/公告/运营反馈 -> "ROUTE:ops"

只需回复 ROUTE 指令。""",
    )

    # 产品知识代理
    product_agent = create_agent(
        model=model, tools=[query_product_knowledge], system_prompt="你是产品知识专家，请基于知识库回答用户问题。"
    )

    # 技术知识代理
    tech_agent = create_agent(
        model=model, tools=[query_tech_knowledge], system_prompt="你是技术知识专家，请基于知识库回答技术问题。"
    )

    # 运营知识代理
    ops_agent = create_agent(
        model=model, tools=[query_ops_knowledge], system_prompt="你是运营知识专家，请基于知识库回答运营相关问题。"
    )

    agent_map = {
        "product": product_agent,
        "tech": tech_agent,
        "ops": ops_agent,
    }

    # 测试场景
    test_cases = [
        ("产品版价格是多少？", "product"),
        ("你们系统用什么数据库？", "tech"),
        ("最近有什么优惠活动？", "ops"),
    ]

    for question, expected_route in test_cases:
        print(f"\n--- 问题: {question} ---")
        route_result = router_agent.invoke(
            {"messages": [("user", f"请路由这个问题：{question}")]}, config={"callbacks": [langfuse_handler]}
        )
        route = route_result["messages"][-1].content
        print(f"路由决定: {route} (期望: {expected_route})")

        for key, agent in agent_map.items():
            if key in route.lower():
                result = agent.invoke({"messages": [("user", question)]}, config={"callbacks": [langfuse_handler]})
                print(f"回复: {result['messages'][-1].content}")
                break


def example_3():
    """
    示例 3：动态路由决策

    目标：基于多种因素动态决定路由策略
    知识点：
      - 多维度评估（紧急度、复杂度、权限）
      - 路由权重计算
      - 动态策略调整
    """
    print("\n===== 示例 3：动态路由决策 =====")

    # 评估工具
    @tool
    def assess_urgency(question: str) -> str:
        """评估问题紧急度。"""
        urgent_keywords = ["紧急", "立刻", "马上", "崩溃", "无法使用", "宕机"]
        for kw in urgent_keywords:
            if kw in question:
                return "HIGH"
        return "NORMAL"

    @tool
    def assess_complexity(question: str) -> str:
        """评估问题复杂度。"""
        if len(question) > 50 or any(kw in question for kw in ["如何", "为什么", "分析"]):
            return "COMPLEX"
        return "SIMPLE"

    @tool
    def check_user_level(user_id: str) -> str:
        """查询用户等级。"""
        levels = {"U001": "VIP", "U002": "PRO", "U003": "FREE"}
        return levels.get(user_id, "FREE")

    # 快速响应工具
    @tool
    def quick_response(question: str) -> str:
        """快速响应简单问题。"""
        faqs = {
            "密码": "请点击登录页的'忘记密码'链接重置",
            "登录": "请使用邮箱和密码登录，或绑定手机号",
            "注册": "请访问注册页面，填写邮箱和密码",
        }
        for kw, ans in faqs.items():
            if kw in question:
                return ans
        return "请稍等，正在为您转接专员"

    # 专家处理工具
    @tool
    def expert_analysis(issue: str) -> str:
        """专家分析复杂问题。"""
        return f"专家分析：{issue[:50]}...\n建议：需要进一步排查，预计 2 小时内回复"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 评估代理
    evaluator_agent = create_agent(
        model=model,
        tools=[assess_urgency, assess_complexity, check_user_level],
        system_prompt="""你是问题评估器，请分析以下问题并输出评估结果：
格式：URGENCY:HIGH/NORMAL, COMPLEXITY:SIMPLE/COMPLEX, LEVEL:VIP/PRO/FREE""",
    )

    # 快速响应代理
    fast_agent = create_agent(
        model=model, tools=[quick_response], system_prompt="你是快速响应助手，请直接回答简单问题。"
    )

    # 专家代理
    expert_agent = create_agent(
        model=model, tools=[expert_analysis], system_prompt="你是技术专家，请分析复杂问题并给出专业建议。"
    )

    # VIP 专属代理
    vip_agent = create_agent(
        model=model, tools=[expert_analysis], system_prompt="你是 VIP 专属顾问，请为 VIP 用户提供最高优先级服务。"
    )

    # 动态路由逻辑
    def dynamic_route(urgency: str, complexity: str, level: str) -> str:
        """根据评估结果动态路由。"""
        if level == "VIP":
            return "vip"
        if urgency == "HIGH" and complexity == "SIMPLE":
            return "fast"
        if complexity == "COMPLEX":
            return "expert"
        return "fast"

    # 代理映射
    agent_map = {
        "fast": fast_agent,
        "expert": expert_agent,
        "vip": vip_agent,
    }

    def execute_dynamic_route(question: str, user_id: str):
        """执行完整的动态路由流程"""
        # 1. 评估问题
        eval_result = evaluator_agent.invoke(
            {"messages": [("user", f"评估问题：{question}，用户 ID：{user_id}")]},
            config={"callbacks": [langfuse_handler]},
        )
        eval_text = eval_result["messages"][-1].content
        print(f"评估结果：{eval_text}")

        # 2. 解析评估结果
        urgency = "NORMAL"
        complexity = "SIMPLE"
        level = "FREE"
        for part in eval_text.split(","):
            part = part.strip()
            if "URGENCY:" in part:
                urgency = part.split(":")[1].strip()
            elif "COMPLEXITY:" in part:
                complexity = part.split(":")[1].strip()
            elif "LEVEL:" in part:
                level = part.split(":")[1].strip()

        # 3. 使用 dynamic_route 动态路由决策
        route = dynamic_route(urgency, complexity, level)
        print(f"[动态路由决策] -> {route} (紧急度:{urgency}, 复杂度:{complexity}, 用户等级:{level})")

        # 4. 调用对应代理
        agent = agent_map.get(route, fast_agent)
        result = agent.invoke(
            {"messages": [("user", f"{'VIP 用户咨询：' if route == 'vip' else ''}{question}")]},
            config={"callbacks": [langfuse_handler]},
        )
        return result["messages"][-1].content

    # 测试场景
    print("\n--- 场景 1：普通用户的简单问题 ---")
    question1 = "忘记密码怎么办？"
    user_id1 = "U003"
    print(f"用户 ({user_id1}): {question1}")
    response1 = execute_dynamic_route(question1, user_id1)
    print(f"回复：{response1}")

    print("\n--- 场景 2：VIP 用户的复杂问题 ---")
    question2 = "系统架构的扩展性如何？能支持多少并发？"
    user_id2 = "U001"
    print(f"用户 ({user_id2}): {question2}")
    response2 = execute_dynamic_route(question2, user_id2)
    print(f"回复：{response2}")

    print("\n--- 动态路由决策树 ---")
    print("问题 -> 评估 (紧急度/复杂度/用户等级) -> dynamic_route() -> 选择代理")
    print("VIP 用户 -> VIP 代理（最高优先级）")
    print("高紧急 + 低复杂度 -> 快速响应代理")
    print("高复杂度 -> 专家代理")
    print("其他 -> 快速响应代理")


def example_4():
    """
    示例 4：路由策略优化

    目标：优化路由效率和准确率
    知识点：
      - 路由缓存机制
      - 置信度评估
      - 回退策略
    """
    print("\n===== 示例 4：路由策略优化 =====")

    # 路由缓存
    route_cache = {
        "如何重置密码": "account_support",
        "退款流程": "refund_agent",
        "API 文档在哪": "docs_agent",
    }

    # 置信度评估工具
    @tool
    def calculate_confidence(route: str, question: str) -> str:
        """计算路由置信度。"""
        # 模拟置信度计算
        if route in route_cache.values():
            return "HIGH(0.9)"
        if len(question) < 20:
            return "MEDIUM(0.7)"
        return "LOW(0.5)"

    @tool
    def get_fallback_route(primary: str) -> str:
        """获取回退路由。"""
        fallbacks = {
            "account_support": "general_agent",
            "refund_agent": "customer_service",
            "docs_agent": "general_agent",
            "tech_agent": "general_agent",
        }
        return fallbacks.get(primary, "general_agent")

    # 账户支持工具
    @tool
    def reset_password_guide() -> str:
        """密码重置指南。"""
        return "1. 访问登录页 2. 点击'忘记密码' 3. 输入邮箱 4. 按邮件链接重置"

    # 退款工具
    @tool
    def refund_process_info() -> str:
        """退款流程信息。"""
        return "退款流程：申请 -> 审核(1-3天) -> 原路退回"

    # 文档工具
    @tool
    def search_docs(keyword: str) -> str:
        """搜索文档。"""
        return f"找到关于 '{keyword}' 的文档..."

    # 通用代理工具
    @tool
    def general_help(question: str) -> str:
        """通用帮助。"""
        return f"已收到您的问题：{question[:30]}... 正在为您转接相关专员"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 路由器
    router_agent = create_agent(
        model=model,
        tools=[],
        system_prompt="""你是路由器，请将问题路由到对应代理：
- 密码/账户问题 -> "account_support"
- 退款/付费问题 -> "refund_agent"
- 文档/使用问题 -> "docs_agent"
- 其他问题 -> "tech_agent"

格式：ROUTE:agent_name""",
    )

    # 置信度评估器
    confidence_agent = create_agent(model=model, tools=[calculate_confidence], system_prompt="请评估路由结果的置信度。")

    # 回退策略
    fallback_agent = create_agent(model=model, tools=[get_fallback_route], system_prompt="请提供回退路由。")

    # 各领域代理
    account_agent = create_agent(
        model=model, tools=[reset_password_guide], system_prompt="你是账户支持专员，请帮助用户解决账户问题。"
    )

    refund_agent = create_agent(
        model=model, tools=[refund_process_info], system_prompt="你是退款专员，请解答退款相关问题。"
    )

    docs_agent = create_agent(model=model, tools=[search_docs], system_prompt="你是文档助手。")

    general_agent = create_agent(model=model, tools=[general_help], system_prompt="你是通用助手，请尽量帮助用户。")

    agent_map = {
        "account_support": account_agent,
        "refund_agent": refund_agent,
        "docs_agent": docs_agent,
        "tech_agent": general_agent,
    }

    # 优化路由流程
    def optimized_route(question: str):
        """带置信度和缓存的优化路由。"""
        # 1. 检查缓存
        if question in route_cache:
            print(f"[缓存命中] -> {route_cache[question]}")
            return route_cache[question]

        # 2. 路由决策
        route_result = router_agent.invoke(
            {"messages": [("user", f"请路由：{question}")]}, config={"callbacks": [langfuse_handler]}
        )
        route_text = route_result["messages"][-1].content
        route = route_text.replace("ROUTE:", "").strip()

        # 3. 置信度评估
        conf_result = confidence_agent.invoke(
            {"messages": [("user", f"评估路由 '{route}' 对问题 '{question}' 的置信度")]},
            config={"callbacks": [langfuse_handler]},
        )
        confidence = conf_result["messages"][-1].content
        print(f"[路由] -> {route}, [置信度] {confidence}")

        # 4. 低置信度时回退
        if "LOW" in confidence:
            print("[回退触发] 置信度过低，使用回退策略")
            return "general_agent"

        return route

    # 测试场景
    print("\n--- 场景 1：缓存命中 ---")
    q1 = "如何重置密码"
    print(f"用户: {q1}")
    route1 = optimized_route(q1)
    agent1 = agent_map.get(route1, general_agent)
    result1 = agent1.invoke({"messages": [("user", "请告诉我如何重置密码")]}, config={"callbacks": [langfuse_handler]})
    print(f"回复: {result1['messages'][-1].content}")

    print("\n--- 场景 2：新路由决策 ---")
    q2 = "你们的 API 支持 WebSocket 吗？"
    print(f"用户: {q2}")
    route2 = optimized_route(q2)
    agent2 = agent_map.get(route2, general_agent)
    result2 = agent2.invoke({"messages": [("user", q2)]}, config={"callbacks": [langfuse_handler]})
    print(f"回复: {result2['messages'][-1].content}")

    print("\n--- 路由优化总结 ---")
    print("1. 缓存优先：减少重复路由计算")
    print("2. 置信度评估：确保路由质量")
    print("3. 回退策略：低置信度时使用通用代理")


def example_5():
    """
    示例 5：综合实战 - 智能咨询系统

    目标：构建完整的智能咨询路由系统
    知识点：
      - 多层级路由架构
      - 动态策略选择
      - 完整业务流程
    """
    print("\n===== 示例 5：综合实战 - 智能咨询系统 =====")

    # 金融咨询工具
    @tool
    def get_stock_info(symbol: str) -> str:
        """获取股票信息。"""
        stocks = {
            "AAPL": {"name": "Apple", "price": 175.50, "change": "+1.2%"},
            "GOOGL": {"name": "Alphabet", "price": 140.25, "change": "-0.5%"},
            "MSFT": {"name": "Microsoft", "price": 420.00, "change": "+2.1%"},
        }
        return str(stocks.get(symbol, {"error": "未找到该股票"}))

    @tool
    def get_fund_info(fund_code: str) -> str:
        """获取基金信息。"""
        funds = {
            "000001": {"name": "华夏成长混合", "nav": 1.234, "daily": "+0.56%"},
            "110011": {"name": "易方达中小盘", "nav": 2.567, "daily": "-0.23%"},
        }
        return str(funds.get(fund_code, {"error": "未找到该基金"}))

    # 法律咨询工具
    @tool
    def query_law(topic: str) -> str:
        """查询法律条文。"""
        laws = {
            "劳动合同": "劳动合同法第 39 条：用人单位可解除劳动合同的情形",
            "知识产权": "著作权法保护原创作品，专利法保护发明创造",
            "消费者权益": "消费者权益保护法保障七天无理由退货权利",
        }
        return laws.get(topic, "请提供更具体的法律问题")

    # 医疗咨询工具
    @tool
    def health_advice(symptom: str) -> str:
        """健康建议（非诊断）。"""
        advices = {
            "头痛": "建议休息，多喝水，如持续请就医",
            "感冒": "多喝水，注意保暖，症状严重请就医",
            "失眠": "保持规律作息，睡前避免使用电子设备",
        }
        return advices.get(symptom, "建议咨询专业医生")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 一级路由器：领域分类
    router_agent = create_agent(
        model=model,
        tools=[],
        system_prompt="""你是智能咨询路由器，请将问题路由到对应领域：
- 股票/基金/投资 -> "ROUTE:finance"
- 法律/合同/维权 -> "ROUTE:legal"
- 健康/症状/医疗 -> "ROUTE:medical"
- 其他 -> "ROUTE:general"

只需回复 ROUTE 指令。""",
    )

    # 金融代理
    finance_agent = create_agent(
        model=model,
        tools=[get_stock_info, get_fund_info],
        system_prompt="""你是金融顾问，可以查询股票和基金信息。
请根据用户需求，查询相关金融产品信息。""",
    )

    # 法律代理
    legal_agent = create_agent(
        model=model, tools=[query_law], system_prompt="你是法律顾问，请基于法律条文回答用户问题。（免责声明：仅供参考）"
    )

    # 医疗代理
    medical_agent = create_agent(
        model=model,
        tools=[health_advice],
        system_prompt="你是健康助手，请提供一般性健康建议。（免责声明：不能替代专业医疗）",
    )

    # 通用代理
    general_agent = create_agent(
        model=model, tools=[], system_prompt="你是通用咨询助手，请尽量帮助用户或引导到正确领域。"
    )

    domain_agents = {
        "finance": finance_agent,
        "legal": legal_agent,
        "medical": medical_agent,
        "general": general_agent,
    }

    # 场景 1：金融咨询
    print("\n--- 场景 1：金融咨询 ---")
    print("用户: 帮我查一下 AAPL 这只股票的价格")
    route = router_agent.invoke(
        {"messages": [("user", "请路由：帮我查一下 AAPL 这只股票的价格")]}, config={"callbacks": [langfuse_handler]}
    )
    route_text = route["messages"][-1].content
    print(f"路由: {route_text}")

    domain = "finance"
    result = domain_agents[domain].invoke(
        {"messages": [("user", "查询 AAPL 股票信息")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"回复: {result['messages'][-1].content}")

    # 场景 2：法律咨询
    print("\n--- 场景 2：法律咨询 ---")
    print("用户: 公司辞退员工需要赔偿吗？")
    route = router_agent.invoke(
        {"messages": [("user", "请路由：公司辞退员工需要赔偿吗？")]}, config={"callbacks": [langfuse_handler]}
    )
    route_text = route["messages"][-1].content
    print(f"路由: {route_text}")

    result = legal_agent.invoke(
        {"messages": [("user", "公司辞退员工需要赔偿吗？请查询相关劳动法")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"回复: {result['messages'][-1].content}")

    # 场景 3：医疗咨询
    print("\n--- 场景 3：医疗咨询 ---")
    print("用户: 最近经常头痛，有什么建议吗？")
    route = router_agent.invoke(
        {"messages": [("user", "请路由：最近经常头痛，有什么建议吗？")]}, config={"callbacks": [langfuse_handler]}
    )
    route_text = route["messages"][-1].content
    print(f"路由: {route_text}")

    result = medical_agent.invoke(
        {"messages": [("user", "经常头痛，请给些健康建议")]}, config={"callbacks": [langfuse_handler]}
    )
    print(f"回复: {result['messages'][-1].content}")

    print("\n--- 智能咨询系统架构总结 ---")
    print("1. 一级路由：领域分类（金融/法律/医疗/通用）")
    print("2. 各领域专属代理：拥有对应领域的工具")
    print("3. 免责声明：专业领域需添加适当免责提示")
    print("4. 可扩展：新增领域只需添加路由规则和代理")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 补充示例 1：使用 Send API 实现并行路由
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_6():
    """
    补充示例：使用 LangGraph Send API 实现并行路由

    目标：掌握并行路由的实现方式
    知识点：
      - Send API 的用法
      - 并行执行 vs 串行执行
      - 多领域同时查询
    """
    print("\n===== 补充示例：使用 Send API 实现并行路由 =====")

    from langgraph.graph import StateGraph, START, END
    from langgraph.types import Send
    from typing import TypedDict, List, Annotated
    import operator
    from langchain.agents import create_agent
    from langchain.tools import tool

    # 定义状态
    from typing import Annotated
    import operator

    class RouterState(TypedDict):
        query: str
        parallel_results: Annotated[list, operator.add]
        final_answer: str

    # 定义专用工具
    @tool
    def query_tech_domain(topic: str) -> str:
        """查询技术领域知识库。"""
        kb = {
            "架构": "系统采用微服务架构，基于 Kubernetes 部署",
            "性能": "单实例支持 1000 并发 QPS，平均响应 < 200ms",
            "数据库": "主数据库使用 PostgreSQL，缓存使用 Redis",
        }
        return kb.get(topic, "暂无相关技术信息")

    @tool
    def query_product_domain(topic: str) -> str:
        """查询产品领域知识库。"""
        kb = {
            "功能": "产品支持实时聊天、文件处理、代码生成等功能",
            "价格": "基础版免费，专业版 ¥99/月，企业版 ¥999/月",
            "安全": "采用端到端加密，通过 ISO27001 认证",
        }
        return kb.get(topic, "暂无相关产品信息")

    @tool
    def query_ops_domain(topic: str) -> str:
        """查询运营领域知识库。"""
        kb = {
            "活动": "当前活动：新用户首月 5 折，截止 4 月 30 日",
            "公告": "系统将于 4 月 15 日凌晨 2-4 点维护",
            "反馈": "意见反馈渠道：feedback@example.com",
        }
        return kb.get(topic, "暂无相关运营信息")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建各领域代理
    tech_agent = create_agent(
        model=model,
        tools=[query_tech_domain],
        system_prompt="你是技术知识专家，请基于知识库回答用户问题。",
    )

    product_agent = create_agent(
        model=model,
        tools=[query_product_domain],
        system_prompt="你是产品知识专家，请基于知识库回答用户问题。",
    )

    ops_agent = create_agent(
        model=model,
        tools=[query_ops_domain],
        system_prompt="你是运营知识专家，请基于知识库回答用户问题。",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 并行路由节点定义
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    from langgraph.types import Command

    def route_to_all_agents(state: RouterState):
        """
        使用 Send API 并行路由到所有领域代理。

        Send 的作用：
        - 创建多个并行执行分支
        - 每个分支调用不同的代理
        - 所有分支同时执行
        """
        return Command(
            goto=[
                Send("tech_agent_node", {"query": state["query"], "domain": "tech"}),
                Send("product_agent_node", {"query": state["query"], "domain": "product"}),
                Send("ops_agent_node", {"query": state["query"], "domain": "ops"}),
            ]
        )

    def call_tech_agent(state):
        """技术代理节点。"""
        result = tech_agent.invoke({"messages": [("user", f"技术领域：{state['query']}")]})
        return {"parallel_results": [f"[技术] {result['messages'][-1].content}"]}

    def call_product_agent(state):
        """产品代理节点。"""
        result = product_agent.invoke({"messages": [("user", f"产品领域：{state['query']}")]})
        return {"parallel_results": [f"[产品] {result['messages'][-1].content}"]}

    def call_ops_agent(state):
        """运营代理节点。"""
        result = ops_agent.invoke({"messages": [("user", f"运营领域：{state['query']}")]})
        return {"parallel_results": [f"[运营] {result['messages'][-1].content}"]}

    def aggregate_results(state: RouterState):
        """聚合所有并行结果。"""
        all_results = "\n\n".join(state.get("parallel_results", []))
        return {"final_answer": f"=== 并行查询结果汇总 ===\n\n{all_results}"}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 构建并行路由图
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    workflow = StateGraph(RouterState)

    # 添加节点
    workflow.add_node("route_to_all_agents", route_to_all_agents)
    workflow.add_node("tech_agent_node", call_tech_agent)
    workflow.add_node("product_agent_node", call_product_agent)
    workflow.add_node("ops_agent_node", call_ops_agent)
    workflow.add_node("aggregate", aggregate_results)

    # 添加边
    workflow.add_edge(START, "route_to_all_agents")
    # 注意：route_to_all_agents 返回 Command(goto=[Send(...)]) 会自动并行分发

    workflow.add_edge("tech_agent_node", "aggregate")
    workflow.add_edge("product_agent_node", "aggregate")
    workflow.add_edge("ops_agent_node", "aggregate")
    workflow.add_edge("aggregate", END)

    app = workflow.compile()

    # 执行并行路由
    print("\n--- 并行路由执行演示 ---")
    query = "你们的产品有什么功能？技术架构是什么？有什么优惠活动？"
    print(f"用户查询：{query}\n")

    result = app.invoke({"query": query})
    print(f"聚合结果:\n{result['final_answer']}")

    # print("\n--- Send API vs 串行调用对比 ---")
    # print(
    #     """
    # ┌───────────────┬──────────────────────┬──────────────────────┐
    # │     特性      │    串行调用          │   Send 并行调用      │
    # ├───────────────┼──────────────────────┼──────────────────────┤
    # │ 执行方式      │ 依次执行，阻塞等待     │ 同时执行，不阻塞     │
    # │ 总耗时        │ T1 + T2 + T3          │ max(T1, T2, T3)     │
    # │ 适用场景      │ 有依赖关系的多步调用   │ 独立的多领域查询     │
    # │ 实现复杂度    │ 简单                   │ 需要 LangGraph       │
    # └───────────────┴──────────────────────┴──────────────────────┘

    # Send API 核心语法：
    # Send(target_node, payload)
    # - target_node: 目标节点名称
    # - payload: 传递给节点的状态数据

    # 返回多个 Send 对象时，LangGraph 会并行执行所有分支。
    # """
    # )


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第十七课：路由器与动态路由")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,
        6: example_6,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    main(6)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 第 17 课补充知识总结
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ADDITIONAL_NOTES_LESSON17 = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第 17 课补充知识点
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Send API 并行路由

   Send 的作用：
   - 创建多个并行执行分支
   - 每个分支调用不同的代理
   - 所有分支同时执行

   核心语法：
   Send(target_node, payload)
   - target_node: 目标节点名称
   - payload: 传递给节点的状态数据

   返回多个 Send 对象时，LangGraph 会并行执行所有分支。

2. 串行 vs 并行对比

   ┌───────────────┬──────────────────────┬──────────────────────┐
   │     特性      │    串行调用          │   Send 并行调用      │
   ├───────────────┼──────────────────────┼──────────────────────┤
   │ 执行方式      │ 依次执行，阻塞等待     │ 同时执行，不阻塞     │
   │ 总耗时        │ T1 + T2 + T3          │ max(T1, T2, T3)     │
   │ 适用场景      │ 有依赖关系的多步调用   │ 独立的多领域查询     │
   │ 实现复杂度    │ 简单                   │ 需要 LangGraph       │
   └───────────────┴──────────────────────┴──────────────────────┘

3. 无状态 vs 有状态路由器

   ┌─────────────────┬──────────────────────────┬──────────────────────────┐
   │      特性       │    无状态路由器          │    有状态路由器          │
   ├─────────────────┼──────────────────────────┼──────────────────────────┤
   │ 对话历史        │ 不保存，每次独立           │ 保存，支持多轮对话        │
   │ 实现复杂度      │ 简单                      │ 需要管理持久化            │
   │ Token 消耗      │ 低（无历史）              │ 高（包含历史）            │
   │ 适用场景        │ 单次查询、并行路由         │ 多轮对话、上下文依赖      │
   └─────────────────┴──────────────────────────┴──────────────────────────┘

4. 推荐模式：有状态路由器 = 对话代理 + 无状态路由工具

   为什么推荐这种模式？
   1. 职责分离：路由逻辑简单，对话逻辑复杂
   2. 易于维护：路由规则变化不影响对话管理
   3. 灵活性：可以为不同对话阶段使用不同路由策略
   4. 避免复杂性：不需要在多代理间同步对话历史
"""
