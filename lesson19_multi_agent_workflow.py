"""
自定义工作流设计
================

第十九课：高级 Agent 模式 - 自定义工作流
模块：5.5
短标题：自定义工作流设计
目标：掌握复杂业务流程的设计与实现
知识点：
  - 代理与自定义流程混合
  - 复杂业务逻辑实现
  - 条件工作流
  - 并行任务处理
  - 综合实战：数据分析流水线
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.agents import create_agent
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：代理与自定义流程混合

    目标：结合 Agent 自主决策与确定性流程
    知识点：
      - 何时使用 Agent，何时使用固定流程
      - 混合架构的设计模式
      - 流程编排与 Agent 调用的衔接
    """
    print("\n===== 示例 1：代理与自定义流程混合 =====")

    # 模拟订单数据
    orders = [
        {"id": "ORD001", "product": "MacBook Pro", "amount": 12999, "status": "pending", "vip": True},
        {"id": "ORD002", "product": "iPhone 15", "amount": 5999, "status": "pending", "vip": False},
        {"id": "ORD003", "product": "AirPods", "amount": 1299, "status": "paid", "vip": True},
        {"id": "ORD004", "product": "iPad Air", "amount": 4799, "status": "pending", "vip": False},
    ]

    # ---- 确定性流程：订单审核 ----
    def review_order(order):
        """确定性审核流程：基于规则的审批"""
        result = {"order_id": order["id"], "approved": False, "reason": ""}

        # 规则 1：金额大于 10000 需人工审核
        if order["amount"] > 10000:
            result["reason"] = "大额订单，转人工审核"
            result["manual_review"] = True
            return result

        # 规则 2：VIP 用户自动通过
        if order["vip"]:
            result["approved"] = True
            result["reason"] = "VIP 用户自动审核通过"
            return result

        # 规则 3：普通用户金额 <= 5000 自动通过
        if order["amount"] <= 5000:
            result["approved"] = True
            result["reason"] = "自动审核通过"
            return result

        result["reason"] = "需要进一步验证"
        return result

    # ---- Agent 工具：处理审核后的沟通 ----
    @tool
    def get_order_info(order_id: str) -> str:
        """查询订单详细信息。"""
        for order in orders:
            if order["id"] == order_id:
                return (
                    f"订单号: {order['id']}\n"
                    f"商品: {order['product']}\n"
                    f"金额: {order['amount']} 元\n"
                    f"状态: {order['status']}\n"
                    f"VIP: {'是' if order['vip'] else '否'}"
                )
        return f"未找到订单 {order_id}"

    @tool
    def send_notification(order_id: str, message: str) -> str:
        """发送通知消息给客户。"""
        return f"[通知已发送] 订单 {order_id}: {message}"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # Agent 负责沟通解释
    agent = create_agent(
        model=model,
        tools=[get_order_info, send_notification],
        system_prompt="""你是一个订单审核助手。
- 先查询订单信息
- 根据审核结果发送通知给客户
- 审核通过：发送恭喜通过的通知
- 审核未通过：发送需要补充材料的通知
- 语气专业且友好""",
    )

    # ---- 混合执行：固定流程 + Agent 沟通 ----
    print("\n--- 开始混合工作流 ---")
    for order in orders:
        print(f"\n处理订单: {order['id']} ({order['product']})")

        # 步骤 1：确定性审核
        review_result = review_order(order)
        print(f"  审核结果: {review_result['reason']}")

        # 步骤 2：Agent 负责沟通
        if review_result["approved"]:
            result = agent.invoke(
                {"messages": [("user", f"订单 {order['id']} 审核已通过，请通知客户")]},
                config={"callbacks": [langfuse_handler]},
            )
        else:
            result = agent.invoke(
                {"messages": [("user", f"订单 {order['id']} 需要人工审核，请通知客户等待")]},
                config={"callbacks": [langfuse_handler]},
            )
        print(f"  通知结果: {result['messages'][-1].content[:80]}...")


def example_2():
    """
    示例 2：复杂业务逻辑实现

    目标：实现多步骤、多条件的复杂业务流程
    知识点：
      - 状态机模式在工作流中的应用
      - 多阶段处理管道
      - 异常处理与回滚机制
    """
    print("\n===== 示例 2：复杂业务逻辑实现 =====")

    # 模拟员工入职流程数据
    employees = [
        {"id": "EMP001", "name": "张三", "department": "技术部", "level": "P7", "remote": False},
        {"id": "EMP002", "name": "李四", "department": "市场部", "level": "P5", "remote": True},
        {"id": "EMP003", "name": "王五", "department": "技术部", "level": "P9", "remote": False},
    ]

    # 工作流状态追踪
    workflow_states = {}

    # ---- 工具定义 ----
    @tool
    def check_equipment(employee_id: str) -> str:
        """检查并分配办公设备。"""
        emp = next((e for e in employees if e["id"] == employee_id), None)
        if not emp:
            return "员工不存在"

        equipment = ["笔记本电脑", "显示器", "键鼠套装"]
        if emp["level"] in ["P8", "P9"]:
            equipment.append("额外显示器")

        if emp["remote"]:
            equipment = ["远程办公设备包", "VPN 账号"]

        return f"已为 {emp['name']} 分配设备: {', '.join(equipment)}"

    @tool
    def setup_accounts(employee_id: str) -> str:
        """创建系统账号。"""
        emp = next((e for e in employees if e["id"] == employee_id), None)
        if not emp:
            return "员工不存在"

        accounts = [f"企业邮箱: {emp['name']}@company.com", "内部通讯工具账号"]
        if emp["department"] == "技术部":
            accounts.extend(["Git 仓库权限", "服务器 SSH 权限", "云控制台权限"])

        return f"已为 {emp['name']} 创建账号:\n" + "\n".join(f"  - {a}" for a in accounts)

    @tool
    def schedule_training(employee_id: str) -> str:
        """安排入职培训。"""
        emp = next((e for e in employees if e["id"] == employee_id), None)
        if not emp:
            return "员工不存在"

        training = ["公司介绍", "规章制度"]
        if emp["level"] in ["P7", "P8", "P9"]:
            training.append("管理层培训")
        if emp["remote"]:
            training.append("远程协作规范")

        return f"已为 {emp['name']} 安排培训: {', '.join(training)}"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_agent(
        model=model,
        tools=[check_equipment, setup_accounts, schedule_training],
        system_prompt="""你是一个入职流程协调助手。
根据员工的部门和级别，调用相应的工具完成入职准备。
最后生成一份完整的入职报告。""",
    )

    # ---- 多阶段工作流 ----
    for emp in employees:
        print(f"\n{'='*50}")
        print(f"处理员工入职: {emp['name']} ({emp['department']}, {emp['level']})")
        print(f"{'='*50}")

        workflow_states[emp["id"]] = {"steps_completed": [], "errors": []}

        try:
            # 阶段 1：设备分配
            print("\n[阶段 1] 设备分配...")
            result1 = agent.invoke(
                {"messages": [("user", f"请为员工 {emp['id']} 检查并分配办公设备")]},
                config={"callbacks": [langfuse_handler]},
            )
            print(f"  {result1['messages'][-1].content}...")
            workflow_states[emp["id"]]["steps_completed"].append("equipment")

            # 阶段 2：账号创建
            print("\n[阶段 2] 账号创建...")
            result2 = agent.invoke(
                {"messages": [("user", f"请为员工 {emp['id']} 创建系统账号")]}, config={"callbacks": [langfuse_handler]}
            )
            print(f"  {result2['messages'][-1].content}...")
            workflow_states[emp["id"]]["steps_completed"].append("accounts")

            # 阶段 3：培训安排
            print("\n[阶段 3] 培训安排...")
            result3 = agent.invoke(
                {"messages": [("user", f"请为员工 {emp['id']} 安排入职培训")]}, config={"callbacks": [langfuse_handler]}
            )
            print(f"  {result3['messages'][-1].content}...")
            workflow_states[emp["id"]]["steps_completed"].append("training")

            print(f"\n[完成] {emp['name']} 入职流程全部完成！")

        except Exception as e:
            print(f"\n[错误] {emp['name']} 入职流程出错: {e}")
            workflow_states[emp["id"]]["errors"].append(str(e))

    # 汇总报告
    print(f"\n{'='*50}")
    print("入职流程汇总报告:")
    for emp_id, state in workflow_states.items():
        emp = next(e for e in employees if e["id"] == emp_id)
        print(f"  {emp['name']}: 完成 {len(state['steps_completed'])}/3 步, 错误 {len(state['errors'])} 个")


def example_3():
    """
    示例 3：条件工作流

    目标：基于不同条件动态调整工作流路径
    知识点：
      - 条件分支设计
      - 动态工具选择
      - 路由模式
    """
    print("\n===== 示例 3：条件工作流 =====")

    # 模拟客服工单数据
    tickets = [
        {"id": "TK001", "type": "refund", "priority": "high", "amount": 8999, "customer": "Alice"},
        {"id": "TK002", "type": "complaint", "priority": "medium", "amount": 0, "customer": "Bob"},
        {"id": "TK003", "type": "technical", "priority": "low", "amount": 0, "customer": "Charlie"},
        {"id": "TK004", "type": "refund", "priority": "low", "amount": 299, "customer": "Diana"},
    ]

    # ---- 路由工具 ----
    @tool
    def process_refund(ticket_id: str, amount: float, priority: str) -> str:
        """处理退款工单。"""
        if amount > 5000:
            return f"[退款工单 {ticket_id}] 大额退款 ({amount}元)，已升级至财务主管审批"
        elif priority == "high":
            return f"[退款工单 {ticket_id}] 高优先级，已加入加急队列"
        else:
            return f"[退款工单 {ticket_id}] 标准退款流程已启动，预计 3 个工作日完成"

    @tool
    def process_complaint(ticket_id: str, priority: str) -> str:
        """处理投诉工单。"""
        if priority in ["high", "medium"]:
            return f"[投诉工单 {ticket_id}] 已分配专属客服，2 小时内联系客户"
        else:
            return f"[投诉工单 {ticket_id}] 已记录，将在 24 小时内处理"

    @tool
    def process_technical(ticket_id: str, priority: str) -> str:
        """处理技术工单。"""
        if priority == "high":
            return f"[技术工单 {ticket_id}] 已指派高级工程师，紧急处理中"
        else:
            return f"[技术工单 {ticket_id}] 已加入技术队列，按序处理"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_agent(
        model=model,
        tools=[process_refund, process_complaint, process_technical],
        system_prompt="""你是一个工单路由与处理助手。
根据工单的类型调用相应的处理工具。
处理完成后，请生成一份简短的处理报告。""",
    )

    # ---- 条件工作流执行 ----
    for ticket in tickets:
        print(f"\n--- 处理工单: {ticket['id']} (类型: {ticket['type']}, 优先级: {ticket['priority']}) ---")

        # 条件路由逻辑
        if ticket["type"] == "refund":
            prompt = f"处理退款工单 {ticket['id']}，金额 {ticket['amount']} 元，优先级 {ticket['priority']}"
        elif ticket["type"] == "complaint":
            prompt = f"处理投诉工单 {ticket['id']}，优先级 {ticket['priority']}"
        elif ticket["type"] == "technical":
            prompt = f"处理技术工单 {ticket['id']}，优先级 {ticket['priority']}"
        else:
            print(f"  未知工单类型: {ticket['type']}，跳过")
            continue

        result = agent.invoke({"messages": [("user", prompt)]}, config={"callbacks": [langfuse_handler]})
        print(f"  处理结果: {result['messages'][-1].content[:100]}...")


def example_4():
    """
    示例 4：并行任务处理

    目标：实现多个独立任务的并行执行与结果汇总
    知识点：
      - 任务分解与并行调度
      - 结果聚合模式
      - 并发控制
    """
    print("\n===== 示例 4：并行任务处理 =====")

    # 模拟月度报告任务
    report_tasks = {
        "sales": {"name": "销售报告", "data": {"total_revenue": 580000, "orders": 1200, "avg_order": 483}},
        "marketing": {"name": "市场报告", "data": {"campaigns": 15, "leads": 3500, "conversion_rate": 0.042}},
        "support": {"name": "客服报告", "data": {"tickets": 890, "resolved": 845, "satisfaction": 4.6}},
        "engineering": {"name": "工程报告", "data": {"deploys": 42, "bugs_fixed": 67, "uptime": 99.95}},
    }

    # ---- 并行工具 ----
    @tool
    def generate_sales_report(data: dict) -> str:
        """生成销售报告摘要。"""
        revenue = data.get("total_revenue", 0)
        orders = data.get("orders", 0)
        return (
            f"【销售报告】\n"
            f"  总收入: {revenue:,} 元\n"
            f"  订单数: {orders:,}\n"
            f"  平均订单金额: {data.get('avg_order', 0):.0f} 元\n"
            f"  评级: {'优秀' if revenue > 500000 else '良好'}"
        )

    @tool
    def generate_marketing_report(data: dict) -> str:
        """生成市场报告摘要。"""
        return (
            f"【市场报告】\n"
            f"  活动数: {data.get('campaigns', 0)}\n"
            f"  潜在客户: {data.get('leads', 0):,}\n"
            f"  转化率: {data.get('conversion_rate', 0)*100:.1f}%\n"
            f"  评级: {'优秀' if data.get('conversion_rate', 0) > 0.05 else '良好'}"
        )

    @tool
    def generate_support_report(data: dict) -> str:
        """生成客服报告摘要。"""
        resolved = data.get("resolved", 0)
        total = data.get("tickets", 0)
        rate = resolved / total if total > 0 else 0
        return (
            f"【客服报告】\n"
            f"  工单总数: {total:,}\n"
            f"  已解决: {resolved:,} (解决率 {rate*100:.1f}%)\n"
            f"  满意度: {data.get('satisfaction', 0):.1f}/5.0\n"
            f"  评级: {'优秀' if data.get('satisfaction', 0) >= 4.5 else '良好'}"
        )

    @tool
    def generate_engineering_report(data: dict) -> str:
        """生成工程报告摘要。"""
        return (
            f"【工程报告】\n"
            f"  部署次数: {data.get('deploys', 0)}\n"
            f"  修复 Bug: {data.get('bugs_fixed', 0)}\n"
            f"  可用率: {data.get('uptime', 0):.2f}%\n"
            f"  评级: {'优秀' if data.get('uptime', 0) >= 99.9 else '良好'}"
        )

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_agent(
        model=model,
        tools=[generate_sales_report, generate_marketing_report, generate_support_report, generate_engineering_report],
        system_prompt="""你是一个报告生成助手。
根据提供的数据类型和数据，调用相应的报告生成工具。
每个报告独立生成，互不影响。""",
    )

    # ---- 并行任务执行（模拟并行） ----
    print("\n--- 开始并行报告生成 ---")
    results = {}

    # 在实际场景中，这些调用可以真正并行执行（如使用 asyncio.gather）
    # 这里按顺序模拟并行效果
    for task_key, task_info in report_tasks.items():
        print(f"\n[并行任务] 正在生成 {task_info['name']}...")
        result = agent.invoke(
            {"messages": [("user", f"请生成{task_info['name']}，数据: {task_info['data']}")]},
            config={"callbacks": [langfuse_handler]},
        )
        results[task_key] = result["messages"][-1].content
        print(f"  {task_info['name']} 生成完成")

    # ---- 结果汇总 ----
    print(f"\n{'='*60}")
    print("月度报告汇总")
    print(f"{'='*60}")
    for key, content in results.items():
        print(f"\n{content}")


def example_5():
    """
    示例 5：综合实战 - 数据分析流水线

    目标：构建完整的数据分析流水线工作流
    知识点：
      - 多阶段数据处理管道
      - 数据传递与上下文管理
      - 质量控制与异常处理
      - 完整的生产级实现
    """
    print("\n===== 示例 5：综合实战 - 数据分析流水线 =====")

    # 模拟电商销售数据
    raw_sales_data = [
        {"date": "2026-04-01", "product": "iPhone", "region": "华东", "quantity": 120, "revenue": 718800},
        {"date": "2026-04-01", "product": "MacBook", "region": "华北", "quantity": 45, "revenue": 584550},
        {"date": "2026-04-01", "product": "iPad", "region": "华南", "quantity": 80, "revenue": 383200},
        {"date": "2026-04-02", "product": "iPhone", "region": "华北", "quantity": 95, "revenue": 569050},
        {"date": "2026-04-02", "product": "MacBook", "region": "华东", "quantity": 38, "revenue": 493620},
        {"date": "2026-04-02", "product": "iPad", "region": "华南", "quantity": 72, "revenue": 344880},
        {"date": "2026-04-03", "product": "iPhone", "region": "华南", "quantity": 110, "revenue": 658900},
        {"date": "2026-04-03", "product": "MacBook", "region": "华东", "quantity": 52, "revenue": 675480},
        {"date": "2026-04-03", "product": "iPad", "region": "华北", "quantity": 65, "revenue": 311350},
    ]

    # 流水线状态
    pipeline_state = {
        "raw_data_count": len(raw_sales_data),
        "cleaned_data": [],
        "aggregations": {},
        "insights": [],
        "report": "",
    }

    # ---- 工具定义 ----
    @tool
    def clean_and_validate(data_summary: str) -> str:
        """
        数据清洗与验证。
        检查缺失值、异常值，验证数据完整性。
        """
        print(f"  [流水线阶段 1] 数据清洗与验证...")
        pipeline_state["cleaned_data"] = raw_sales_data  # 模拟清洗后数据

        issues = []
        total_revenue = sum(d["revenue"] for d in raw_sales_data)
        avg_revenue = total_revenue / len(raw_sales_data)

        # 检测异常值（超过平均值 1.5 倍）
        for d in raw_sales_data:
            if d["revenue"] > avg_revenue * 1.5:
                issues.append(f"  - 异常值: {d['date']} {d['product']} 收入 {d['revenue']} (平均 {avg_revenue:.0f})")

        result = (
            f"数据清洗完成:\n"
            f"  原始记录: {len(raw_sales_data)} 条\n"
            f"  有效记录: {len(raw_sales_data)} 条\n"
            f"  总收入: {total_revenue:,} 元\n"
            f"  平均收入: {avg_revenue:,.0f} 元/条\n"
        )
        if issues:
            result += f"  发现 {len(issues)} 个异常值:\n" + "\n".join(issues)
        print(result)
        return result

    @tool
    def aggregate_by_product(data_summary: str) -> str:
        """按产品聚合销售数据。"""
        print(f"  [流水线阶段 2] 按产品聚合...")
        agg = {}
        for d in raw_sales_data:
            p = d["product"]
            if p not in agg:
                agg[p] = {"quantity": 0, "revenue": 0, "count": 0}
            agg[p]["quantity"] += d["quantity"]
            agg[p]["revenue"] += d["revenue"]
            agg[p]["count"] += 1

        pipeline_state["aggregations"]["by_product"] = agg

        result = "产品维度聚合:\n"
        for product, stats in agg.items():
            avg = stats["revenue"] / stats["count"]
            result += f"  {product}: 销量 {stats['quantity']}, 总收入 {stats['revenue']:,}, 日均 {avg:,.0f}\n"
        print(result)
        return result

    @tool
    def aggregate_by_region(data_summary: str) -> str:
        """按地区聚合销售数据。"""
        print(f"  [流水线阶段 3] 按地区聚合...")
        agg = {}
        for d in raw_sales_data:
            r = d["region"]
            if r not in agg:
                agg[r] = {"quantity": 0, "revenue": 0, "count": 0}
            agg[r]["quantity"] += d["quantity"]
            agg[r]["revenue"] += d["revenue"]
            agg[r]["count"] += 1

        pipeline_state["aggregations"]["by_region"] = agg

        result = "地区维度聚合:\n"
        for region, stats in agg.items():
            result += f"  {region}: 销量 {stats['quantity']}, 总收入 {stats['revenue']:,}\n"
        print(result)
        return result

    @tool
    def generate_insights(aggregations: str) -> str:
        """基于聚合结果生成业务洞察。"""
        print(f"  [流水线阶段 4] 生成业务洞察...")
        by_product = pipeline_state["aggregations"].get("by_product", {})
        by_region = pipeline_state["aggregations"].get("by_region", {})

        insights = []

        # 产品洞察
        if by_product:
            top_product = max(by_product.items(), key=lambda x: x[1]["revenue"])
            insights.append(f"最畅销产品: {top_product[0]} (总收入 {top_product[1]['revenue']:,} 元)")

        # 地区洞察
        if by_region:
            top_region = max(by_region.items(), key=lambda x: x[1]["revenue"])
            insights.append(f"最佳销售地区: {top_region[0]} (总收入 {top_region[1]['revenue']:,} 元)")

        total_revenue = sum(d["revenue"] for d in raw_sales_data)
        insights.append(f"3 天总营收: {total_revenue:,} 元")

        pipeline_state["insights"] = insights
        result="业务洞察:\n" + "\n".join(f"  - {i}" for i in insights)
        print(result)
        return result

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_agent(
        model=model,
        tools=[clean_and_validate, aggregate_by_product, aggregate_by_region, generate_insights],
        system_prompt="""你是一个数据分析流水线协调助手。
按顺序调用各个分析工具，最终生成一份完整的数据分析报告。
每个阶段的结果会传递到下一阶段。""",
    )

    # ---- 执行数据分析流水线 ----
    print(f"\n{'='*60}")
    print("数据分析流水线启动")
    print(f"{'='*60}")
    print(f"原始数据: {pipeline_state['raw_data_count']} 条记录")

    # 阶段 1-4：流水线执行
    steps = [
        ("数据清洗", "请对销售数据进行清洗和验证，数据量: 9 条"),
        ("产品聚合", "请按产品维度聚合销售数据"),
        ("地区聚合", "请按地区维度聚合销售数据"),
        ("生成洞察", "请基于聚合结果生成业务洞察"),
    ]

    for step_name, prompt in steps:
        print(f"\n--- 流水线阶段: {step_name} ---")
        try:
            result = agent.invoke({"messages": [("user", prompt)]}, config={"callbacks": [langfuse_handler]})
            print(f"  完成: {result['messages'][-1].content[:100]}...")
        except Exception as e:
            print(f"  错误: {step_name} 失败 - {e}")
            print("  流水线终止")
            break
    else:
        # 所有阶段成功完成
        print(f"\n{'='*60}")
        print("数据分析流水线执行完成！")
        print(f"{'='*60}")

        # 最终报告生成
        final_agent = create_agent(
            model=model,
            tools=[],
            system_prompt="""你是一个数据分析报告撰写助手。
根据以下流水线结果生成一份简洁的管理报告。""",
        )

        report_prompt = (
            f"请基于以下数据分析结果生成管理报告:\n"
            f"- 数据记录: {pipeline_state['raw_data_count']} 条\n"
            f"- 洞察: {', '.join(pipeline_state['insights'])}"
        )
        final_result = final_agent.invoke(
            {"messages": [("user", report_prompt)]}, config={"callbacks": [langfuse_handler]}
        )
        print(f"\n最终管理报告:\n{final_result['messages'][-1].content}")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 补充示例：使用 LangGraph StateGraph 构建自定义工作流
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_6():
    """
    示例：使用 LangGraph StateGraph 显式构建工作流

    目标：掌握 LangGraph 的核心 API
    知识点：
      - StateGraph 的定义与使用
      - START、END、条件边
      - 节点函数与状态传递
      - 条件路由
    """
    print("\n===== 补充示例：使用 LangGraph StateGraph 构建自定义工作流 =====")

    from langgraph.graph import StateGraph, START, END
    from typing import TypedDict, List
    from langchain.agents import create_agent
    from langchain.tools import tool
    import json

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 定义状态 schema
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    class WorkflowState(TypedDict):
        """
        工作流状态定义。
        每个字段代表工作流中的一个数据槽。
        """

        user_input: str  # 用户输入
        classification: str  # 分类结果
        processed_result: str  # 处理结果
        messages: List[str]  # 执行日志
        quality_score: float  # 质量评分
        final_output: str  # 最终输出

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. 定义工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @tool
    def classify_input(text: str) -> str:
        """分类用户输入类型。"""
        if any(kw in text for kw in ["数据", "分析", "统计"]):
            return "data_analysis"
        elif any(kw in text for kw in ["文章", "写作", "文案"]):
            return "content_creation"
        elif any(kw in text for kw in ["审核", "检查", "质量"]):
            return "quality_check"
        else:
            return "general"

    @tool
    def process_data_analysis(query: str) -> str:
        """执行数据分析。"""
        return json.dumps(
            {
                "type": "数据分析",
                "summary": f"分析请求：{query[:50]}...",
                "metrics": {"completeness": 0.95, "accuracy": 0.98},
            },
            ensure_ascii=False,
        )

    @tool
    def process_content_creation(query: str) -> str:
        """执行内容创作。"""
        return json.dumps(
            {
                "type": "内容创作",
                "summary": f"创作请求：{query[:50]}...",
                "quality": "high",
            },
            ensure_ascii=False,
        )

    @tool
    def process_quality_check(query: str) -> str:
        """执行质量检查。"""
        return json.dumps(
            {
                "type": "质量检查",
                "summary": f"检查请求：{query[:50]}...",
                "passed": True,
                "score": 0.92,
            },
            ensure_ascii=False,
        )

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. 定义节点函数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    def classify_node(state: WorkflowState) -> dict:
        """
        分类节点：分析用户输入并分类。
        节点函数接收当前状态，返回状态更新。
        """
        print(f"  [分类节点] 分析输入：{state['user_input'][:30]}...")

        result = classify_input.invoke(state["user_input"])
        classification = result

        return {
            "classification": classification,
            "messages": state.get("messages", []) + [f"分类完成：{classification}"],
        }

    def data_analysis_node(state: WorkflowState) -> dict:
        """数据分析节点。"""
        print(f"  [数据分析节点] 处理：{state['user_input'][:30]}...")

        result = process_data_analysis.invoke(state["user_input"])

        return {
            "processed_result": result,
            "quality_score": 0.95,
            "messages": state.get("messages", []) + ["数据分析完成"],
        }

    def content_creation_node(state: WorkflowState) -> dict:
        """内容创作节点。"""
        print(f"  [内容创作节点] 处理：{state['user_input'][:30]}...")

        result = process_content_creation.invoke(state["user_input"])

        return {
            "processed_result": result,
            "quality_score": 0.88,
            "messages": state.get("messages", []) + ["内容创作完成"],
        }

    def quality_check_node(state: WorkflowState) -> dict:
        """质量检查节点。"""
        print(f"  [质量检查节点] 处理：{state['user_input'][:30]}...")

        result = process_quality_check.invoke(state["user_input"])

        return {
            "processed_result": result,
            "quality_score": 0.92,
            "messages": state.get("messages", []) + ["质量检查完成"],
        }

    def general_node(state: WorkflowState) -> dict:
        """通用处理节点。"""
        print(f"  [通用节点] 处理：{state['user_input'][:30]}...")

        return {
            "processed_result": f"通用处理：{state['user_input']}",
            "quality_score": 0.75,
            "messages": state.get("messages", []) + ["通用处理完成"],
        }

    def generate_output_node(state: WorkflowState) -> dict:
        """生成最终输出节点。"""
        print("  [输出节点] 生成最终报告...")

        output = f"""
        ═══════════════════════════════════════
        工作流执行完成
        ═══════════════════════════════════════
        分类：{state['classification']}
        质量评分：{state['quality_score']:.2f}
        处理结果：{state['processed_result'][:100]}...
        执行步骤：{len(state.get('messages', []))}
        ═══════════════════════════════════════
        """

        return {"final_output": output}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. 定义条件路由函数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    def route_by_classification(state: WorkflowState) -> str:
        """根据分类结果路由到不同节点。"""
        classification = state.get("classification", "general")

        if classification == "data_analysis":
            return "data_analysis"
        elif classification == "content_creation":
            return "content_creation"
        elif classification == "quality_check":
            return "quality_check"
        else:
            return "general"

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 5. 构建 StateGraph
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 构建 StateGraph ---")

    # 创建图构建器
    workflow = StateGraph(WorkflowState)

    # 添加节点
    workflow.add_node("classify", classify_node)
    workflow.add_node("data_analysis", data_analysis_node)
    workflow.add_node("content_creation", content_creation_node)
    workflow.add_node("quality_check", quality_check_node)
    workflow.add_node("general", general_node)
    workflow.add_node("generate_output", generate_output_node)

    # 添加起始边：从 START 到分类节点
    workflow.add_edge(START, "classify")

    # 添加条件边：根据分类结果路由到不同节点
    workflow.add_conditional_edges(
        "classify",  # 源节点
        route_by_classification,  # 路由函数
        [  # 可能的目标节点
            "data_analysis",
            "content_creation",
            "quality_check",
            "general",
        ],
    )

    # 添加处理节点到输出的边
    workflow.add_edge("data_analysis", "generate_output")
    workflow.add_edge("content_creation", "generate_output")
    workflow.add_edge("quality_check", "generate_output")
    workflow.add_edge("general", "generate_output")

    # 添加结束边：从输出节点到 END
    workflow.add_edge("generate_output", END)

    # 编译图
    app = workflow.compile()

    print("StateGraph 构建完成！")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 6. 执行工作流
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 执行工作流演示 ---")

    # 测试用例 1：数据分析
    print("\n[测试 1] 数据分析请求")
    result1 = app.invoke(
        {
            "user_input": "帮我分析一下这组销售数据",
            "messages": [],
        }
    )
    print(f"最终输出:\n{result1['final_output']}")

    # 测试用例 2：内容创作
    print("\n[测试 2] 内容创作请求")
    result2 = app.invoke(
        {
            "user_input": "帮我写一篇产品发布的文章",
            "messages": [],
        }
    )
    print(f"最终输出:\n{result2['final_output']}")

    # 测试用例 3：质量检查
    print("\n[测试 3] 质量检查请求")
    result3 = app.invoke(
        {
            "user_input": "帮我检查一下这个文档的质量",
            "messages": [],
        }
    )
    print(f"最终输出:\n{result3['final_output']}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StateGraph 核心概念总结
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 60)
    print("StateGraph 核心概念总结")
    print("=" * 60)
    print(
        """
    1. StateGraph 构建步骤

       workflow = StateGraph(StateSchema)     # 创建图
       workflow.add_node("name", function)    # 添加节点
       workflow.add_edge(START, "name")       # 添加起始边
       workflow.add_edge("name", END)         # 添加结束边
       workflow.add_conditional_edges(...)    # 添加条件边
       app = workflow.compile()               # 编译

    2. 节点函数签名

       def node_function(state: StateSchema) -> dict:
           # 处理逻辑
           return {"field": value}  # 返回状态更新

    3. 条件路由

       def route_function(state: StateSchema) -> str:
           return "target_node_name"

       workflow.add_conditional_edges(
           "source_node",
           route_function,
           ["possible_target_1", "possible_target_2"],
       )

    4. 特殊节点

       START  - 图的入口
       END    - 图的出口
       只能用于 add_edge() 的第一个或第二个参数

    5. 与 Agent 对比

       ┌─────────────┬──────────────────────┬──────────────────────┐
       │   特性      │    create_agent      │   StateGraph         │
       ├─────────────┼──────────────────────┼──────────────────────┤
       │ 控制粒度    │ LLM 决定工具调用      │ 代码显式控制流程     │
       │ 确定性      │ 低（LLM 可能变化）    │ 高（固定流程）       │
       │ 适用场景    │ 开放式任务            │ 有明确步骤的任务     │
       │ 调试难度    │ 较难                  │ 较易                 │
       └─────────────┴──────────────────────┴──────────────────────┘
    """
    )


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第十九课：自定义工作流设计")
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
# 第 19 课补充知识总结
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ADDITIONAL_NOTES_LESSON19 = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第 19 课补充知识点
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. StateGraph 构建步骤

   workflow = StateGraph(StateSchema)     # 创建图
   workflow.add_node("name", function)    # 添加节点
   workflow.add_edge(START, "name")       # 添加起始边
   workflow.add_edge("name", END)         # 添加结束边
   workflow.add_conditional_edges(...)    # 添加条件边
   app = workflow.compile()               # 编译

2. 节点函数签名

   def node_function(state: StateSchema) -> dict:
       # 处理逻辑
       return {"field": value}  # 返回状态更新

3. 条件路由

   def route_function(state: StateSchema) -> str:
       return "target_node_name"

   workflow.add_conditional_edges(
       "source_node",
       route_function,
       ["possible_target_1", "possible_target_2"],
   )

4. 特殊节点

   START  - 图的入口
   END    - 图的出口
   只能用于 add_edge() 的第一个或第二个参数

5. create_agent vs StateGraph 对比

   ┌─────────────┬──────────────────────┬──────────────────────┐
   │   特性      │    create_agent      │   StateGraph         │
   ├─────────────┼──────────────────────┼──────────────────────┤
   │ 控制粒度    │ LLM 决定工具调用      │ 代码显式控制流程     │
   │ 确定性      │ 低（LLM 可能变化）    │ 高（固定流程）       │
   │ 适用场景    │ 开放式任务            │ 有明确步骤的任务     │
   │ 调试难度    │ 较难                  │ 较易                 │
   └─────────────┴──────────────────────┴──────────────────────┘

6. 何时使用 StateGraph

   - 需要精确控制执行流程
   - 有明确的条件分支逻辑
   - 需要混合确定性和 agentic 行为
   - 需要调试和追踪执行过程
   - 需要并行执行多个独立任务
"""
