"""
第十五课：多代理架构基础
=========================
模块：5.1
目标：掌握多代理系统的概念、架构和实现模式
知识点：
  - 独立 Agent 与子 Agent 的区别
  - 个人助理案例：多专家协作
  - 真正的子代理模式：主代理调用子代理
  - 异步子代理调用
  - 并行执行与结果聚合
  - ainvoke() 异步调用
  - Checkpointer 模式：继承 vs 持续对话
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from dotenv import load_dotenv
import asyncio
import json

# 加载环境变量（从 .env 文件）
load_dotenv()

# 初始化 Langfuse 回调处理器（用于追踪和监控）
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：多代理架构概念与实现模式

    目标：理解多代理系统的基本概念和架构
    知识点：
      - 什么是多代理系统
      - 独立 agent 与子 agent 的区别
      - 何时需要多 agent 架构
    """
    print("\n===== 示例 1：多代理架构概念与实现模式 =====")

    from langchain.agents import create_agent

    from langchain.tools import tool

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 概念说明：独立 Agent vs 子 Agent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 本课演示的是"独立 Agent"模式：
    #   - 每个 agent 独立创建、独立调用
    #   - agent 之间没有层级关系
    #   - 由外部代码控制执行顺序
    #

    # ===== 定义各领域的专用工具 =====

    # 研究代理的工具
    @tool
    def search_research_papers(topic: str, year: int = 2024) -> str:
        """
        搜索学术研究论文。

        参数:
            topic: 研究主题
            year: 发表年份

        返回:
            相关论文列表
        """
        papers_db = {
            "人工智能": [
                {"title": "大语言模型的最新进展", "authors": "Zhang et al.", "year": 2024},
                {"title": "多模态学习的突破", "authors": "Li et al.", "year": 2024},
                {"title": "强化学习在机器人中的应用", "authors": "Wang et al.", "year": 2023},
            ],
            "机器学习": [
                {"title": "深度学习优化方法", "authors": "Chen et al.", "year": 2024},
                {"title": "自监督学习综述", "authors": "Liu et al.", "year": 2024},
            ],
        }
        papers = papers_db.get(topic, [])
        if not papers:
            return f"未找到关于 '{topic}' 的论文"

        results = []
        for p in papers:
            if p["year"] >= year - 1:  # 返回近两年的论文
                results.append(f"{p['title']} - {p['authors']} ({p['year']})")

        return "\n".join(results) if results else f"暂无 {year} 年后的论文"

    # 写作代理的工具
    @tool
    def generate_outline(topic: str, sections: int = 5) -> str:
        """
        生成文章大纲。

        参数:
            topic: 文章主题
            sections: 章节数量

        返回:
            文章大纲
        """
        outline_templates = {
            "学术论文": [
                "1. 引言（研究背景和意义）",
                "2. 相关工作（文献综述）",
                "3. 方法（核心技术）",
                "4. 实验（结果分析）",
                "5. 结论（总结与展望）",
            ],
            "技术报告": [
                "1. 概述",
                "2. 技术架构",
                "3. 实现细节",
                "4. 性能评估",
                "5. 总结",
            ],
        }

        outline = [f"主题: {topic}", f"类型: 学术论文\n"]
        for section in outline_templates["学术论文"][:sections]:
            outline.append(section)

        return "\n".join(outline)

    # 编辑代理的工具
    @tool
    def review_content(content: str, criteria: str = "学术") -> str:
        """
        审查内容质量。

        参数:
            content: 待审查的内容
            criteria: 审查标准（学术、商业、技术）

        返回:
            审查意见和修改建议
        """
        word_count = len(content)

        review = {
            "word_count": word_count,
            "criteria": criteria,
            "scores": {
                "结构": 85,
                "逻辑性": 80,
                "专业性": 90,
                "可读性": 75,
            },
            "suggestions": [
                "建议增加更多数据支撑论点",
                "部分术语可以进一步解释",
                "结论部分可以更加具体",
            ],
        }

        import json

        return json.dumps(review, ensure_ascii=False, indent=2)

    # ===== 创建各领域专用 Agent =====

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 研究 Agent（独立 agent，负责文献搜索）
    research_agent = create_agent(
        model=model,
        tools=[search_research_papers],
        system_prompt="你是一个研究助手，专门帮助用户查找学术论文。",
    )

    # 写作 Agent（独立 agent，负责内容撰写）
    writing_agent = create_agent(
        model=model,
        tools=[generate_outline],
        system_prompt="你是一个写作专家，帮助用户生成文章大纲和撰写内容。",
    )

    # 编辑 Agent（独立 agent，负责内容审查）
    editing_agent = create_agent(
        model=model,
        tools=[review_content],
        system_prompt="你是一个内容编辑，负责审查和优化文章质量。",
    )

    # ===== 演示多代理架构 =====
    print("\n--- 多代理架构演示 ---")
    print("场景：用户要写一篇关于人工智能的学术论文\n")
    print("说明：此模式为'独立 Agent 顺序执行'，由外部代码控制执行流程\n")

    # 步骤 1：研究 Agent 执行文献调研
    print("[步骤 1] 研究 Agent 执行文献调研")
    # from langgraph.checkpoint.memory import InMemorySaver
    # checkpointer = InMemorySaver()
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码解释：config={"configurable": {"thread_id": "..."}}
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # thread_id 用于标识和追踪一次独立的对话会话。
    #
    # 每个 thread_id 对应一个独立的对话状态（消息历史）。
    # 如果启用了 checkpointer（如 InMemorySaver），系统会根据
    # thread_id 自动保存和恢复对话上下文。
    #
    # 不设置 thread_id：每次调用都是全新的对话，无历史记录。
    # 设置 thread_id：同一 thread_id 的多次调用共享对话历史。
    #
    # 类似微信的"聊天窗口"：
    #   thread_id="research-001" -> 研究对话窗口
    #   thread_id="writing-001" -> 写作对话窗口
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    research_config = {"configurable": {"thread_id": "research-001"}, "callbacks": [langfuse_handler]}
    research_result = research_agent.invoke(
        {"messages": [("user", "帮我搜索人工智能领域的最新论文")]},
        config=research_config,
    )
    print(f"研究结果: {research_result['messages'][-1].content[:200]}...\n")

    # 步骤 2：写作代理生成大纲
    print("[步骤 2] 写作代理生成文章大纲")
    writing_config = {"configurable": {"thread_id": "writing-001"}, "callbacks": [langfuse_handler]}
    writing_result = writing_agent.invoke(
        {"messages": [("user", "帮我生成一篇关于人工智能的学术论文大纲")]},
        config=writing_config,
    )
    print(f"文章大纲: {writing_result['messages'][-1].content}\n")

    # 步骤 3：编辑代理审查内容
    print("[步骤 3] 编辑代理审查内容质量")
    editing_config = {"configurable": {"thread_id": "editing-001"}, "callbacks": [langfuse_handler]}
    editing_result = editing_agent.invoke(
        {"messages": [("user", "帮我审查一下这段学术论文的内容质量")]},
        config=editing_config,
    )
    print(f"审查结果: {editing_result['messages'][-1].content[:200]}...\n")

    print("--- 多代理协作完成 ---")
    print("总结：多代理系统适合复杂任务，每个 agent 专注于特定领域，")
    print("     由外部代码按顺序调用各 agent 完成整体任务。")
    print("\n注意：此示例中各 agent 是独立的，不是子 agent。")


def example_2():
    """
    示例 2：个人助理案例 - 多专家协作

    目标：构建一个由多个专家代理组成的个人助理系统
    知识点：
      - 多专家代理设计
      - 任务路由分发
      - 结果聚合与呈现
    """
    print("\n===== 示例 2：个人助理案例 - 多专家协作 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool

    # ===== 专家代理工具定义 =====

    # 健康顾问工具
    @tool
    def get_health_advice(concern: str) -> str:
        """
        获取健康建议。

        参数:
            concern: 健康关注点（如睡眠、饮食、运动）

        返回:
            专业健康建议
        """
        advice_db = {
            "睡眠": "建议：1) 保持规律作息；2) 睡前避免使用电子设备；3) 创建舒适的睡眠环境；4) 适量运动但避免睡前剧烈运动。",
            "饮食": "建议：1) 均衡膳食，多蔬果少油脂；2) 每日饮水 2000ml；3) 减少加工食品摄入；4) 规律三餐。",
            "运动": "建议：1) 每周至少 150 分钟中等强度有氧运动；2) 结合力量训练；3) 运动前后做好热身和拉伸。",
        }
        return advice_db.get(concern, f"建议咨询专业医生获取关于 '{concern}' 的详细指导。")

    # 财务顾问工具
    @tool
    def get_financial_advice(goal: str) -> str:
        """
        获取理财建议。

        参数:
            goal: 理财目标（如储蓄、投资、消费）

        返回:
            专业理财建议
        """
        advice_db = {
            "储蓄": "建议：1) 制定月度预算；2) 自动转账储蓄（收入的 20%）；3) 建立应急基金（3-6 个月生活费）。",
            "投资": "建议：1) 分散投资降低风险；2) 长期投资优于短期投机；3) 了解自身风险承受能力。",
            "消费": "建议：1) 区分需要和想要；2) 大额消费前等待 48 小时；3) 使用记账软件跟踪支出。",
        }
        return advice_db.get(goal, f"建议咨询持牌理财顾问获取关于 '{goal}' 的详细指导。")

    # 学习顾问工具
    @tool
    def get_learning_plan(subject: str, hours_per_week: int = 10) -> str:
        """
        生成学习计划。

        参数:
            subject: 学习科目
            hours_per_week: 每周学习小时数

        返回:
            详细学习计划
        """
        plans_db = {
            "编程": {
                "周计划": f"每周 {hours_per_week} 小时",
                "阶段 1": "基础语法（2 周）",
                "阶段 2": "项目实战（4 周）",
                "阶段 3": "算法与数据结构（4 周）",
                "推荐资源": "在线课程、开源项目、编程社区",
            },
            "英语": {
                "周计划": f"每周 {hours_per_week} 小时",
                "阶段 1": "词汇与语法（4 周）",
                "阶段 2": "听力与口语（4 周）",
                "阶段 3": "阅读与写作（4 周）",
                "推荐资源": "英语学习 App、英文播客、外教练习",
            },
        }
        plan = plans_db.get(subject)
        if plan:
            return json.dumps(plan, ensure_ascii=False, indent=2)
        return f"暂无 '{subject}' 的标准学习计划，建议咨询专业导师。"

    # ===== 创建专家代理 =====
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 使用 InMemorySaver 实现多轮对话记忆
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # checkpointer 用于保存对话状态，使代理能够记住之前的交互。
    # 同一 thread_id 的多次调用共享对话历史。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    from langgraph.checkpoint.memory import InMemorySaver

    # 健康顾问代理（带记忆）
    health_agent = create_agent(
        model=model,
        tools=[get_health_advice],
        system_prompt="你是一个健康顾问，专注于为用户提供科学的健康建议。记住用户的健康偏好和历史咨询记录。",
        checkpointer=InMemorySaver(),
    )

    # 财务顾问代理（带记忆）
    finance_agent = create_agent(
        model=model,
        tools=[get_financial_advice],
        system_prompt="你是一个理财顾问，帮助用户制定合理的财务规划。记住用户的财务目标和风险偏好。",
        checkpointer=InMemorySaver(),
    )

    # 学习顾问代理（带记忆）
    learning_agent = create_agent(
        model=model,
        tools=[get_learning_plan],
        system_prompt="你是一个学习规划师，帮助用户制定高效的学习计划。记住用户的学习进度和偏好。",
        checkpointer=InMemorySaver(),
    )

    # ===== 演示个人助理系统 =====
    print("\n--- 个人助理系统演示 ---")
    print("场景：用户向个人助理提出不同领域的问题，并展示多轮对话记忆能力\n")

    # 场景 1：健康咨询
    print("[场景 1] 健康咨询")
    health_config = {"configurable": {"thread_id": "health-001"}, "callbacks": [langfuse_handler]}
    health_result = health_agent.invoke(
        {"messages": [("user", "我最近睡眠质量不好，有什么建议？")]},
        config=health_config,
    )
    print(f"健康顾问：{health_result['messages'][-1].content}\n")

    # 场景 2：理财规划
    print("[场景 2] 理财规划")
    finance_config = {"configurable": {"thread_id": "finance-001"}, "callbacks": [langfuse_handler]}
    finance_result = finance_agent.invoke(
        {"messages": [("user", "我想开始学习投资理财，有什么建议？")]},
        config=finance_config,
    )
    print(f"理财顾问：{finance_result['messages'][-1].content}\n")

    # 场景 3：学习规划
    print("[场景 3] 学习规划")
    learning_config = {"configurable": {"thread_id": "learning-001"}, "callbacks": [langfuse_handler]}
    learning_result = learning_agent.invoke(
        {"messages": [("user", "我想学编程，每周能有 10 小时，帮我做个计划")]},
        config=learning_config,
    )
    print(f"学习顾问：{learning_result['messages'][-1].content}\n")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 多轮对话演示：展示记忆能力
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 多轮对话演示：健康顾问记住之前的咨询 ---")
    print("说明：使用相同的 thread_id='health-001'，代理能记住之前的对话内容\n")

    # 第一轮：用户咨询睡眠问题（已在上面执行）
    print("[第一轮] 用户：我最近睡眠质量不好，有什么建议？")
    print("  （已在场景 1 中回答）\n")

    # 第二轮：用户追问，代理需要记住之前的上下文
    print("[第二轮] 用户：刚才你说的睡前避免使用电子设备，那如果必须用手机工作怎么办？")
    health_result_round2 = health_agent.invoke(
        {"messages": [("user", "刚才你说的睡前避免使用电子设备，那如果必须用手机工作怎么办？")]},
        config=health_config,  # 使用相同的 thread_id
    )
    print(f"健康顾问：{health_result_round2['messages'][-1].content}\n")

    # 第三轮：用户再次追问，展示持续记忆
    print("[第三轮] 用户：还有我之前说的睡眠不好，你觉得需要去医院检查吗？")
    health_result_round3 = health_agent.invoke(
        {"messages": [("user", "还有我之前说的睡眠不好，你觉得需要去医院检查吗？")]},
        config=health_config,  # 使用相同的 thread_id
    )
    print(f"健康顾问：{health_result_round3['messages'][-1].content}\n")

    print("--- 个人助理系统演示完成 ---")
    print("总结：通过 checkpointer + thread_id，代理能够记住多轮对话历史，")
    print("     实现更自然的交互体验。")


def example_3():
    """
    示例 3：真正的子代理模式 - 主代理调用子代理

    目标：掌握真正的子代理模式实现
    知识点：
      - 子代理的创建与封装
      - 用@tool 包装子代理的 invoke 方法
      - 主代理调用子代理（而非普通工具函数）
      - PostgresSaver 持久化存储
    """
    print("\n===== 示例 3：真正的子代理模式 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    from psycopg_pool import ConnectionPool
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 数据库连接配置
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    DB_URI = "postgresql://xiaoming:123123@localhost:5433/ai_memory"

    def get_checkpointer(db_uri: str = DB_URI, max_size: int = 5, setup: bool = True) -> PostgresSaver:
        """
        创建 PostgresSaver 检查点保存器（使用连接池）。

        参数:
            db_uri: 数据库连接字符串
            max_size: 连接池最大连接数
            setup: 是否执行 setup() 创建表结构（首次运行需要）

        返回:
            PostgresSaver 实例
        """
        connection_kwargs = {
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        }
        pool = ConnectionPool(
            conninfo=db_uri,
            max_size=max_size,
            kwargs=connection_kwargs,
        )

        checkpointer = PostgresSaver(pool)
        if setup:
            checkpointer.setup()

        return checkpointer

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 步骤 1：创建子代理（独立的专用 agent）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[步骤 1] 创建子代理...")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 数据分析子代理
    data_analyst_agent = create_agent(
        model=model,
        tools=[],  # 子代理可以有自己专用的工具
        system_prompt="""你是数据分析专家，专门分析销售、用户等数据。
请直接返回格式化的数据分析结果，使用 JSON 格式。

可用数据：
- 销售数据：total_revenue=5000000, total_orders=12500, avg_order_value=400
- 用户数据：total_users=250000, monthly_active=180000, retention_rate=72%""",
    )

    # 内容撰写子代理
    content_writer_agent = create_agent(
        model=model,
        tools=[],
        system_prompt="""你是内容创作专家，专门撰写新闻稿、博客等内容。
请直接返回撰写的完整内容，语气专业。

可写主题：
- 产品发布：性能提升 40%，新增 AI 功能，用户体验优化
- 技术博客：LangChain Agent 构建，自动化代码生成""",
    )

    # 项目管理子代理
    project_manager_agent = create_agent(
        model=model,
        tools=[],
        system_prompt="""你是项目管理专家，提供排期、分工等建议。
请直接返回结构化的项目管理建议。

常用模板：
- 排期：需求分析 (1 周) → 设计开发 (3 周) → 测试优化 (1 周) → 上线监控
- 分工：产品、开发、测试、运维各司其职""",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 步骤 2：将子代理封装为工具（真正的子代理模式！）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("[步骤 2] 将子代理封装为工具...")

    @tool
    def delegate_to_data_analyst(query: str) -> str:
        """
        将数据分析任务委托给数据分析子代理。

        参数:
            query: 数据分析需求，如"分析今年的销售数据"

        返回:
            数据分析子代理的分析结果
        """
        # 真正的子代理模式：调用子 agent 的 invoke 方法
        result = data_analyst_agent.invoke(
            {"messages": [("user", f"请分析：{query}")]}, config={"callbacks": [langfuse_handler]}
        )
        return result["messages"][-1].content

    @tool
    def delegate_to_content_writer(topic: str) -> str:
        """
        将内容撰写任务委托给内容创作子代理。

        参数:
            topic: 内容主题，如"写一篇产品发布新闻稿"

        返回:
            内容撰写子代理的创作结果
        """
        result = content_writer_agent.invoke(
            {"messages": [("user", f"请撰写：{topic}")]}, config={"callbacks": [langfuse_handler]}
        )
        return result["messages"][-1].content

    @tool
    def delegate_to_project_manager(task: str) -> str:
        """
        将项目管理任务委托给项目管理子代理。

        参数:
            task: 项目管理需求，如"新项目怎么做排期和分工"

        返回:
            项目管理子代理的建议
        """
        result = project_manager_agent.invoke(
            {"messages": [("user", f"请指导：{task}")]}, config={"callbacks": [langfuse_handler]}
        )
        return result["messages"][-1].content

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 步骤 3：创建主代理（协调者），工具是子代理
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("[步骤 3] 创建主代理（协调者）...")

    # 使用 PostgresSaver 持久化存储对话状态
    checkpointer = get_checkpointer()

    # 主代理：负责任务分解和委托
    # 关键点：tools 参数传入的是子代理封装的工具，不是普通函数！
    coordinator_agent = create_agent(
        model=model,
        tools=[delegate_to_data_analyst, delegate_to_content_writer, delegate_to_project_manager],
        checkpointer=checkpointer,
        system_prompt="""你是一个任务协调者，负责将用户的需求分解并委托给合适的子代理：

- 数据分析需求（如"分析销售数据"、"用户增长情况"）→ 调用 delegate_to_data_analyst
- 内容撰写需求（如"写新闻稿"、"写博客文章"）→ 调用 delegate_to_content_writer
- 项目管理需求（如"排期"、"分工"、"团队管理"）→ 调用 delegate_to_project_manager

请准确判断用户的需求类型，自动调用对应的子代理处理。""",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 步骤 4：演示子代理模式
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[步骤 4] 演示主代理调用子代理...")
    print("\n--- 任务分解与委托演示（真正的子代理模式） ---")

    config = {"configurable": {"thread_id": "subagent-001"}, "callbacks": [langfuse_handler]}

    # 场景 1：主代理自动调用数据分析子代理
    print("\n[场景 1] 数据分析委托")
    user_input1 = "帮我分析一下今年的销售数据"
    print(f"用户：{user_input1}")
    print("  → 主代理判断需要数据分析，自动调用数据分析子代理")
    result1 = coordinator_agent.invoke(
        {"messages": [("user", user_input1)]},
        config=config,
    )
    print(f"协调者：{result1['messages'][-1].content[:200]}...")

    # 场景 2：主代理自动调用内容撰写子代理
    print("\n[场景 2] 内容撰写委托")
    user_input2 = "帮我写一篇产品发布的新闻稿"
    print(f"用户：{user_input2}")
    print("  → 主代理判断需要内容撰写，自动调用内容撰写子代理")
    result2 = coordinator_agent.invoke(
        {"messages": [("user", user_input2)]},
        config=config,
    )
    print(f"协调者：{result2['messages'][-1].content[:200]}...")

    # 场景 3：主代理自动调用项目管理子代理
    print("\n[场景 3] 项目管理委托")
    user_input3 = "新项目怎么做排期和分工？"
    print(f"用户：{user_input3}")
    print("  → 主代理判断需要项目管理，自动调用项目管理子代理")
    result3 = coordinator_agent.invoke(
        {"messages": [("user", user_input3)]},
        config=config,
    )
    print(f"协调者：{result3['messages'][-1].content[:200]}...")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 总结
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 总结：真正的子代理模式 ---")
    print("1. 子代理是独立的 Agent（用 create_agent 创建）")
    print("2. 用@tool 包装子代理的 invoke 方法，使其可作为工具被调用")
    print("3. 主代理的 tools 参数传入子代理封装的工具")
    print("4. 主代理根据用户输入自动决定调用哪个子代理")
    print("\n与工具函数模式的区别：")
    print("- 工具函数：@tool 返回硬编码/模拟的数据")
    print("- 子代理模式：@tool 调用另一个 Agent，该 Agent 有完整的推理和工具使用能力")


def example_4():
    """
    示例 4：异步子代理调用

    目标：掌握使用 asyncio 并行调用多个子代理
    知识点：
      - asyncio.gather 并行执行
      - 异步工具调用
      - 结果收集
    """
    print("\n===== 示例 4：异步子代理调用 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool

    # ===== 定义多个子代理工具 =====

    @tool
    def get_market_analysis(region: str) -> str:
        """
        获取指定地区的市场分析。

        参数:
            region: 地区名称

        返回:
            市场分析报告
        """
        analysis_db = {
            "中国市场": "中国市场规模持续增长，预计 2024 年达到 5 万亿。消费升级为关键驱动力。",
            "美国市场": "美国市场成熟稳定，技术创新是主要竞争方向。AI 和云计算增长迅速。",
            "欧洲市场": "欧洲市场重视数据隐私和可持续发展，绿色科技需求旺盛。",
        }
        return analysis_db.get(region, f"暂无 {region} 的市场分析数据。")

    @tool
    def get_competitor_analysis(industry: str) -> str:
        """
        获取竞争对手分析。

        参数:
            industry: 行业名称

        返回:
            竞争对手分析报告
        """
        competitor_db = {
            "AI": "主要竞争者包括 OpenAI、Google、Anthropic。技术差异化是关键竞争策略。",
            "电商": "阿里巴巴、京东、拼多多三足鼎立。直播电商是新增长点。",
            "金融": "传统银行与金融科技公司竞争激烈。数字化服务是趋势。",
        }
        return competitor_db.get(industry, f"暂无 {industry} 行业的竞争分析。")

    @tool
    def get_risk_assessment(project_type: str) -> str:
        """
        进行项目风险评估。

        参数:
            project_type: 项目类型

        返回:
            风险评估报告
        """
        risk_db = {
            "技术项目": "风险等级：中等。主要风险：技术可行性、人才短缺、进度延迟。",
            "市场拓展": "风险等级：高。主要风险：市场竞争、用户需求不确定、资金投入大。",
            "产品升级": "风险等级：低。主要风险：用户体验变化、兼容性问题。",
        }
        return risk_db.get(project_type, f"暂无 {project_type} 项目的风险评估。")

    # ===== 创建领域专用 Agent =====
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    market_agent = create_agent(
        model=model,
        tools=[get_market_analysis],
        system_prompt="你是市场分析专家，提供各地区的市场分析报告。",
    )

    competitor_agent = create_agent(
        model=model,
        tools=[get_competitor_analysis],
        system_prompt="你是竞争对手分析专家，提供行业竞争格局分析。",
    )

    risk_agent = create_agent(
        model=model,
        tools=[get_risk_assessment],
        system_prompt="你是风险评估专家，为项目提供风险评估报告。",
    )

    # ===== 异步并行调用多个独立 Agent =====
    async def run_async_agents():
        """异步运行多个独立 Agent，模拟并行执行"""

        print("\n--- 异步 Agent 并行调用演示 ---")
        print("场景：为新项目同时执行市场分析、竞争分析和风险评估\n")

        # 定义三个 Agent 的调用任务
        tasks = [
            market_agent.ainvoke(
                {"messages": [("user", "分析一下中国市场的现状")]},
                config={"configurable": {"thread_id": "async-market-001"}, "callbacks": [langfuse_handler]},
            ),
            competitor_agent.ainvoke(
                {"messages": [("user", "AI 行业的竞争格局如何？")]},
                config={"configurable": {"thread_id": "async-competitor-001"}, "callbacks": [langfuse_handler]},
            ),
            risk_agent.ainvoke(
                {"messages": [("user", "评估一个技术项目的风险")]},
                config={"configurable": {"thread_id": "async-risk-001"}, "callbacks": [langfuse_handler]},
            ),
        ]

        # 使用 asyncio.gather 并行执行所有任务
        print("[并行执行中...]")
        results = await asyncio.gather(*tasks)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：ainvoke() + asyncio.gather()
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ainvoke() 是 invoke() 的异步版本。
        #
        # invoke() 是同步方法，会阻塞等待模型返回结果。
        # ainvoke() 是异步方法，用于 async/await 场景。
        #
        #   # 同步
        #   result = agent.invoke({"messages": [("user", "你好")]})
        #
        #   # 异步
        #   result = await agent.ainvoke({"messages": [("user", "你好")]})
        #
        # 在多 Agent 场景中，异步调用可以实现并行执行：
        #
        # 串行执行（总耗时 = 各 Agent 耗时之和）:
        #   result_a = agent_a.invoke(input)
        #   result_b = agent_b.invoke(input)
        #
        # 并行执行（总耗时 = 最慢的 Agent 耗时）:
        #   results = await asyncio.gather(
        #       agent_a.ainvoke(input),
        #       agent_b.ainvoke(input),
        #   )
        #
        # asyncio.gather() 接收多个 coroutine，并发执行并返回结果列表。
        # 所有任务同时启动，等待最慢的那个完成后统一返回。
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        # 收集并展示结果
        print("\n[结果聚合]")
        print("=" * 60)

        print("\n[1/3] 市场分析报告:")
        print(results[0]["messages"][-1].content)

        print("\n[2/3] 竞争对手分析报告:")
        print(results[1]["messages"][-1].content)

        print("\n[3/3] 风险评估报告:")
        print(results[2]["messages"][-1].content)

        print("\n" + "=" * 60)
        print("--- 异步 Agent 执行完成 ---")

    # 运行异步任务
    asyncio.run(run_async_agents())

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 同步 vs 异步 Agent 对比
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 60)
    print("同步 vs 异步 Agent 对比")
    print("=" * 60)
    print(
        """
    ┌─────────────┬─────────────────────┬─────────────────────────┐
    │    特性     │     同步 (Sync)     │    异步 (Async)         │
    ├─────────────┼─────────────────────┼─────────────────────────┤
    │ 调用方式    │ 顺序执行，阻塞等待   │ 并行执行，不阻塞         │
    │ 适用场景    │ 需要前一个结果继续   │ 独立任务，无需等待       │
    │ 实现复杂度  │ 简单                │ 较复杂（需要 async/await） │
    │ 总耗时      │ T1 + T2 + T3        │ max(T1, T2, T3)         │
    └─────────────┴─────────────────────┴─────────────────────────┘

    选择建议：
    - 同步：任务之间有依赖关系，需要按顺序执行
    - 异步：任务相互独立，可以并行执行以提高效率
    """
    )


def example_5():
    """
    示例 5：真正的子代理模式 - 主代理协调多领域评审

    目标：掌握真正的子代理模式，主代理作为协调者调用子代理
    知识点：
      - 子代理的创建与封装
      - 用@tool 包装子代理的 invoke 方法
      - 主代理调用子代理（而非外部代码直接调用）
      - 异步子代理调用与结果聚合
    """
    print("\n===== 示例 5：真正的子代理模式 - 主代理协调多领域评审 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    from datetime import datetime

    # ===== 步骤 1：定义子代理专用的工具 =====

    @tool
    def get_technical_review(feature: str) -> str:
        """
        获取技术评审报告。

        参数:
            feature: 功能或技术特性

        返回:
            技术评审意见
        """
        reviews = {
            "AI 功能": json.dumps(
                {
                    "可行性": "高",
                    "技术栈": "Python + LangChain + LLM API",
                    "预计工时": "4-6 周",
                    "风险点": "模型 API 稳定性、响应延迟",
                    "建议": "先做 POC 验证，再全面开发",
                },
                ensure_ascii=False,
                indent=2,
            ),
            "数据看板": json.dumps(
                {
                    "可行性": "高",
                    "技术栈": "React + ECharts + 数据 API",
                    "预计工时": "2-3 周",
                    "风险点": "数据实时性、大数据量性能",
                    "建议": "采用异步加载，做好分页和缓存",
                },
                ensure_ascii=False,
                indent=2,
            ),
        }
        return reviews.get(feature, f"暂无 '{feature}' 的技术评审数据。")

    @tool
    def get_product_review(feature: str) -> str:
        """
        获取产品评审报告。

        参数:
            feature: 产品功能

        返回:
            产品评审意见
        """
        reviews = {
            "AI 功能": json.dumps(
                {
                    "用户价值": "高 - 提升效率和体验",
                    "市场需求": "强烈 - 竞品已在布局",
                    "优先级": "P0（最高）",
                    "用户体验": "需简化操作流程，提供清晰引导",
                    "建议": "聚焦核心场景，避免功能膨胀",
                },
                ensure_ascii=False,
                indent=2,
            ),
            "数据看板": json.dumps(
                {
                    "用户价值": "中 - 辅助决策",
                    "市场需求": "中等 - 内部需求为主",
                    "优先级": "P1",
                    "用户体验": "需直观清晰，避免信息过载",
                    "建议": "先做核心指标，后续迭代丰富",
                },
                ensure_ascii=False,
                indent=2,
            ),
        }
        return reviews.get(feature, f"暂无 '{feature}' 的产品评审数据。")

    @tool
    def get_business_review(feature: str) -> str:
        """
        获取商业评审报告。

        参数:
            feature: 商业功能

        返回:
            商业评审意见
        """
        reviews = {
            "AI 功能": json.dumps(
                {
                    "商业价值": "高 - 差异化竞争优势",
                    "收入影响": "预计提升 15-20% 客单价",
                    "成本估算": "初期投入 50-80 万",
                    "ROI": "预计 6 个月内回本",
                    "建议": "可作为核心卖点推广",
                },
                ensure_ascii=False,
                indent=2,
            ),
            "数据看板": json.dumps(
                {
                    "商业价值": "中 - 提升客户留存",
                    "收入影响": "间接影响，预计降低 5% 流失率",
                    "成本估算": "初期投入 20-30 万",
                    "ROI": "预计 12 个月回本",
                    "建议": "作为增值服务提供",
                },
                ensure_ascii=False,
                indent=2,
            ),
        }
        return reviews.get(feature, f"暂无 '{feature}' 的商业评审数据。")

    # ===== 步骤 2：创建子代理（独立的领域专用 Agent）=====
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.2)

    # 技术评审子代理
    technical_agent = create_agent(
        model=model,
        tools=[get_technical_review],
        system_prompt="你是技术评审专家，从技术可行性、架构、风险等角度评估功能。",
    )

    product_agent = create_agent(
        model=model,
        tools=[get_product_review],
        system_prompt="你是产品评审专家，从用户价值、市场需求、体验等角度评估功能。",
    )

    business_agent = create_agent(
        model=model,
        tools=[get_business_review],
        system_prompt="你是商业评审专家，从商业价值、ROI、成本等角度评估功能。",
    )

    # ===== 步骤 3：将子代理封装为工具（真正的子代理模式！）=====
    # 关键：用@tool 包装子代理的 invoke 方法，使其可作为工具被主代理调用

    @tool
    def call_technical_agent(query: str) -> str:
        """
        调用技术评审子代理。

        参数:
            query: 技术评审需求

        返回:
            技术评审子代理的评审结果
        """
        result = technical_agent.invoke({"messages": [("user", query)]}, config={"callbacks": [langfuse_handler]})
        return result["messages"][-1].content

    @tool
    def call_product_agent(query: str) -> str:
        """
        调用产品评审子代理。

        参数:
            query: 产品评审需求

        返回:
            产品评审子代理的评审结果
        """
        result = product_agent.invoke({"messages": [("user", query)]}, config={"callbacks": [langfuse_handler]})
        return result["messages"][-1].content

    @tool
    def call_business_agent(query: str) -> str:
        """
        调用商业评审子代理。

        参数:
            query: 商业评审需求

        返回:
            商业评审子代理的评审结果
        """
        result = business_agent.invoke({"messages": [("user", query)]}, config={"callbacks": [langfuse_handler]})
        return result["messages"][-1].content

    # ===== 步骤 4：创建主代理（协调者），工具是子代理 =====
    # 关键：主代理的 tools 参数传入的是子代理封装的工具，不是普通函数！

    coordinator_agent = create_agent(
        model=model,
        tools=[call_technical_agent, call_product_agent, call_business_agent],
        system_prompt="""你是一个任务协调者，负责将用户的需求分解并委托给合适的子代理：

- 技术评审需求（如"技术可行性"、"架构评估"、"技术风险"）→ 调用 call_technical_agent
- 产品评审需求（如"产品价值"、"市场需求"、"用户体验"）→ 调用 call_product_agent
- 商业评审需求（如"商业价值"、"ROI"、"成本估算"）→ 调用 call_business_agent

请准确判断用户的需求类型，自动调用对应的子代理处理。""",
    )

    # ===== 步骤 5：演示主代理调用子代理（真正的子代理模式）=====
    print("\n--- 真正的子代理模式演示 ---")
    print("场景：用户向主代理提出综合评审需求，主代理自动分解并调用子代理\n")

    config = {"configurable": {"thread_id": "coordinator-001"}, "callbacks": [langfuse_handler]}

    # 场景 1：主代理自动调用技术评审子代理
    print("[场景 1] 技术评审委托")
    user_input1 = "帮我做一下 AI 功能的技术评审"
    print(f"用户：{user_input1}")
    print("  → 主代理判断需要技术评审，自动调用技术评审子代理")
    result1 = coordinator_agent.invoke(
        {"messages": [("user", user_input1)]},
        config=config,
    )
    print(f"协调者：{result1['messages'][-1].content[:300]}...\n")

    # 场景 2：主代理自动调用产品评审子代理
    print("[场景 2] 产品评审委托")
    user_input2 = "帮我做一下 AI 功能的产品评审"
    print(f"用户：{user_input2}")
    print("  → 主代理判断需要产品评审，自动调用产品评审子代理")
    result2 = coordinator_agent.invoke(
        {"messages": [("user", user_input2)]},
        config=config,
    )
    print(f"协调者：{result2['messages'][-1].content[:300]}...\n")

    # 场景 3：主代理自动调用商业评审子代理
    print("[场景 3] 商业评审委托")
    user_input3 = "帮我做一下 AI 功能的商业评审"
    print(f"用户：{user_input3}")
    print("  → 主代理判断需要商业评审，自动调用商业评审子代理")
    result3 = coordinator_agent.invoke(
        {"messages": [("user", user_input3)]},
        config=config,
    )
    print(f"协调者：{result3['messages'][-1].content[:300]}...\n")

    # ===== 步骤 6：异步并行调用多个子代理（高级用法）=====
    # 说明：这是子代理模式的另一种用法，外部代码直接调用子代理（非主代理协调）
    async def run_parallel_with_aggregation():
        """并行执行多个子代理并聚合结果"""

        print("\n--- 异步并行调用子代理演示 ---")
        feature_name = "数据看板"
        print(f"场景：对 '{feature_name}' 同时执行技术、产品、商业评审（外部代码控制）\n")

        # 并行执行三个评审
        tasks = [
            technical_agent.ainvoke(
                {"messages": [("user", f"帮我做一下 {feature_name} 的技术评审")]},
                config={"configurable": {"thread_id": "parallel-tech-001"}, "callbacks": [langfuse_handler]},
            ),
            product_agent.ainvoke(
                {"messages": [("user", f"帮我做一下 {feature_name} 的产品评审")]},
                config={"configurable": {"thread_id": "parallel-product-001"}, "callbacks": [langfuse_handler]},
            ),
            business_agent.ainvoke(
                {"messages": [("user", f"帮我做一下 {feature_name} 的商业评审")]},
                config={"configurable": {"thread_id": "parallel-business-001"}, "callbacks": [langfuse_handler]},
            ),
        ]

        print("[并行执行中，请稍候...]")
        results = await asyncio.gather(*tasks)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 代码解释：asyncio.gather() 并行执行
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # asyncio.gather() 接收多个 coroutine，并发执行并返回结果列表。
        #
        # 串行执行（总耗时 = 各 Agent 耗时之和）:
        #   result_a = agent_a.invoke(input)
        #   result_b = agent_b.invoke(input)
        #   result_c = agent_c.invoke(input)
        #
        # 并行执行（总耗时 = 最慢的 Agent 耗时）:
        #   results = await asyncio.gather(
        #       agent_a.ainvoke(input),
        #       agent_b.ainvoke(input),
        #       agent_c.ainvoke(input),
        #   )
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        # 聚合结果生成统一报告
        print("\n" + "=" * 60)
        print(f"       综合评审报告 - {feature_name}")
        print(f"       生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print("=" * 60)

        # 技术评审结果
        print("\n【技术评审】")
        print(results[0]["messages"][-1].content)

        # 产品评审结果
        print("\n【产品评审】")
        print(results[1]["messages"][-1].content)

        # 商业评审结果
        print("\n【商业评审】")
        print(results[2]["messages"][-1].content)

        # 综合结论
        print("\n" + "=" * 60)
        print("【综合结论】")
        print("- 技术可行性：高")
        print("- 产品价值：中")
        print("- 商业价值：中")
        print("- 建议：作为增值服务提供")
        print("=" * 60)

    # 运行异步并行聚合任务
    asyncio.run(run_parallel_with_aggregation())

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 总结
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 总结：真正的子代理模式 ---")
    print("1. 子代理是独立的 Agent（用 create_agent 创建）")
    print("2. 用@tool 包装子代理的 invoke 方法，使其可作为工具被调用")
    print("3. 主代理的 tools 参数传入子代理封装的工具")
    print("4. 主代理根据用户输入自动决定调用哪个子代理")
    print("\n与示例 4 的区别：")
    print("- 示例 4：独立 Agent 模式，外部代码控制执行顺序")
    print("- 示例 5：子代理模式，主代理（协调者）自动调用子代理")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 补充知识：子代理的 Checkpointing 和 State Inspection
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def example_checkpointing():
    """
    补充示例：子代理 Checkpointing 模式说明

    目标：理解子代理的持久化模式选择
    知识点：
      - 继承 Checkpointer 模式（默认）
      - 持续对话模式（checkpointer=True）
      - 状态可见性
    """
    print("\n===== 补充示例：子代理 Checkpointing 模式 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver

    @tool
    def simple_tool(query: str) -> str:
        """简单工具。"""
        return f"处理结果：{query}"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 模式 1：继承 Checkpointer（默认）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 每个子代理调用从空白状态开始
    # 支持 interrupts，安全并行执行
    subagent_fresh = create_agent(
        model=model,
        tools=[simple_tool],
        system_prompt="你是子代理，每次调用都是全新的对话。",
        # 不设置 checkpointer，继承主代理的 checkpointer（如果有）
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 模式 2：持续对话模式
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 子代理维护自己的对话历史
    # 跨调用持久化，适合需要记忆的专用代理
    subagent_persistent = create_agent(
        model=model,
        tools=[simple_tool],
        system_prompt="你是子代理，能记住之前的对话。",
        checkpointer=InMemorySaver(),  # 子代理有自己的持久化
    )

    print("\n--- Checkpointer 模式对比 ---")
    print(
        """
    ┌─────────────────────┬──────────────────────────┬──────────────────────┐
    │       特性          │    继承模式（默认）       │   持续对话模式       │
    ├─────────────────────┼──────────────────────────┼──────────────────────┤
    │ 状态初始化          │ 每次调用空白状态          │ 从存储恢复状态        │
    │ 对话记忆            │ 无（子代理内部无记忆）     │ 有（跨调用记忆）      │
    │ 并行执行            │ 安全                       │ 需要小心处理         │
    │ Interrupts 支持     │ 支持                       │ 支持                 │
    │ 适用场景            │ 大多数子代理场景          │ 需要专用记忆的代理    │
    └─────────────────────┴──────────────────────────┴──────────────────────┘

    选择建议：
    - 默认使用继承模式（不设置 checkpointer）
    - 仅当子代理需要记住跨调用历史时使用持续对话模式
    - 注意：持续对话模式需要管理独立的 thread_id

    状态可见性说明：
    - 子代理在工具函数中调用，LangGraph 无法静态发现它们
    - get_state(subgraphs=True) 不会返回子代理状态
    - 如需读取嵌套状态，使用节点函数调用子代理（见第 19 课）
    """
    )


def main(example_number: int):
    """
    运行指定的示例

    参数:
        example_number: 示例编号（1-6，C=checkpointing 补充）
    """
    print("=" * 60)
    print("第十五课：多代理架构基础")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,
        6: example_checkpointing,
        "C": example_checkpointing,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在，请选择 1-6 或 C")


if __name__ == "__main__":
    # 修改这里的数字来运行不同的示例（1-6）
    # 使用 "C" 或 6 运行 checkpointing 补充示例
    main(5)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 第 15 课补充知识总结
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ADDITIONAL_NOTES_LESSON15 = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第 15 课补充知识点
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. 同步 vs 异步子代理

   同步执行：
   - 主代理等待子代理完成
   - 适用于主代理需要子代理结果来继续的场景
   - 实现简单，但长任务会阻塞对话

   异步执行：
   - 主代理启动后台任务后继续执行
   - 适用于独立任务，用户无需等待
   - 实现较复杂，但用户体验更好

2. Checkpointing 模式

   继承模式（默认）：
   - 子代理每次调用从空白状态开始
   - 支持 interrupts，安全并行执行
   - 适用于大多数子代理场景

   持续对话模式：
   - 子代理维护自己的对话历史
   - 跨调用持久化
   - 适用于需要专用记忆的代理

3. 状态可见性

   - 子代理在工具函数中调用时，LangGraph 无法静态发现
   - get_state(subgraphs=True) 不会返回子代理状态
   - 如需读取嵌套状态，使用节点函数调用子代理（第 19 课）
"""
