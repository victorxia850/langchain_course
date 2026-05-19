"""
Langfuse 可观测性与部署生产
==========================
第二十六课：可观测性集成、测试策略、评估系统与生产部署
模块：7.1 & 7.2 & 7.4
短标题：Langfuse 可观测性与部署生产
目标：掌握 Langfuse 代码集成、UI 分析、测试策略、评估系统与生产部署
知识点：
  - Langfuse CallbackHandler 注入与自动追踪
  - UI 侧 Trace/Span/Token 分析
  - 单元测试与集成测试模式
  - LLM-as-Judge 评估与轨迹匹配
  - 评估结果回传 Langfuse
  - 部署策略与模式（本地/云端/混合）
  - 扩展与优化技巧
  - 生产环境配置
  - 安全最佳实践
  - LangSmith vs LangFuse：监控工具选择
"""

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os
import asyncio

load_dotenv()

model = init_chat_model("glm-5", model_provider="openai", temperature=0.3)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LangSmith 与 LangFuse 快速对比
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# print("\n【核心定位】")
# print("  LangSmith：LangChain 官方全平台（追踪 + 评估 + 提示词 + 部署）")
# print("  LangFuse：开源 LLM 可观测性平台（追踪 + 基础监控）")

# print("\n【功能覆盖】")
# print("  ┌─────────────────┬───────────┬───────────┐")
# print("  │ 功能            │ LangSmith │ LangFuse  │")
# print("  ├─────────────────┼───────────┼───────────┤")
# print("  │ Trace 追踪      │     ✓     │     ✓     │")
# print("  │ 调用链可视化    │     ✓     │     ✓     │")
# print("  │ 基础监控        │     ✓     │     ✓     │")
# print("  │ 评估系统        │     ✓     │     ✗     │ ← 关键差异")
# print("  │ 提示词管理      │     ✓     │     ✗     │ ← 关键差异")
# print("  │ Agent 部署      │     ✓     │     ✗     │ ← 关键差异")
# print("  │ 成本追踪        │     ✓     │     ✗     │")
# print("  │ 开源自部署      │     ✗     │     ✓     │ ← 关键差异")
# print("  │ 数据完全可控    │     ✗     │     ✓     │ ← 关键差异")
# print("  └─────────────────┴───────────┴───────────┘")

# print("\n【选择指南】")
# print("  选 LangSmith 如果：")
# print("    ✓ 深度使用 LangChain/LangGraph")
# print("    ✓ 需要完整的评估和实验管理")
# print("    ✓ 需要提示词管理和版本控制")
# print("    ✓ 需要 Agent 部署和人机协同")
# print("    ✓ 团队小，不想运维基础设施")
# print("\n  选 LangFuse 如果：")
# print("    ✓ 只需要基础追踪和监控")
# print("    ✓ 重视数据隐私，需要自部署")
# print("    ✓ 使用多框架（不绑定 LangChain）")
# print("    ✓ 大规模生产，需要控制成本")
# print("    ✓ 有运维团队维护基础设施")


# print("\n  两者结合（推荐）：")
# print("    → 开发阶段：LangSmith（评估 + 提示词调优）")
# print("    → 生产阶段：LangFuse（长期监控 + 低成本）")


def example_1():
    """
    示例 1：Langfuse 代码集成与基础追踪

    目标：掌握 CallbackHandler 注入与自动追踪机制
    知识点：
      - 环境变量配置（LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST）
      - CallbackHandler 初始化与注入
      - 自动追踪（Tracing）与 Span 生成
      - UI 侧操作说明（注释讲解）
    """
    print("\n===== 示例 1：Langfuse 集成与基础追踪 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 环境变量配置（.env 文件）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LANGFUSE_PUBLIC_KEY=pk-lf-xxx
    # LANGFUSE_SECRET_KEY=sk-lf-xxx
    # LANGFUSE_HOST=https://cloud.langfuse.com  # 或自建地址
    # 注意：初始化 CallbackHandler 前必须确保环境变量已加载

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. CallbackHandler 初始化
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # from langfuse.langchain import CallbackHandler
    # langfuse_handler = CallbackHandler()
    # 说明：Handler 会自动读取环境变量，建立与 Langfuse 的连接

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. 注入 Agent 调用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # config = {"callbacks": [langfuse_handler]}
    # response = await agent.ainvoke({"messages": [...]}, config=config)
    # 说明：所有 LLM 调用、工具调用、节点执行都会自动记录为 Span

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. UI 侧操作指南（注释讲解）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # [Trace 查看]
    #   - 进入 Langfuse UI → Traces 面板
    #   - 按 session_id、user_id、name 过滤请求
    #   - 点击 Trace 查看完整调用链
    #
    # [Span 展开]
    #   - 时间线视图显示每个 Span 的起止时间
    #   - 展开 LLM Span 查看 prompt、completion、token 用量
    #   - 展开 Tool Span 查看输入参数与返回结果
    #
    # [Token 与成本]
    #   - UI 顶部显示总输入/输出 token
    #   - 支持按模型自动计算成本（需配置价格表）
    #   - 可导出 CSV 用于财务对账
    #
    # [Prompt 版本管理]
    #   - Templates 面板管理提示词模板
    #   - 每次调用自动关联 Prompt 版本
    #   - 支持在线对比不同版本的输出差异

    async def run_tracing_example():
        """演示 Langfuse 追踪注入"""
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        agent = create_agent(model=model, tools=[])

        config = {"callbacks": [handler]}
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "用一句话解释可观测性"}]},
            config=config,
        )
        # 调用后自动在 Langfuse UI 生成 Trace
        print(f"✅ 追踪已上报，响应：{response['messages'][-1].content}")

    asyncio.run(run_tracing_example())


def example_2():
    """
    示例 2：测试策略（单元测试 / 集成测试 / Mock）

    目标：掌握 Agent 测试的三种核心模式
    知识点：
      - 单元测试：节点/工具/路由逻辑隔离测试
      - 集成测试：端到端流程与多 Agent 协作
      - Mock 外部依赖：避免测试依赖真实 API
    """
    print("\n===== 示例 2：测试策略 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 单元测试（Unit Tests）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：验证单个组件逻辑，不依赖外部服务
    # 适用场景：工具函数、路由判断、状态转换
    #
    # 示例结构：
    # def test_calculator_tool():
    #     result = calculator_tool.invoke("2 + 2")
    #     assert result == "4"
    #
    # def test_router_logic():
    #     state = {"query": "退款", "history": []}
    #     next_node = route_query(state)
    #     assert next_node == "billing_agent"

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. 集成测试（Integration Tests）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：验证完整工作流，允许调用真实 LLM 或本地服务
    # 适用场景：端到端流程、多 Agent 协作、工具链调用
    #
    # 示例结构：
    # async def test_full_rag_pipeline():
    #     agent = create_rag_agent()
    #     result = await agent.ainvoke({"messages": [{"role": "user", "content": "文档中关于X的定义"}]})
    #     assert "定义" in result["messages"][-1].content
    #     assert len(result["messages"]) > 2  # 确保经历了检索+生成

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. Mock 外部依赖
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：隔离不可控因素（网络、API 限流、成本）
    # 适用场景：测试异常分支、模拟超时、验证重试逻辑
    #
    # 常用 Mock 方式：
    # from unittest.mock import patch, AsyncMock
    #
    # # Mock LLM 响应
    # with patch("langchain.chat_models.ChatOpenAI.invoke", return_value=fake_response):
    #     result = agent.invoke(input_data)
    #
    # # Mock 工具调用失败
    # with patch("my_tools.search_api", side_effect=ConnectionError):
    #     result = agent.invoke(input_data)
    #     assert result["status"] == "fallback_triggered"
    #
    # # Mock 异步工具
    # async def mock_tool(*args, **kwargs):
    #     return {"data": "mocked", "source": "test"}
    # with patch("my_tools.async_fetch", new=mock_tool):
    #     ...

    print("💡 测试策略核心原则：")
    print("  1. 单元测试覆盖边界条件与异常路径")
    print("  2. 集成测试验证真实工作流（建议限流运行）")
    print("  3. Mock 用于隔离外部依赖，确保测试确定性")
    print("  4. 所有测试应支持 CI/CD 自动化执行")


def example_3():
    """
    示例 3：评估系统（轨迹匹配 / LLM-as-Judge / 结果回传）

    目标：掌握 Agent 输出的自动化评估方法
    知识点：
      - 轨迹匹配评估（严格/无序/子集）
      - LLM-as-Judge 评估脚本编写
      - 评估分数结构化回传 Langfuse
    """
    print("\n===== 示例 3：评估系统 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 轨迹匹配评估（Trajectory Matching）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：验证 Agent 执行路径是否符合预期
    # 适用场景：工具调用顺序、节点跳转逻辑
    #
    # 匹配模式：
    # - 严格匹配：工具调用顺序必须完全一致
    #   expected: ["search", "filter", "summarize"]
    #   actual:   ["search", "filter", "summarize"] → ✅
    #
    # - 无序匹配：工具集合相同即可，忽略顺序
    #   expected: ["search", "summarize"]
    #   actual:   ["summarize", "search"] → ✅
    #
    # - 子集匹配：实际调用包含预期工具即可
    #   expected: ["search"]
    #   actual:   ["search", "translate", "summarize"] → ✅

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. LLM-as-Judge 评估
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：用 LLM 评估输出质量（准确性、相关性、安全性）
    # 核心结构：
    #   - 评估 Prompt：定义评分标准与输出格式
    #   - 输入：原始问题 + Agent 响应 + 参考答案（可选）
    #   - 输出：JSON 格式分数与理由
    #
    # 示例评估 Prompt：
    # """
    # 你是一个 AI 输出质量评估器。请根据以下标准评分（1-5）：
    # 1. 准确性：回答是否事实正确
    # 2. 相关性：是否直接回答问题
    # 3. 完整性：是否覆盖所有子问题
    # 输出格式：{"accuracy": 4, "relevance": 5, "completeness": 3, "reason": "..."}
    # """

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. 评估结果回传 Langfuse
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：将评估分数关联到对应 Trace，便于 UI 分析
    # 方法：使用 langfuse 客户端的 score 接口
    #
    # from langfuse import Langfuse
    # langfuse_client = Langfuse()
    #
    # # 在回调中获取 trace_id
    # trace_id = handler.get_trace_id()
    #
    # # 上传评估分数
    # langfuse_client.score(
    #     trace_id=trace_id,
    #     name="accuracy",
    #     value=4,
    #     comment="事实准确，但缺少引用来源"
    # )
    #
    # UI 效果：
    # - Trace 详情页显示自定义评分
    # - 支持按评分过滤 Trace
    # - 可生成评分分布图表与趋势分析

    async def run_eval_example():
        """演示 LLM-as-Judge 评估流程"""
        from langchain.chat_models import init_chat_model
        from langchain_core.prompts import ChatPromptTemplate
        import json
        from langfuse.langchain import CallbackHandler

        config = {"callbacks": [CallbackHandler()]}

        judge_model = init_chat_model("glm-5", model_provider="openai", temperature=0.0)

        eval_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "你是一个严格的 AI 输出评估器。仅输出 JSON，不要解释。"),
                (
                    "human",
                    """
问题：{question}
回答：{answer}
请评估准确性(1-5)和相关性(1-5)，输出格式：{{\"accuracy\": N, \"relevance\": N, \"reason\": \"简短理由\"}}
            """,
                ),
            ]
        )

        eval_chain = eval_prompt | judge_model
        result = await eval_chain.ainvoke(
            {
                "question": "解释 LangGraph 的状态图是什么？",
                "answer": "LangGraph 的状态图是一种有向图，节点表示处理步骤，边表示控制流，状态在节点间传递。",
            },
            config=config,
        )

        try:
            score_data = json.loads(result.content)
            print(f"📊 评估结果：{score_data}")
        except json.JSONDecodeError:
            print(f"⚠️ 评估输出非 JSON：{result.content}")

    asyncio.run(run_eval_example())


def example_4():
    """
    示例 4：综合实战 - Agent + Langfuse + 评估流水线

    目标：将追踪、测试、评估整合为完整可观测工作流
    知识点：
      - Agent 创建与 Langfuse 注入
      - 自动化测试触发
      - 评估分数回传与 UI 关联
      - 完整工作流编排
    """
    print("\n===== 示例 4：综合实战 - 可观测工作流 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 完整工作流架构
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 开发阶段
    #    - 编写 Agent 逻辑与工具
    #    - 注入 CallbackHandler
    #    - 本地运行查看 Trace
    #
    # 2. 测试阶段
    #    - 运行单元测试覆盖边界
    #    - 运行集成测试验证流程
    #    - Mock 异常路径验证容错
    #
    # 3. 评估阶段
    #    - 批量请求生成 Trace
    #    - LLM-as-Judge 自动评分
    #    - 分数回传 Langfuse
    #    - UI 分析评分分布与瓶颈
    #
    # 4. 生产阶段
    #    - 持续追踪所有请求
    #    - 设置阈值告警（延迟/成本/错误率）
    #    - 定期导出评估报告

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 代码实现模板
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # from langfuse.langchain import CallbackHandler
    # from langfuse import Langfuse
    #
    # # 1. 初始化
    # handler = CallbackHandler()
    # lf_client = Langfuse()
    # agent = create_agent(model=model, tools=[...])
    #
    # # 2. 运行与追踪
    # config = {"callbacks": [handler]}
    # response = await agent.ainvoke(input_data, config=config)
    # trace_id = handler.get_trace_id()
    #
    # # 3. 自动评估
    # score = run_judge_eval(input_data, response)
    # lf_client.score(trace_id=trace_id, name="quality", value=score)
    #
    # # 4. UI 分析
    # # 登录 Langfuse → 查看 Trace → 过滤低分请求 → 优化 Prompt/工具

    print("✅ 可观测工作流核心闭环：")
    print("  代码注入 → 自动追踪 → 批量评估 → 分数回传 → UI 分析 → 迭代优化")
    print("💡 建议：将评估流水线接入 CI/CD，每次 PR 自动运行并生成对比报告")


# ═══════════════════════════════════════════════════════════
# 以下来自 lesson26_deployment.py - 部署与生产环境实践
# ═══════════════════════════════════════════════════════════


def example_5():
    """
    示例 5：部署策略

    目标：了解不同的 Agent 部署模式与策略
    知识点：
      - 本地部署
      - 云端部署
      - 混合部署
      - 部署模式对比
      - 灰度发布
    """
    print("\n===== 示例 5：部署策略 =====")

    # ---- 部署策略模拟器 ----
    class DeploymentStrategySimulator:
        """模拟不同部署策略的特点与成本。"""

        def __init__(self):
            self.strategies = {
                "local": {
                    "name": "本地部署",
                    "description": "在自有服务器上运行 Agent",
                    "pros": ["数据完全可控", "无网络延迟", "成本可预测", "自定义程度高"],
                    "cons": ["需要运维团队", "硬件成本高", "扩展性有限", "需要自行备份"],
                    "cost_model": "固定成本 + 运维人力",
                    "suitable_for": "数据敏感型应用、内部工具",
                    "setup_complexity": 4,  # 1-5
                    "scalability": 2,
                    "data_security": 5,
                },
                "cloud": {
                    "name": "云端部署",
                    "description": "使用云服务商（AWS/GCP/阿里云）部署",
                    "pros": ["弹性扩展", "无需运维", "全球可用", "内置监控"],
                    "cons": ["数据在第三方", "成本波动", "网络依赖", "供应商锁定"],
                    "cost_model": "按使用量付费",
                    "suitable_for": "面向公众的应用、快速迭代产品",
                    "setup_complexity": 2,
                    "scalability": 5,
                    "data_security": 3,
                },
                "hybrid": {
                    "name": "混合部署",
                    "description": "敏感数据本地处理，其他功能云端运行",
                    "pros": ["兼顾安全与扩展", "灵活配置", "风险分散", "最优性价比"],
                    "cons": ["架构复杂", "需要协调", "调试困难", "运维挑战"],
                    "cost_model": "混合模式",
                    "suitable_for": "企业级应用、合规要求高的场景",
                    "setup_complexity": 5,
                    "scalability": 4,
                    "data_security": 4,
                },
                "serverless": {
                    "name": "无服务器部署",
                    "description": "使用 Serverless 函数运行 Agent 逻辑",
                    "pros": ["零运维", "自动扩展", "按调用付费", "快速部署"],
                    "cons": ["冷启动延迟", "执行时间限制", "调试困难", "供应商锁定"],
                    "cost_model": "按调用次数和时长付费",
                    "suitable_for": "事件驱动场景、间歇性负载",
                    "setup_complexity": 2,
                    "scalability": 5,
                    "data_security": 3,
                },
            }

        def compare_strategies(self) -> str:
            """对比所有部署策略。"""
            result = "部署策略对比:\n"
            result += "=" * 80 + "\n"
            result += f"{'策略':<12} {'设置难度':<10} {'扩展性':<10} {'安全性':<10} {'适用场景'}\n"
            result += "-" * 80 + "\n"
            for key, strat in self.strategies.items():
                bars = lambda n: "█" * n + "░" * (5 - n)
                result += (
                    f"{strat['name']:<10} "
                    f"{bars(strat['setup_complexity'])}({strat['setup_complexity']})  "
                    f"{bars(strat['scalability'])}({strat['scalability']})  "
                    f"{bars(strat['data_security'])}({strat['data_security']})  "
                    f"{strat['suitable_for']}\n"
                )
            return result

        def get_recommendation(self, requirements: dict) -> str:
            """根据需求推荐部署策略。"""
            scores = {}
            for key, strat in self.strategies.items():
                score = 0
                if requirements.get("high_security"):
                    score += strat["data_security"] * 2
                if requirements.get("high_scalability"):
                    score += strat["scalability"] * 2
                if requirements.get("low_complexity"):
                    score += (6 - strat["setup_complexity"]) * 1.5
                if requirements.get("cost_predictable"):
                    if "固定" in strat["cost_model"]:
                        score += 3
                scores[key] = score

            best = max(scores, key=scores.get)
            strat = self.strategies[best]
            return (
                f"推荐部署策略: {strat['name']}\n"
                f"{'='*40}\n"
                f"说明: {strat['description']}\n"
                f"成本模式: {strat['cost_model']}\n"
                f"适用场景: {strat['suitable_for']}\n\n"
                f"优势:\n"
                + "\n".join(f"  + {p}" for p in strat["pros"])
                + f"\n劣势:\n"
                + "\n".join(f"  - {c}" for c in strat["cons"])
            )

    simulator = DeploymentStrategySimulator()

    print(simulator.compare_strategies())

    # 根据不同场景推荐
    scenarios = [
        {
            "name": "企业内部 HR 助手",
            "requirements": {
                "high_security": True,
                "cost_predictable": True,
                "high_scalability": False,
                "low_complexity": False,
            },
        },
        {
            "name": "面向公众的客服 Agent",
            "requirements": {
                "high_scalability": True,
                "low_complexity": True,
                "high_security": False,
                "cost_predictable": False,
            },
        },
        {
            "name": "金融数据分析平台",
            "requirements": {
                "high_security": True,
                "high_scalability": True,
                "cost_predictable": True,
                "low_complexity": False,
            },
        },
    ]

    for scenario in scenarios:
        print(f"\n场景: {scenario['name']}")
        print(simulator.get_recommendation(scenario["requirements"]))

    # ---- 灰度发布模拟 ----
    print("\n--- 灰度发布流程 ---")

    class CanaryReleaseSimulator:
        """模拟灰度发布过程。"""

        def __init__(self):
            self.phases = [
                {"name": "内部测试", "traffic_percent": 1, "duration": "1 天"},
                {"name": "1% 用户", "traffic_percent": 1, "duration": "2 天"},
                {"name": "10% 用户", "traffic_percent": 10, "duration": "3 天"},
                {"name": "50% 用户", "traffic_percent": 50, "duration": "2 天"},
                {"name": "全量发布", "traffic_percent": 100, "duration": "-"},
            ]
            self.current_phase = 0
            self.error_rates = [0.01, 0.012, 0.015, 0.011, 0.01]  # 模拟错误率

        def advance_phase(self) -> str:
            """推进到下一阶段。"""
            if self.current_phase >= len(self.phases) - 1:
                return "已全量发布，无需推进"

            self.current_phase += 1
            phase = self.phases[self.current_phase]
            error_rate = self.error_rates[self.current_phase]

            # 检查是否可以推进（错误率是否可接受）
            if error_rate > 0.05:  # 5% 错误率阈值
                return f"[回滚] 错误率 {error_rate:.1%} 超过阈值，回滚到上一阶段"

            return (
                f"推进到: {phase['name']}\n"
                f"  流量比例: {phase['traffic_percent']}%\n"
                f"  预计持续: {phase['duration']}\n"
                f"  当前错误率: {error_rate:.1%}\n"
                f"  状态: ✓ 健康，可继续推进"
            )

        def get_status(self) -> str:
            """获取当前灰度状态。"""
            phase = self.phases[self.current_phase]
            result = "灰度发布状态:\n"
            for i, p in enumerate(self.phases):
                status = "● 当前" if i == self.current_phase else ("○ 已完成" if i < self.current_phase else "○ 待执行")
                result += f"  {status} - {p['name']} ({p['traffic_percent']}%)\n"
            return result

    canary = CanaryReleaseSimulator()
    print(canary.get_status())

    for i in range(4):
        print(f"\n推进 {i + 1}:")
        print(canary.advance_phase())
        print(canary.get_status())


def example_6():
    """
    示例 6：LangFuse 安装与配置指南

    目标：掌握 LangFuse 的两种部署方式
    知识点：
      - 云服务配置
      - 自部署配置
      - LangChain 集成
      - 验证安装
    """
    print("\n===== 示例 6：LangFuse 安装与配置 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangFuse 安装与配置指南
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # LangFuse 提供两种使用方式：
    #   1. 云服务（快速开始，无需运维）
    #   2. 自部署（数据完全可控，适合企业）
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 方式一：使用 LangFuse 云服务（推荐快速开始）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # 步骤 1：注册账号
    #   访问 https://cloud.langfuse.com 注册账号
    #
    # 步骤 2：创建项目并获取 API 密钥
    #   - 登录控制台 → Settings → API Keys
    #   - 创建新的 API Key，会生成两个密钥：
    #     LANGFUSE_PUBLIC_KEY：公开密钥（前端使用）
    #     LANGFUSE_SECRET_KEY：私密钥（后端使用）
    #
    # 步骤 3：安装 Python SDK
    #   pip install langfuse
    #
    # 步骤 4：配置环境变量
    #   # 在 .env 文件中添加：
    #   LANGFUSE_PUBLIC_KEY=pk-lf-xxxxxxxxxxxxxxxx
    #   LANGFUSE_SECRET_KEY=sk-lf-xxxxxxxxxxxxxxxx
    #   LANGFUSE_HOST=https://cloud.langfuse.com  # 云服务地址
    #
    # 步骤 5：在代码中使用
    #   from langfuse import Langfuse
    #
    #   # 自动读取环境变量
    #   langfuse = Langfuse()
    #
    #   # 或者手动配置
    #   langfuse = Langfuse(
    #       public_key="pk-lf-...",
    #       secret_key="sk-lf-...",
    #       host="https://cloud.langfuse.com"
    #   )
    #
    # 步骤 6：与 LangChain 集成
    #   from langfuse.callback import CallbackHandler
    #
    #   # 创建回调处理器
    #   langfuse_handler = CallbackHandler()
    #
    #   # 在 invoke 时使用
    #   result = agent.invoke(
    #       {"input": "你好"},
    #       config={"callbacks": [langfuse_handler]}
    #   )
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 方式二：自部署 LangFuse（适合企业/数据敏感场景）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # 系统要求：
    #   - Docker & Docker Compose
    #   - 最低配置：2 CPU / 4GB RAM
    #   - 推荐配置：4 CPU / 8GB RAM
    #
    # 步骤 1：克隆仓库
    #   git clone https://github.com/langfuse/langfuse.git
    #   cd langfuse
    #
    # 步骤 2：启动服务
    #   # 使用 Docker Compose（包含 PostgreSQL、ClickHouse）
    #   docker compose up -d
    #
    #   # 或者使用 Kubernetes（生产环境推荐）
    #   kubectl apply -f k8s/
    #
    # 步骤 3：访问控制台
    #   默认地址：http://localhost:3000
    #   默认账号：admin@langfuse.com / password
    #
    # 步骤 4：创建项目并获取 API 密钥
    #   - 登录控制台 → Settings → API Keys
    #   - 创建新的 API Key
    #
    # 步骤 5：配置环境变量
    #   # 在 .env 文件中添加：
    #   LANGFUSE_PUBLIC_KEY=pk-lf-xxxxxxxxxxxxxxxx
    #   LANGFUSE_SECRET_KEY=sk-lf-xxxxxxxxxxxxxxxx
    #   LANGFUSE_HOST=http://localhost:3000  # 自部署地址
    #
    # 步骤 6：数据持久化
    #   # Docker Compose 会自动创建数据卷
    #   # 生产环境建议配置外部数据库：
    #   DATABASE_URL=postgresql://user:pass@db-host:5432/langfuse
    #   CLICKHOUSE_URL=http://clickhouse-host:8123
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangChain 集成示例代码
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # from langchain_openai import ChatOpenAI
    # from langfuse.callback import CallbackHandler
    #
    # # 1. 创建 LangFuse 回调处理器
    # langfuse_handler = CallbackHandler(
    #     secret_key="sk-lf-...",
    #     public_key="pk-lf-...",
    #     host="https://cloud.langfuse.com"
    # )
    #
    # # 2. 初始化模型
    # llm = ChatOpenAI(model="gpt-4", temperature=0)
    #
    # # 3. 调用时传入回调
    # response = llm.invoke(
    #     "你好，请介绍一下你自己",
    #     config={"callbacks": [langfuse_handler]}
    # )
    #
    # # 4. 在 LangFuse 控制台查看 Trace
    # #    访问 http://localhost:3000 或 https://cloud.langfuse.com
    # #    可以看到：
    # #    - 完整的调用链
    # #    - 输入/输出内容
    # #    - 耗时统计
    # #    - Token 使用量
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 验证安装是否成功
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #

    try:
        from langfuse import Langfuse

        langfuse_client = Langfuse()

        # 测试追踪（使用正确的 API）
        with langfuse_client.start_as_current_observation(
            name="test-trace", as_type="span", input="测试输入", output="测试输出"
        ) as span:
            trace_id = span.trace_id

        # 在控制台查看是否出现该 Trace
        print(f"\n✓ LangFuse 连接成功！")
        print(f"Trace ID: {trace_id}")
        print("请访问 LangFuse 控制台查看追踪数据")
    except ImportError:
        print("\n⚠ LangFuse 未安装，请运行：pip install langfuse")
    except Exception as e:
        print(f"\n⚠ LangFuse 连接失败：{e}")
        print("请检查环境变量配置：LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST")


def example_7():
    """
    示例 7：LangFuse 用户反馈收集

    目标：掌握如何记录用户反馈（评分）
    知识点：
      - 创建 Trace
      - 记录评分 (Score)
      - 添加注释

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    LangFuse Score（评分）详解
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    在 LangFuse 中，Score 的核心含义是：对某一次 AI 回复（Trace）或某个步骤（Span）
    的质量进行量化评估。你可以把它理解为电商里的"用户评价"或"星级评分"。

    【Score 包含的核心要素】
    1. name (维度/名称)：
       - 描述评分的指标，如 'user_feedback'（用户反馈）、'toxicity'（毒性检测）、'latency'（延迟）
    2. value (数值)：
       - 具体的评分值，如 1.0（好评/满分）、0.0（差评/零分）、5（5星）、0.85（准确率）
    3. comment (备注/理由)：
       - 评分的理由或备注信息，如 "回答非常准确"、"包含敏感词"、"耗时太长"

    【Score 的三种主要来源】
    1. 用户反馈 (User Feedback)：
       - 用户在聊天界面点击"点赞（👍）"或"点踩（👎）"
       - 代码中通常表现为 value=1.0 (好评) 或 value=0.0 (差评)
    2. 自动化评估 (LLM-as-a-Judge)：
       - 使用更强的模型（如 GPT-4）给另一个模型的输出打分
       - 用于监控模型质量、对比 Prompt 版本效果
    3. 系统指标 (System Metrics)：
       - 记录非质量类的数值指标，如耗时 (Latency)、成本 (Cost)、Token 数
       - 用于性能监控和成本分析

    【Score 的用途】
    - 看大盘趋势：最近一周的用户满意度（点赞率）是上升还是下降？
    - 找坏案例 (Bad Cases)：快速筛选出所有 value=0.0 的 Trace，分析原因
    - 对比实验：修改 Prompt 后，新版本的平均分是否比旧版本高？
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """
    print("\n===== 示例 7：LangFuse 用户反馈收集 =====")

    try:
        from langfuse import Langfuse

        client = Langfuse()

        # 1. 先创建一个 Trace
        with client.start_as_current_observation(
            name="chat_response",
            as_type="span",
            input="你好，请介绍一下你自己",
            output="你好！我是一个 AI 助手，很高兴为你服务。",
        ) as span:
            trace_id = span.trace_id
            print(f"✓ 对话 Trace 已创建 (ID: {trace_id[:8]}...)")

        # 2. 模拟用户给出好评
        client.create_score(
            trace_id=trace_id,
            name="user_feedback",  # 评分维度：用户反馈
            value=0.9,  # 评分值：1.0 表示好评/满意，0.0 表示差评/不满意
            comment="回答准确，谢谢打分0.9！",  # 评分理由/备注
        )
        print(f"✓ 用户好评已记录")

        # 3. 模拟记录另一个 Trace 的差评
        with client.start_as_current_observation(
            name="chat_response_2", as_type="span", input="帮我写一段代码", output="抱歉，我无法完成该请求。"
        ) as span2:
            trace_id2 = span2.trace_id

        client.create_score(
            trace_id=trace_id2,
            name="user_feedback",  # 评分维度
            value=0.2,  # 评分值：0.0 表示差评
            comment="回答不完整，希望改进分数0.2",  # 评分理由
        )
        print(f"✓ 用户差评已记录")

    except Exception as e:
        print(f"⚠ 示例 7 执行失败：{e}")


def example_8():
    """
    示例 8：LangChain 集成演示

    目标：掌握 Langfuse 与 LangChain 的集成方式
    知识点：
      - 手动追踪 (Manual Tracing)
      - 嵌套 Span 管理
      - 兼容 LangGraph 规范
    """
    print("\n===== 示例 8：LangChain 集成演示 =====")

    try:
        from langfuse import Langfuse

        client = Langfuse()

        # 方式 1：手动创建 Trace 和 Span（推荐，兼容所有框架）
        # 模拟一个 LangChain 链式调用
        with client.start_as_current_observation(
            name="langchain_chain_execution",
            as_type="chain",
            input={"query": "你好，请介绍一下你自己"},  # 使用字典传参，符合 LangGraph 规范
        ) as chain_span:
            print("✓ 主 Chain Trace 已创建")

            # 模拟 LLM 调用步骤
            with client.start_as_current_observation(
                name="llm_step",
                as_type="generation",
                input={"prompt": "你好，请介绍一下你自己"},
                output={"completion": "你好！我是一个 AI 助手，很高兴为你服务。"},
            ) as llm_span:
                print("  - LLM 调用 Span 已记录")

            # 模拟工具调用步骤
            with client.start_as_current_observation(
                name="tool_step",
                as_type="tool",
                input={"tool_name": "search", "query": "AI助手"},
                output={"result": "找到相关文档 3 篇"},
            ) as tool_span:
                print("  - 工具调用 Span 已记录")

            # 更新主 Span 的输出
            chain_span.update(output={"final_response": "根据搜索结果，我是一个 AI 助手..."})
            print("✓ Chain 执行完成，输出已更新")

        # 方式 2：使用 observe 装饰器（注意：仅适用于普通函数）
        print("\n--- 装饰器方式示例 (仅供参考) ---")

        # 推荐用法：仅用于普通函数，不用于 LangGraph 节点
        # LangGraph 节点必须返回 dict，否则报 INVALID_GRAPH_NODE_RETURN_VALUE
        from langfuse import observe

        @observe()
        def my_simple_function(query: str) -> dict:
            # 函数内部逻辑
            return {"answer": "AI 的回答"}

        # 调用
        result = my_simple_function("你好")

        print(f"✓ LangChain 集成配置完成{result}")
        print("✓ 所有调用将自动追踪到 LangFuse")

    except Exception as e:
        print(f"⚠ 示例 8 执行失败：{e}")


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十六课：Langfuse 可观测性与部署生产")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,
        6: example_6,
        7: example_7,
        8: example_8,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(example_id)
