"""
第十四课：LangGraph 实战
=======================
模块：4.4
目标：通过实战项目掌握 LangGraph 的高级应用

【示例顺序说明】
1. 示例 1：自定义 SQL Agent（⭐ 基础篇）- 先掌握 Agent + 工具基础
2. 示例 2：复杂工作流编排（⭐⭐ 进阶篇）- 学习条件分支和状态传递
3. 示例 3：错误处理与容错（⭐⭐⭐ 进阶篇）- 掌握错误处理和降级策略
4. 示例 4：基于 Milvus 的 RAG Agent（⭐⭐⭐⭐ 高级篇）- 学习向量数据库
5. 示例 5：RAG + Agent 综合应用（⭐⭐⭐⭐⭐ 综合篇）- 综合应用所有技术

知识点：
  - 自定义 SQL Agent
  - 复杂工作流编排
  - 错误处理与容错
  - 自定义 RAG Agent
  - 生产级实现模式

"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
import os

# 加载环境变量（从 .env 文件）
load_dotenv()

# 初始化 Langfuse 回调处理器（用于追踪和监控）
langfuse_handler = CallbackHandler()


# ============================================================================
# 工具函数：初始化嵌入模型（4 种方法）
# ============================================================================


def init_embedding_model(method: str = "dashscope"):
    """
    初始化嵌入模型

    参数:
        method: 初始化方法，可选值：
            - "dashscope": 阿里云 DashScope API（推荐，国内访问快）
            - "openai": OpenAI 官方 API
            - "init_embeddings": LangChain 通用 init_embeddings 函数
            - "ollama": 本地 Ollama 服务（免费，离线）

    返回:
        嵌入模型实例

    使用示例:
        embedding = init_embedding_model("dashscope")
    """
    if method == "dashscope":
        # 方法 1：阿里云 DashScope（推荐）
        from langchain_community.embeddings import DashScopeEmbeddings

        return DashScopeEmbeddings(
            model="text-embedding-v2",
            dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY"),
        )

    elif method == "openai":
        # 方法 2：OpenAI 官方 API
        from langchain_openai import OpenAIEmbeddings

        return   OpenAIEmbeddings(
        model="text-embedding-v4",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=os.environ.get("DASHSCOPE_API_KEY"),
        check_embedding_ctx_length=False,
    )

    elif method == "init_embeddings":
        # 方法 3：LangChain 通用 init_embeddings 函数（兼容多提供商）
        from langchain.embeddings import init_embeddings

        return init_embeddings(
            model="text-embedding-v4",
            provider="openai",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=os.environ.get("DASHSCOPE_API_KEY"),
            check_embedding_ctx_length=False,
        )

    # elif method == "ollama":
    #     # 方法 4：本地 Ollama 服务（免费，离线）
    #     from langchain_ollama import OllamaEmbeddings

    #     return OllamaEmbeddings(
    #         model="nomic-embed-text",
    #         base_url="http://localhost:11434",
    #     )

    else:
        raise ValueError(f"不支持的嵌入模型初始化方法：{method}")


# ============================================================================
# 示例 1：自定义 SQL Agent（⭐ 基础篇）
# ============================================================================


def example_1():
    """
    示例 1：自定义 SQL Agent

    难度：⭐ 基础篇
    目标：构建能执行 SQL 查询的数据分析 Agent
    知识点：
      - SQL 执行工具
      - 表结构查询
      - 安全限制（只读查询）
    """
    print("\n===== 示例 1：自定义 SQL Agent =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    import json

    # 模拟数据库表结构
    database_schema = {
        "users": {
            "columns": {
                "user_id": "INT PRIMARY KEY",
                "name": "VARCHAR(50)",
                "email": "VARCHAR(100)",
                "city": "VARCHAR(50)",
                "level": "VARCHAR(20)",
            },
            "data": [
                {"user_id": 1, "name": "张三", "email": "zhangsan@example.com", "city": "北京", "level": "VIP"},
                {"user_id": 2, "name": "李四", "email": "lisi@example.com", "city": "上海", "level": "普通会员"},
                {"user_id": 3, "name": "王五", "email": "wangwu@example.com", "city": "深圳", "level": "黄金会员"},
            ],
        },
        "orders": {
            "columns": {
                "order_id": "INT PRIMARY KEY",
                "user_id": "INT",
                "product": "VARCHAR(100)",
                "amount": "DECIMAL(10,2)",
                "order_date": "DATE",
                "status": "VARCHAR(20)",
            },
            "data": [
                {
                    "order_id": 1001,
                    "user_id": 1,
                    "product": "iPhone 15",
                    "amount": 7999,
                    "order_date": "2024-01-10",
                    "status": "已完成",
                },
                {
                    "order_id": 1002,
                    "user_id": 1,
                    "product": "AirPods Pro",
                    "amount": 1999,
                    "order_date": "2024-02-15",
                    "status": "已完成",
                },
                {
                    "order_id": 1003,
                    "user_id": 2,
                    "product": "iPad Air",
                    "amount": 4999,
                    "order_date": "2024-01-20",
                    "status": "已完成",
                },
            ],
        },
    }

    @tool
    def get_table_schema(table_name: str) -> str:
        """查询数据库表的结构信息。"""
        table = database_schema.get(table_name)
        if not table:
            return f"表 '{table_name}' 不存在。可用的表有：{', '.join(database_schema.keys())}"
        columns_info = "\n".join(f"  - {col}: {dtype}" for col, dtype in table["columns"].items())
        return f"表 '{table_name}' 的结构:\n{columns_info}"

    @tool
    def execute_sql_query(sql: str) -> str:
        """执行只读 SQL 查询（仅支持 SELECT）。"""
        sql_stripped = sql.strip().upper()
        if not sql_stripped.startswith("SELECT"):
            return "错误：仅允许执行 SELECT 查询。"

        sql_lower = sql.lower()
        from_idx = sql_lower.find("from ")
        if from_idx == -1:
            return "错误：SQL 语法错误，未找到表名"

        table_name = sql_lower[from_idx + 5 :].strip().split()[0].strip(";")
        table = database_schema.get(table_name)
        if not table:
            return f"错误：表 '{table_name}' 不存在"

        results = table["data"]
        if "where" in sql_lower:
            # 简化 WHERE 处理（演示用）
            pass

        if "count(" in sql_lower:
            return json.dumps({"count": len(results)}, ensure_ascii=False)

        return json.dumps(results, ensure_ascii=False, indent=2)

    @tool
    def list_tables() -> str:
        """列出数据库中所有的表。"""
        return f"数据库中的表：{', '.join(database_schema.keys())}"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.2)

    # 创建 SQL Agent
    sql_agent = create_agent(
        model=model,
        tools=[list_tables, get_table_schema, execute_sql_query],
        checkpointer=InMemorySaver(),
        system_prompt="""你是一个数据库查询助手。
工作流程：
1. 先用 list_tables 查看有哪些表
2. 用 get_table_schema 了解表结构
3. 用 execute_sql_query 执行查询（只允许 SELECT）""",
    )

    # 测试
    print("\n--- 测试：查询 orders 表数据 ---")
    config = {"configurable": {"thread_id": "sql-session-001"}, "callbacks": [langfuse_handler]}

    result = sql_agent.invoke(
        {"messages": [("user", "orders 表有哪些数据？帮我查询所有记录")]},
        config=config,
    )
    print(f"用户：orders 表有哪些数据？")
    print(f"AI: {result['messages'][-1].content}")


# ============================================================================
# 示例 2：复杂工作流编排（⭐⭐ 进阶篇）
# ============================================================================


def example_2():
    """
    示例 2：复杂工作流编排

    难度：⭐⭐ 进阶篇
    目标：使用 LangGraph 编排多步骤的复杂工作流
    知识点：
      - 多节点工作流
      - 条件分支
      - 状态传递
    """
    print("\n===== 示例 2：复杂工作流编排 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool

    @tool
    def classify_query(query: str) -> str:
        """对用户查询进行分类。"""
        query_lower = query.lower()
        if any(kw in query_lower for kw in ["怎么", "如何", "配置", "安装", "代码", "报错"]):
            return "technical"
        elif any(kw in query_lower for kw in ["价格", "购买", "优惠", "推荐", "比较"]):
            return "product"
        elif any(kw in query_lower for kw in ["退货", "退款", "维修", "投诉", "订单"]):
            return "support"
        return "general"

    @tool
    def get_technical_answer(query: str) -> str:
        """获取技术问题的答案。"""
        tech_db = {
            "安装": "安装步骤：1) 下载安装包；2) 运行安装程序；3) 完成配置；4) 验证安装。",
            "配置": "配置指南：请参考官方文档的配置章节。",
            "报错": "错误排查：1) 查看日志；2) 检查配置；3) 确认依赖版本。",
        }
        for keyword, answer in tech_db.items():
            if keyword in query:
                return answer
        return "暂未找到相关技术解答。"

    @tool
    def get_product_info(query: str) -> str:
        """获取产品信息。"""
        product_db = {
            "基础版": {"name": "基础版", "price": 99, "features": ["核心功能", "基础支持"]},
            "专业版": {"name": "专业版", "price": 299, "features": ["全部功能", "优先支持"]},
            "企业版": {"name": "企业版", "price": 999, "features": ["定制功能", "专属支持"]},
        }
        results = []
        for name, info in product_db.items():
            if name in query or "版" in query:
                results.append(f"{info['name']}: ¥{info['price']}/月，功能：{', '.join(info['features'])}")
        return "\n\n".join(results) if results else "未找到相关产品。"

    @tool
    def create_support_ticket(query: str, priority: str = "medium") -> str:
        """创建售后工单。"""
        import random

        ticket_id = f"TK-{random.randint(10000, 99999)}"
        eta_map = {"low": "48 小时", "medium": "24 小时", "high": "4 小时"}
        return f"工单已创建！编号：{ticket_id}，预计处理时间：{eta_map.get(priority, '24 小时')}"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建工作流 Agent
    workflow_agent = create_agent(
        model=model,
        tools=[classify_query, get_technical_answer, get_product_info, create_support_ticket],
        checkpointer=InMemorySaver(),
        system_prompt="""你是一个智能客服路由系统。
工作流程：
1. 使用 classify_query 对用户查询进行分类
2. 根据分类结果选择对应工具：
   - technical -> get_technical_answer
   - product -> get_product_info
   - support -> create_support_ticket""",
    )

    # 测试
    print("\n--- 测试：产品咨询 ---")
    config = {"configurable": {"thread_id": "workflow-session-001"}, "callbacks": [langfuse_handler]}

    result = workflow_agent.invoke(
        {"messages": [("user", "专业版有什么功能？价格多少？")]},
        config=config,
    )
    print(f"用户：专业版有什么功能？价格多少？")
    print(f"AI: {result['messages'][-1].content}")


# ============================================================================
# 示例 3：错误处理与容错（⭐⭐⭐ 进阶篇）
# ============================================================================


def example_3():
    """
    示例 3：错误处理与容错

    难度：⭐⭐⭐ 进阶篇
    目标：掌握 LangGraph 中的错误处理最佳实践
    知识点：
      - 工具内部错误处理
      - Agent 级别错误恢复
      - 降级策略
    """
    print("\n===== 示例 3：错误处理与容错 =====")

    from langchain.agents import create_agent
    from langchain.tools import tool
    import random

    @tool
    def fetch_external_api(endpoint: str) -> str:
        """调用外部 API 获取数据（可能失败）。"""
        api_responses = {
            "weather": {"city": "北京", "temperature": 25, "condition": "晴朗"},
            "news": {"headlines": ["AI 技术突破", "科技新闻摘要"]},
            "stock": {"symbol": "AAPL", "price": 178.5, "change": "+1.2%"},
        }
        r = random.random()
        print(r)
        if r < 0.3:
            return f"外部 API 暂时不可用。Endpoint: {endpoint}"
        data = api_responses.get(endpoint)
        if not data:
            return f"未找到端点 '{endpoint}' 的数据。"
        import json

        return json.dumps(data, ensure_ascii=False, indent=2)

    @tool
    def fallback_cache(endpoint: str) -> str:
        """从本地缓存获取数据（降级方案）。"""
        cache_db = {
            "weather": {"city": "北京", "temperature": 24, "condition": "多云（缓存）"},
            "news": {"headlines": ["昨日新闻摘要"]},
            "stock": {"symbol": "AAPL", "price": 177.8, "change": "+0.8%（缓存）"},
        }
        data = cache_db.get(endpoint)
        if data:
            import json

            return f"[来自缓存] {json.dumps(data, ensure_ascii=False, indent=2)}"
        return f"缓存中无 '{endpoint}' 数据"

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建带错误处理的 Agent
    error_handling_agent = create_agent(
        model=model,
        tools=[fetch_external_api, fallback_cache],
        checkpointer=InMemorySaver(),
        system_prompt="""你是一个具备容错能力的数据助手。
错误处理策略：
1. 先尝试调用外部 API
2. 如果 API 失败，自动切换到缓存
请按照这个策略帮助用户获取数据。""",
    )

    # 测试
    print("\n--- 测试：获取天气数据 ---")
    config = {"configurable": {"thread_id": "error-session-001"}, "callbacks": [langfuse_handler]}

    result = error_handling_agent.invoke(
        {"messages": [("user", "帮我获取天气数据")]},
        config=config,
    )
    print(f"用户：帮我获取天气数据")
    print(f"AI: {result['messages'][-1].content}")


# ============================================================================
# 示例 4：基于 Milvus 的 RAG Agent（⭐⭐⭐⭐ 高级篇）
# ============================================================================


def example_4():
    """
        示例 4：基于 Milvus 的生产级 RAG Agent

        难度：⭐⭐⭐⭐ 高级篇
        目标：掌握向量存储的基本使用
        知识点：
          - Milvus 向量数据库连接
          - 文档存储（add_documents）
          - 相似度搜索（similarity_search）

    ================================================================================
    【版本兼容性说明】
    ================================================================================

    推荐版本组合：
        langchain-milvus: 0.2.2
        pymilvus: 2.5.x (>=2.5.7, <2.6)

    安装命令：
        pip install "langchain-milvus==0.2.2" "pymilvus>=2.5.7,<2.6"

    原因：
        langchain-milvus 0.3.x 要求 pymilvus>=2.6.0，但 pymilvus 2.6 引入了新的
        MilvusClient API，与旧的 Collection ORM API 连接管理方式不兼容，导致
        langchain-milvus 内部调用时出现 "should create connection first" 错误。

        降级到 pymilvus 2.5.x 可避免此问题，无需额外 workaround 代码。

    不推荐组合：
        langchain-milvus: 0.3.3 + pymilvus: 2.6.x
        原因：需要在每次创建 Milvus 实例前手动注册连接 alias，代码复杂

    ================================================================================
    RAG 生产级向量数据库选型对比（2026 年主流开源方案）
    ================================================================================

    ┌──────────────┬─────────────┬──────────────┬─────────────┬─────────────┬─────────────┬─────────────┐
    │   数据库     │   GitHub    │   性能       │   可扩展性   │   成本      │   部署方式   │   适用场景   │
    │              │   Stars     │              │              │             │             │             │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ Milvus       │ 28k+        │ ⭐⭐⭐⭐⭐      │ ⭐⭐⭐⭐⭐     │ 低          │ 自托管/云   │ 大规模生产   │
    │ (Zilliz)     │             │ 毫秒级检索    │ 分布式架构   │             │             │ 企业级       │
    │              │             │              │ 十亿级向量   │             │             │             │
    │ 特点：       │ 专为向量设计、支持多种索引（IVF/HNSW）、云原生架构、最活跃的开源社区          │
    │ 优势：       │ 高性能、可扩展到十亿级向量、Zilliz Cloud 托管选项、完善的企业支持            │
    │ 劣势：       │ 自托管运维成本高、架构复杂、学习曲线陡峭                                    │
    │ GitHub:      │ https://github.com/milvus-io/milvus                                        │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ Qdrant       │ 9k+         │ ⭐⭐⭐⭐       │ ⭐⭐⭐⭐      │ 低          │ 自托管/云   │ 开发者友好   │
    │              │             │ 毫秒级检索    │ 集群部署     │             │             │ 快速迭代     │
    │ 特点：       │ Rust 编写、性能优秀、支持 Payload 过滤、gRPC/REST API、内存效率高            │
    │ 优势：       │ 部署简单、过滤查询性能强、本地优先、开发者体验好                            │
    │ 劣势：       │ 生态相对较新、社区规模小于 Milvus                                         │
    │ GitHub:      │ https://github.com/qdrant/qdrant                                           │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ Weaviate     │ 11k+        │ ⭐⭐⭐⭐       │ ⭐⭐⭐⭐      │ 低/中       │ 自托管/云   │ 中大型项目   │
    │              │             │ 亚秒级检索    │ 水平扩展     │             │             │ 需要定制     │
    │ 特点：       │ 支持混合检索（向量 + 关键词）、GraphQL 查询、多模态支持、内置模块扩展         │
    │ 优势：       │ 灵活部署、混合检索能力强、多模态支持、模块化架构                            │
    │ 劣势：       │ 运维复杂度高于全托管方案、资源消耗较大                                      │
    │ GitHub:      │ https://github.com/weaviate/weaviate                                       │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ pgvector     │ 12k+        │ ⭐⭐⭐         │ ⭐⭐⭐       │ 低          │ PostgreSQL│ 已有 PG 架构  │
    │ (PG 扩展)     │             │ 秒级检索      │ 依赖 PG      │             │ 扩展        │ 中小规模     │
    │              │             │ (HNSW 优化)   │              │             │             │             │
    │ 特点：       │ PostgreSQL 扩展、SQL 兼容、ACID 事务、零额外组件                             │
    │ 优势：       │ 利用现有 PG 设施、支持混合查询（向量 + 关系型）、运维简单                     │
    │ 劣势：       │ 大规模性能瓶颈、索引构建慢、不适合超大规模向量检索                          │
    │ GitHub:      │ https://github.com/pgvector/pgvector                                       │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ Redis Stack  │ 20k+        │ ⭐⭐⭐⭐       │ ⭐⭐⭐⭐      │ 低/中       │ 自托管/云   │ 缓存 + 向量   │
    │ (向量模块)    │             │ 毫秒级检索    │ 集群部署     │             │             │ 实时场景     │
    │ 特点：       │ 内存数据库、向量搜索模块、支持多种相似度度量、成熟生态                       │
    │ 优势：       │ 超低延迟、可作缓存层、一体两用（缓存 + 向量）                                │
    │ 劣势：       │ 内存成本高、大数据集不经济、持久化能力弱于专用数据库                        │
    │ GitHub:      │ https://github.com/redis/redis                                             │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ Elasticsearch│ 70k+        │ ⭐⭐⭐         │ ⭐⭐⭐⭐⭐     │ 中/高       │ 自托管/云   │ 搜索 + 向量   │
    │ (向量插件)    │             │ 秒级检索      │ 成熟分布式   │             │             │ 已有 ES 架构  │
    │              │             │ (kNN 近似)    │              │             │             │             │
    │ 特点：       │ 全文搜索引擎、向量检索扩展、成熟生态、强大聚合能力                          │
    │ 优势：       │ 混合检索（关键词 + 向量）、已有 ES 设施复用、生态完善                       │
    │ 劣势：       │ 向量检索性能不如专用方案、资源消耗大、配置复杂                              │
    │ GitHub:      │ https://github.com/elastic/elasticsearch                                   │
    ├──────────────┼─────────────┼──────────────┼─────────────┼─────────────┼─────────────┼─────────────┤
    │ Chroma       │ 15k+        │ ⭐⭐          │ ⭐⭐        │ 低          │ 自托管      │ 原型/小项目  │
    │              │             │ 适合小规模   │ 有限         │             │             │ 学习演示     │
    │ 特点：       │ Python 优先、极简 API、内嵌模式、LangChain 深度集成                         │
    │ 优势：       │ 上手简单、适合本地开发、API 友好                                           │
    │ 劣势：       │ 生产环境不成熟、扩展性有限、社区活跃度下降                                  │
    │ 建议：       │ ❌ 不推荐用于生产环境                                                      │
    │ GitHub:      │ https://github.com/chroma-core/chroma                                      │
    └──────────────┴─────────────┴──────────────┴─────────────┴─────────────┴─────────────┴─────────────┘

    【选型建议】

    🏢 中大型企业/大规模生产:
       → Milvus（28k+ stars，十亿级向量，最成熟开源方案）

    ⚡ 高性能 + 开发者体验:
       → Qdrant（9k+ stars，Rust 编写，过滤查询性能强）

    🔍 混合检索需求（向量 + 关键词）:
       → Weaviate（11k+ stars，GraphQL，多模态支持）

    💾 已有 PostgreSQL 架构:
       → pgvector（12k+ stars，零额外组件）
       → 适合向量量 < 100 万的场景

    ⚡ 实时性要求高/缓存场景:
       → Redis Stack（20k+ stars，毫秒级响应）

    🔧 搜索驱动应用:
       → Elasticsearch（70k+ stars，全文 + 向量混合检索）

    ⚠️ 避免用于生产:
       → Chroma（15k+ stars，仅适合原型/学习）
       → FAISS（Facebook 开源，需自行封装，无持久化）

    【性能对比参考】（100 万向量，768 维度）
    - Milvus:        P99 < 30ms
    - Qdrant:        P99 < 50ms
    - Weaviate:      P99 < 100ms
    - pgvector:      P99 < 200ms (HNSW)
    - Redis Stack:   P99 < 20ms
    - Elasticsearch: P99 < 150ms
    - Chroma:        P99 > 500ms (不推荐大规模)

    【GitHub Stars 数据截至 2026 年 4 月】
    """
    print("\n===== 示例 4：基于 Milvus 的生产级 RAG Agent（基础演示）=====")

    from langchain_milvus import Milvus
    from langchain.agents import create_agent
    from langchain.tools import tool
    from langchain_core.documents import Document

    # 1. 初始化嵌入模型（4 种方法任选其一）
    embedding_model = init_embedding_model(method="dashscope")
    print("✅ 嵌入模型初始化成功")

    # 2. 初始化 Milvus 向量存储
    try:
        vector_store = Milvus(
            embedding_function=embedding_model,
            connection_args={"uri": "http://localhost:19530"},
            collection_name="test_langchain",
            drop_old=True,
            auto_id=True,
        )
        print("✅ Milvus 向量存储初始化成功")

        # 3. 添加测试数据（固定内容，不切割）
        test_docs = [
            Document(
                page_content="LangChain 是构建 LLM 应用的框架，提供 Agent、工具集成、记忆管理等组件。",
                metadata={"source": "langchain"},
            ),
            Document(
                page_content="RAG 是检索增强生成技术，流程：检索文档 -> 生成回答，可减少幻觉。",
                metadata={"source": "rag"},
            ),
            Document(
                page_content="Milvus 是开源向量数据库，支持十亿级向量检索，P99 延迟<30ms。",
                metadata={"source": "milvus"},
            ),
        ]
        vector_store.add_documents(test_docs)
        print(f"✅ 已添加 {len(test_docs)} 条文档")

        # 4. 测试相似度搜索（基础用法）
        results = vector_store.similarity_search("RAG", k=2)
        print(f"✅ 搜索 'RAG'，找到 {len(results)} 个结果:")
        for i, doc in enumerate(results):
            print(f"  {i+1}. {doc.page_content[:40]}...")

        # 5. 清理
        # vector_store.drop()
        # print("✅ 测试完成，已清理")

    except Exception as e:
        print(f"❌ 连接失败：{e}")
        return

    # 6. 创建 RAG Agent（使用模拟知识库）
    knowledge_base_docs = [
        Document(
            page_content="LangChain 是一个用于构建大语言模型应用的开源框架。它提供了 Agent 架构、工具集成、记忆管理等核心组件。",
            metadata={
                "title": "LangChain 框架介绍",
                "source": "https://python.langchain.com/docs/introduction",
                "doc_id": "langchain",
            },
        ),
        Document(
            page_content="RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术。工作流程：1) 用户提问 -> 2) 检索相关文档 -> 3) 将文档作为上下文 -> 4) 生成回答。",
            metadata={"title": "RAG 检索增强生成", "source": "https://python.langchain.com/docs/rag", "doc_id": "rag"},
        ),
        Document(
            page_content="Agent 是结合 LLM 和工具的智能代理系统。核心能力：推理（Reasoning）和工具调用（Tool Calling）。",
            metadata={
                "title": "Agent 智能代理",
                "source": "https://langchain-ai.github.io/langgraph/",
                "doc_id": "agent",
            },
        ),
        Document(
            page_content="Tool 是 Agent 可以调用的函数，用于执行具体操作。定义方式：使用 @tool 装饰器，提供清晰的文档字符串。",
            metadata={"title": "Tool 工具定义", "source": "https://python.langchain.com/docs/tools", "doc_id": "tool"},
        ),
    ]

    # 模拟知识库
    knowledge_base = {
        doc.metadata["doc_id"]: {
            "title": doc.metadata["title"],
            "content": doc.page_content,
            "source": doc.metadata["source"],
        }
        for doc in knowledge_base_docs
    }

    @tool
    def search_knowledge_base(query: str, top_k: int = 2) -> str:
        """在知识库中检索相关文档。"""
        # 简单关键词匹配（演示用）
        query_lower = query.lower()
        results = []
        for doc_id, doc in knowledge_base.items():
            content_match = any(
                keyword in doc["content"].lower() for keyword in query_lower.split() if len(keyword) > 1
            )
            if content_match:
                results.append(doc)
        results = results[:top_k]
        if not results:
            return "未在知识库中找到相关内容。"
        return "\n\n".join([f"【{r['title']}】\n{r['content']}" for r in results])

    # 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 创建 RAG Agent
    rag_agent = create_agent(
        model=model,
        tools=[search_knowledge_base],
        checkpointer=InMemorySaver(),
        system_prompt="""你是一个基于知识库的智能助手。
1. 先使用 search_knowledge_base 检索相关文档
2. 基于检索到的内容回答用户问题
3. 如果知识库中没有相关内容，如实告知用户""",
    )

    # 测试
    print("\n--- 测试：知识库问答 ---")
    config = {"configurable": {"thread_id": "rag-session-001"}, "callbacks": [langfuse_handler]}

    result = rag_agent.invoke(
        {"messages": [("user", "什么是 RAG？它的工作流程是什么？")]},
        config=config,
    )
    print(f"用户：什么是 RAG？它的工作流程是什么？")
    print(f"AI: {result['messages'][-1].content}")


# ============================================================================
# 示例 5：RAG + Agent 综合应用（⭐⭐⭐⭐⭐ 综合篇）
# ============================================================================


def example_5():
    """
    示例 5：RAG + Agent 综合应用

    难度：⭐⭐⭐⭐⭐ 综合篇
    目标：掌握生产级 RAG 系统与 Agent 的结合应用
    知识点：
      - 文本切割策略（RecursiveCharacterTextSplitter）
      - 重叠 chunk 保持上下文连续性
      - 向量检索工具封装
      - Agent 使用 RAG 工具回答问题
      - 引用溯源
    """
    print("\n===== 示例 5：RAG + Agent 综合应用 =====")

    from langchain_milvus import Milvus
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain.agents import create_agent
    from langchain.tools import tool

    # =====================================================================
    # 阶段 1：构建知识库（文本切割 + 向量存储）
    # =====================================================================
    print("\n--- 阶段 1：构建知识库 ---")

    # 1. 初始化嵌入模型
    embedding_model = init_embedding_model(method="dashscope")
    print("✅ 嵌入模型初始化成功")

    try:
        # 2. 初始化 Milvus 向量存储
        vector_store = Milvus(
            embedding_function=embedding_model,
            connection_args={"uri": "http://localhost:19530"},
            collection_name="rag_agent_kb",
            drop_old=False,
            auto_id=True,
        )
        print("✅ Milvus 向量存储初始化成功")

        # 3. 准备知识库文档（模拟企业知识库）
        kb_articles = [
            {
                "title": "LangChain 框架介绍",
                "content": """LangChain 是一个用于构建大语言模型应用的开源框架。
它提供了 Agent 架构、工具集成、记忆管理等核心组件。
开发者可以使用 LangChain 快速构建对话机器人、数据分析工具等应用。
LangChain 支持多种模型提供商，包括 OpenAI、Anthropic、Google 等。
主要模块：Model I/O、Chains、Agents、Memory、Indexes。""",
            },
            {
                "title": "RAG 检索增强生成",
                "content": """RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术。
工作流程：1) 用户提问 -> 2) 检索相关文档 -> 3) 将文档作为上下文 -> 4) 生成回答。
优势：可以减少模型幻觉，提供基于事实的回答，支持引用溯源。
应用场景：知识库问答、客服系统、文档分析等。
关键组件：向量数据库、嵌入模型、检索器、生成模型。""",
            },
            {
                "title": "Agent 智能代理",
                "content": """Agent 是结合 LLM 和工具的智能代理系统。
核心能力：推理（Reasoning）和工具调用（Tool Calling）。
工作流程：接收用户输入 -> 决定使用哪些工具 -> 执行工具 -> 生成回复。
LangGraph 提供了可视化的 Agent 编排能力，支持复杂工作流。
常见 Agent 类型：Zero-shot ReAct、Plan-and-Solve、Multi-Agent。""",
            },
            {
                "title": "Milvus 向量数据库",
                "content": """Milvus 是开源向量数据库，专为 RAG 应用设计。
支持多种索引（IVF、HNSW），可实现十亿级向量的毫秒级检索。
部署方式：自托管（Docker/K8s）或 Zilliz Cloud 托管服务。
GitHub Stars: 28k+，是最活跃的开源向量数据库项目。
相似度度量：COSINE、L2、IP。""",
            },
            {
                "title": "文本切割最佳实践",
                "content": """文本切割是 RAG 系统中的关键步骤。
切割策略直接影响检索质量：chunk 太大会包含噪声，太小会丢失上下文。
推荐做法：使用重叠 chunk（overlap），保持语义连续性。
常用工具：RecursiveCharacterTextSplitter、CharacterTextSplitter。
推荐配置：chunk_size=200-500, chunk_overlap=10%-20%。""",
            },
        ]

        # =====================================================================
        # 4. 文本切割 + 添加元数据
        # =====================================================================
        print("\n--- 文本切割与入库 ---")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=150,
            chunk_overlap=30,
            separators=["\n", ".", ".", " ", ""],
        )

        # ---------------------------------------------------------------------
        # 【文本切割方法对比】
        # ---------------------------------------------------------------------
        # split_text vs split_documents 的区别:
        #
        # 方法               输入类型          返回类型          元数据处理
        # -----------------------------------------------------------------
        # split_text        str              List[str]        不支持元数据
        # split_documents   List[Document]   List[Document]   自动保留元数据
        # -----------------------------------------------------------------
        #
        # split_text 用法（当前使用）:
        #   chunks = text_splitter.split_text(text)
        #   docs = [Document(page_content=c, metadata={...}) for c in chunks]
        #   适用场景：纯文本切割，需要自定义元数据
        #
        # split_documents 用法:
        #   docs = [Document(page_content=text, metadata={...})]
        #   split_docs = text_splitter.split_documents(docs)
        #   适用场景：已有 Document，需要保留原文档元数据
        #   特点：每个 chunk 自动继承原文档的 metadata
        # ---------------------------------------------------------------------

        # 当前使用 split_text + 手动添加元数据（更灵活）
        all_docs = []
        for article in kb_articles:
            chunks = text_splitter.split_text(article["content"])
            for i, chunk in enumerate(chunks):
                all_docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source_title": article["title"],
                            "chunk_id": i,
                        },
                    )
                )

        print(f"知识库文章数：{len(kb_articles)}")
        print(f"切割后 chunk 总数：{len(all_docs)}")

        # 5. 添加到向量存储
        vector_store.add_documents(all_docs)
        print(f"✅ 已添加 {len(all_docs)} 个 chunk 到向量库")

        # =====================================================================
        # 阶段 2：封装 RAG 检索工具
        # =====================================================================
        print("\n--- 阶段 2：封装 RAG 检索工具 ---")

        # ---------------------------------------------------------------------
        # 【向量检索方法对比】
        # ---------------------------------------------------------------------
        # 方法                      返回类型                  特点
        # -----------------------------------------------------------------
        # similarity_search         List[Document]           基础搜索，只返回文档
        # similarity_search_with_score  List[Tuple[Document, float]]  带相似度分数
        # similarity_search_by_vector   List[Document]           用向量搜索（非文本）
        # max_marginal_relevance_search List[Document]       MMR 去重搜索
        # -----------------------------------------------------------------
        #
        # similarity_search (最常用):
        #   results = vector_store.similarity_search(query, k=3)
        #   适用场景：简单检索，不需要分数过滤
        #
        # similarity_search_with_score (当前使用):
        #   results = vector_store.similarity_search_with_score(query, k=3)
        #   返回：[(doc1, 0.15), (doc2, 0.25), ...]
        #   分数说明：COSINE 距离，越低越相关（0=完全相同）
        #   适用场景：需要阈值过滤、排序、相关性展示
        #
        # similarity_search_by_vector:
        #   results = vector_store.similarity_search_by_vector(embedding, k=3)
        #   适用场景：已有预计算向量，避免重复 embedding
        #
        # max_marginal_relevance_search (MMR):
        #   results = vector_store.max_marginal_relevance_search(query, k=3)
        #   适用场景：需要结果多样性，避免返回相似 chunk
        # ---------------------------------------------------------------------

        @tool
        def search_knowledge_base(query: str, top_k: int = 3) -> str:
            """
            在知识库中检索相关文档。

            参数:
                query: 查询关键词
                top_k: 返回最相关的文档数量，默认 3 条

            返回:
                检索到的文档内容及来源
            """
            # 使用 similarity_search_with_score 获取带分数的结果
            # 分数可用于阈值过滤或相关性展示
            results = vector_store.similarity_search_with_score(query, k=top_k)

            if not results:
                return "未在知识库中找到相关内容。"

            # 格式化输出（包含来源）
            output_parts = []
            for doc, score in results:
                source = doc.metadata.get("source_title", "未知")
                print(f"【{source}】(相似度：{1-score:.2%})\n" f"{doc.page_content}")
                output_parts.append(f"【{source}】(相似度：{1-score:.2%})\n" f"{doc.page_content}")

            return "\n\n---\n\n".join(output_parts)

        print("✅ RAG 检索工具创建成功")

        # =====================================================================
        # 阶段 3：创建 RAG Agent
        # =====================================================================
        print("\n--- 阶段 3：创建 RAG Agent ---")

        # 初始化模型
        model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

        # 创建 Agent（使用 InMemorySaver 保存状态）
        rag_agent = create_agent(
            model=model,
            tools=[search_knowledge_base],
            checkpointer=InMemorySaver(),  # 使用 InMemorySaver（最新）
            system_prompt="""你是一个基于知识库的智能助手。

回答问题的流程：
1. 先使用 search_knowledge_base 检索相关文档
2. 基于检索到的内容回答用户问题
3. 如果知识库中没有相关内容，如实告知用户

注意：
- 回答时应引用知识库中的信息来源
- 不要编造知识库中没有的信息""",
        )

        print("✅ RAG Agent 创建成功")

        # =====================================================================
        # 阶段 4：测试 RAG Agent
        # =====================================================================
        print("\n--- 阶段 4：测试 RAG Agent ---")

        config = {"configurable": {"thread_id": "rag-agent-session-001"}, "callbacks": [langfuse_handler]}

        # 测试 1：知识库中有内容的问题
        print("\n【测试 1】RAG 相关的问题")
        result1 = rag_agent.invoke(
            {"messages": [("user", "什么是 RAG？它的工作流程是什么？")]},
            config=config,
        )
        print(f"用户：什么是 RAG？它的工作流程是什么？")
        print(f"AI: {result1['messages'][-1].content}")

        # 测试 2：Agent 相关的问题
        print("\n【测试 2】Agent 相关的问题")
        result2 = rag_agent.invoke(
            {"messages": [("user", "Agent 的核心能力是什么？")]},
            config=config,
        )
        print(f"用户：Agent 的核心能力是什么？")
        print(f"AI: {result2['messages'][-1].content}")

        # 测试 3：知识库外的问题（测试是否如实回答）
        print("\n【测试 3】知识库外的问题")
        result3 = rag_agent.invoke(
            {"messages": [("user", "量子计算的原理是什么？")]},
            config=config,
        )
        print(f"用户：量子计算的原理是什么？")
        print(f"AI: {result3['messages'][-1].content}")

        # 清理
        # vector_store.drop()
        # print("\n✅ RAG + Agent 演示完成，已清理")

    except Exception as e:
        print(f"❌ 失败：{e}")
        return


# ============================================================================
# 主函数
# ============================================================================


def main(example_number: int):
    """运行指定的示例"""
    print("=" * 60)
    print("第十四课：LangGraph 实战")
    print("=" * 60)

    # 示例映射：用户传入的编号 -> 实际函数
    # 顺序调整为：先学 Agent 基础，最后学 Milvus 向量数据库
    examples = {
        1: example_1,  # 示例 1：SQL Agent（基础篇）
        2: example_2,  # 示例 2：工作流编排（进阶篇）
        3: example_3,  # 示例 3：错误处理（进阶篇）
        4: example_4,  # 示例 4：Milvus RAG（高级篇）
        5: example_5,  # 示例 5：RAG + Agent 综合（综合篇）
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在，请选择 1-5")


if __name__ == "__main__":
    # 修改这里的数字来运行不同的示例（1-5）
    # 建议从示例 1 开始，按顺序学习
    main(5)
