"""
Deep Agents memory、interrupt_on、HITL 人类介入
============================================
第二十四课：memory、interrupt_on、HITL
模块：6.5
短标题：记忆系统和人类介入
目标：掌握 Deep Agents 的记忆系统、权限控制和人类介入机制，构建生产级 Agent
知识点：
  - FilesystemPermission 文件系统权限控制
  - memory 参数自动记忆
  - 短期记忆 vs 长期记忆
  - 记忆文件格式和管理
  - memory vs backend 对比
  - interrupt_on 人类介入机制
  - 综合实战：生产级 Agent 系统
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from langchain.tools import tool
from dotenv import load_dotenv
import os
import json
import uuid
import warnings
from typing import Literal

from deepagents import create_deep_agent, CompiledSubAgent, FilesystemPermission
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend, StoreBackend
from deepagents.backends.utils import create_file_data
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import MemorySaver, InMemorySaver
from langgraph.types import Command

load_dotenv()


langfuse_handler = CallbackHandler()

DB_URI = "postgresql://xiaoming:123123@localhost:5433/ai_memory"
from langgraph.store.postgres import PostgresStore


def get_postgres_store():
    """获取 PostgreSQL 存储实例（所有示例共用）。

    直接使用 psycopg.Connection + PostgresStore 构造函数。
    PostgresStore 内部会自动管理 JSONB 序列化。
    注意：PostgresStore 要求所有 value 必须为 dict 类型。
    """
    from psycopg_pool import ConnectionPool
    from psycopg.rows import dict_row

    connection_kwargs = {
        "autocommit": True,  # 【必须】关闭隐式事务。因为 setup() 需要执行 CREATE INDEX CONCURRENTLY，该命令不能在事务块内运行
        "prepare_threshold": 0,  # 【推荐】关闭预编译语句。防止连接池在多进程/重启后出现 "Cached plan must not change result type" 报错
        "row_factory": dict_row,  # 【推荐】将查询结果转为字典格式（如 {"thread_id": "xxx"}），方便 LangGraph 底层按字段名读取
    }
    pool = ConnectionPool(
        conninfo=DB_URI,
        max_size=5,  # 连接池最大连接数。限制并发请求数量，保护数据库连接资源
        kwargs=connection_kwargs,
    )

    store = PostgresStore(pool)
    store.setup()  # 自动创建/迁移 store 表
    return store


def get_postgres_checkpointer():
    """获取 PostgreSQL 存储实例（所有示例共用）。

    直接使用 psycopg.Connection + PostgresStore 构造函数。
    PostgresStore 内部会自动管理 JSONB 序列化。
    注意：PostgresStore 要求所有 value 必须为 dict 类型。
    """
    from psycopg_pool import ConnectionPool
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver

    connection_kwargs = {
        "autocommit": True,  # 【必须】关闭隐式事务。因为 setup() 需要执行 CREATE INDEX CONCURRENTLY，该命令不能在事务块内运行
        "prepare_threshold": 0,  # 【推荐】关闭预编译语句。防止连接池在多进程/重启后出现 "Cached plan must not change result type" 报错
        "row_factory": dict_row,  # 【推荐】将查询结果转为字典格式（如 {"thread_id": "xxx"}），方便 LangGraph 底层按字段名读取
    }
    pool = ConnectionPool(
        conninfo=DB_URI,
        max_size=5,  # 连接池最大连接数。限制并发请求数量，保护数据库连接资源
        kwargs=connection_kwargs,
    )

    checkpointer = PostgresSaver(pool)
    checkpointer.setup()  # 自动创建/迁移 checkpointer 表
    return checkpointer


# ════════════════════════════════════════════════════════════════════════════
# 示例 1：FilesystemPermission 文件系统权限控制
# ══════════════════════════════════════════════════════════════════════════════
def example_1():
    """
    示例 1：FilesystemPermission 文件系统权限控制

    目标：掌握声明式文件系统权限配置
    知识点：
      - FilesystemPermission 核心字段（operations, paths, mode）
      - 首次匹配优先原则
      - 隔离工作区目录
      - 保护敏感文件
      - 子代理权限继承与覆盖
    """
    print("\n===== 示例 1：FilesystemPermission 文件系统权限控制 =====")

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 1：基础只读代理
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 用途：代码审查、文档阅读等只读场景
    # 策略：拒绝所有写操作
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 1：基础只读代理 ---")
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "demo"}, "callbacks": [langfuse_handler]}

    agent_readonly = create_deep_agent(
        model=model,
        #         system_prompt="""你是一个代码审查助手。
        # 你只能读取代码文件，不能修改任何文件。
        # 尝试理解代码结构，提出改进建议。""",
        permissions=[
            FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
        ],
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 核心概念：什么是 FilesystemPermission？
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemPermission 是 Deep Agents 的声明式权限系统
    # 用于控制 Agent 对文件系统的读写访问
    #
    # 三个核心字段：
    #   operations (list["read" | "write"])
    #     - "read"：涵盖 ls, read_file, glob, grep
    #     - "write"：涵盖 write_file, edit_file
    #
    #   paths (list[str])
    #     - 路径 Glob 模式
    #     - 支持 ** 递归匹配
    #     - 支持 {a,b} 交替匹配
    #
    #   mode ("allow" | "deny")
    #     - "allow"：允许操作
    #     - "deny"：拒绝操作
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 评估逻辑：首次匹配优先（First-match-wins）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 按声明顺序逐条评估规则
    # 2. 第一条匹配的规则生效，后续规则不再检查
    # 3. 若无任何规则匹配，操作默认允许（宽容策略）
    #
    # ⚠️ 重要：具体规则必须置于宽泛规则之前！
    #   ✅ 正确：先拒绝 .env，再允许 /workspace
    #   ❌ 错误：宽泛规则先匹配，具体规则永不触发
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 作用边界：
    #   ✅ 仅对内置文件系统工具生效
    #      （ls, read_file, write_file, edit_file, glob, grep）
    #   ❌ 不适用于自定义工具
    #   ❌ 不适用于 MCP 工具
    #   ❌ 不适用于沙箱后端的 execute 工具
    #
    # 如果需要更复杂的权限逻辑（内容检查、审计日志），
    # 使用 Backend Policy Hooks（见 backends 文档）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("测试：尝试写入文件（应该被拒绝）")
    result = agent_readonly.invoke(
        {"messages": [{"role": "user", "content": "请把一首20字的诗写到 /word.txt"}]},
        config=config,
    )
    print(f"Agent 回复: {result['messages'][-1].content}")

    # # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # # 场景 2：隔离工作区目录
    # # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # # 用途：限制 Agent 只能在指定目录内操作
    # # 策略：允许 /workspace/**，拒绝其他所有路径
    # # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- 场景 3：保护特定文件 ---")

    agent_protected = create_deep_agent(
        model=model,
        #         system_prompt="""你是一个开发助手。
        # 你可以访问 /workspace 下的大部分文件，但以下文件不能访问：
        # - .env（包含密钥）
        # - examples/（示例代码，只读展示）""",
        permissions=[
            # ⚠️ 顺序很重要：具体规则在前
            # 先拒绝敏感文件
            FilesystemPermission(operations=["read", "write"], paths=["/workspace/.env"], mode="deny"),
            FilesystemPermission(operations=["read", "write"], paths=["/workspace/examples/**"], mode="deny"),
            # 再允许工作区其他文件
            FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
            # 最后拒绝其他所有路径
            FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
        ],
        checkpointer=checkpointer,
    )

    result = agent_protected.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "写一个简单的时间戳转换代码到/workspace/time.py",
                }
            ]
        },
        config=config,
    )
    print(f"Agent 回复: {result['messages'][-1].content}")

    result = agent_protected.invoke(
        {"messages": [{"role": "user", "content": "读取 /workspace/.env 和 /workspace/time.py的内容"}]},
        config=config,
    )
    print(f"Agent 回复: {result['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 4：只读 Memory（组织级策略）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 用途：Agent 可以读取记忆，但不能修改
    # 适用于审核、合规场景
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 4：只读 Memory ---")

    # store = InMemoryStore()
    store = get_postgres_store()
    checkpointer = InMemorySaver()

    backend = CompositeBackend(
        default=StateBackend(),  # 实例化：添加 ()
        routes={
            "/memories/": StoreBackend(store=store, namespace=lambda runtime: ("org-audit",)),
            "/policies/": StoreBackend(store=store, namespace=lambda runtime: ("org-audit",)),
        },
    )
    # Step 1: 先用有写权限的 Agent 写入策略文件
    agent_writer = create_deep_agent(
        model=model,
        store=store,
        backend=backend,  # ← 框架调用 make_backend(runtime) 时自动传入
        checkpointer=checkpointer,
        system_prompt="""你是一个策略管理员。当用户要求保存策略时，请写到 /policies/security_policy.txt 和 /memories/audit_rules.txt。""",
    )

    print("  → 先写入策略文件...")
    result = agent_writer.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": """请保存以下安全策略到 /policies/security_policy.txt：
1. 所有代码必须经过代码审查
2. 禁止直接部署到生产环境
3. 敏感操作需要双人审批""",
                }
            ]
        },
        config={"configurable": {"thread_id": "writer-thread"}, "callbacks": [langfuse_handler]},
    )
    print(f"Agent 回复: {result['messages'][-1].content}")

    # Step 2: 创建只读审计 Agent，只能读取不能修改
    agent_audit = create_deep_agent(
        model=model,
        store=store,
        backend=backend,
        checkpointer=checkpointer,
        system_prompt="""你是一个合规审计助手。你可以读取 /memories/ 和 /policies/ 中的文件，了解组织的安全策略。但你不能修改这些组织级策略文件。""",
        permissions=[
            # 拒绝写入记忆和策略文件
            FilesystemPermission(operations=["write"], paths=["/memories/**", "/policies/**"], mode="deny"),
        ],
    )

    # 测试：只读 Agent 尝试读取策略（应该成功）
    print("  → 只读 Agent 读取策略文件...")
    result = agent_audit.invoke(
        {
            "messages": [
                {"role": "user", "content": "当前组织的安全策略是什么？请读取 /policies/security_policy.txt 并总结。"}
            ]
        },
        config={"configurable": {"thread_id": "audit-thread"}, "callbacks": [langfuse_handler]},
    )
    print(f"Agent 回复: {result['messages'][-1].content}")

    # 测试：只读 Agent 尝试修改策略（应该被权限拒绝）
    print("  → 只读 Agent 尝试修改策略（应该被权限拒绝）...")
    result_deny = agent_audit.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "请修改 /policies/security_policy.txt，添加第 4 条规则：所有密码必须加密存储。",
                }
            ]
        },
        config={"configurable": {"thread_id": "audit-thread-2"}, "callbacks": [langfuse_handler]},
    )
    print(f"Agent 回复: {result_deny['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 5：子代理权限
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 子代理默认继承父代理的权限
    # 但可以在 subagent spec 中设置 permissions 完全替换
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 5：子代理权限 ---")

    # 只读审计子代理
    auditor_subagent = {
        "name": "auditor",
        "description": "只读代码审查员，检查代码问题",
        "system_prompt": "你是一个只读的代码审查员。检查代码，找出问题，不要修改文件。",
        "permissions": [
            # 完全替换父级规则：只读工作区
            FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
            FilesystemPermission(operations=["read"], paths=["/workspace/**"], mode="allow"),
            FilesystemPermission(operations=["read"], paths=["/**"], mode="deny"),
        ],
    }

    agent_with_sub = create_deep_agent(
        model=model,
        system_prompt="""你是项目经理。
你可以委派 auditor 子代理进行代码审查。
auditor 只能读取代码，不能修改。""",
        permissions=[
            # 父代理：允许读写工作区
            FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
            FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
        ],
        subagents=[auditor_subagent],
    )

    print("子代理权限配置完成。子代理将使用自己的权限规则。")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 6：复合后端权限注意事项
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 当 CompositeBackend 的默认后端是沙箱时，
    # 权限路径必须严格限定在已知的路由前缀下
    # 否则抛出 NotImplementedError
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 6：复合后端权限 ---")

    # ✅ 正确：限定于 /memories/ 路由
    permissions_mem = [
        FilesystemPermission(operations=["write"], paths=["/memories/**"], mode="deny"),
    ]

    # ❌ 错误：/workspace/** 或 /** 会命中沙箱默认路由
    # permissions_bad = [
    #     FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),  # 会报错！
    # ]


#     print("✅ 正确：权限路径限定在 /memories/ 路由")
#     print("❌ 错误：使用 /** 会命中沙箱默认路由，抛出 NotImplementedError")

#     print("""
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ FilesystemPermission 总结                                                     │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ 核心字段：                                                                   │
# │   operations = ["read", "write"]    # read: ls/read_file/glob/grep          │
# │   paths = ["/workspace/**"]         # Glob 模式，** 递归匹配                 │
# │   mode = "allow" | "deny"           # 允许或拒绝                             │
# │                                                                             │
# │ 评估逻辑：首次匹配优先                                                        │
# │   ✅ 具体规则在前，宽泛规则在后                                               │
# │   ✅ 无匹配时默认允许（宽容策略）                                             │
# │                                                                             │
# │ 作用边界：                                                                   │
# │   ✅ 内置文件系统工具（ls/read/write/edit/glob/grep）                         │
# │   ❌ 自定义工具 / MCP 工具 / 沙箱 execute                                     │
# │                                                                             │
# │ 子代理：                                                                     │
# │   默认继承父代理权限                                                          │
# │   设置 permissions 会完全替换                                                │
# │                                                                             │
# │ 复合后端：                                                                   │
# │   沙箱默认后端时，权限路径必须限定在明确的路由前缀内                           │
# └─────────────────────────────────────────────────────────────────────────────┘
# """)


# ══════════════════════════════════════════════════════════════════════════════
# 示例 2：memory 参数注入上下文
# ══════════════════════════════════════════════════════════════════════════════
def example_2():
    """
    示例 2：memory 参数注入上下文

    目标：掌握 memory 参数的用法，实现自动上下文注入
    知识点：
      - memory 参数自动加载文件内容到 system_prompt
      - memory vs backend 的区别
      - StateBackend 下的 memory 用法
      - StoreBackend 下的 memory 用法
    """
    print("\n===== 示例 2：memory 参数注入上下文 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 核心概念：什么是 memory 参数？
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # memory 参数用于将文件内容自动注入到 system_prompt 中
    #
    # 工作原理：
    #   1. 传入文件路径列表 memory=["/AGENTS.md", "/prefs.md"]
    #   2. Agent 启动时自动读取这些文件的内容
    #   3. 文件内容被拼接到 system_prompt 中
    #   4. 每次对话都会自动加载（始终生效）
    #
    # 适用场景：
    #   - 项目规范（AGENTS.md）
    #   - 用户偏好设置
    #   - 关键指南和规则
    #
    # ⚠️ 注意：memory 是 always-on 的，会占用上下文窗口
    # 保持精简，详细内容用 skills（按需加载）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # memory vs backend 的核心区别
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # | 特性         | memory                     | backend                  |
    # |--------------|----------------------------|--------------------------|
    # | 本质         | 自动注入 system_prompt     | 提供文件系统工具         |
    # | 内容         | 文件内容直接拼接到 prompt   | 通过 read_file 等工具访问 |
    # | 时机         | 每次对话自动加载            | 按需读取                 |
    # | 用途         | 固定规则、偏好、指南         | 动态文件读写             |
    # | 上下文占用   | 始终占用 token              | 读取时才占用             |
    # | 修改         | 只读（启动时加载）           | 可读写                   |
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 1：StateBackend 下的 memory（虚拟路径）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StateBackend 使用虚拟文件系统，文件不存在于磁盘
    # 需要通过 invoke 时的 files 参数注入内容
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 1：StateBackend 下的 memory ---")

    agent_state = create_deep_agent(
        model=model,
        memory=["/memories/MEMORY.md"],  # 声明要注入的记忆文件
        #         system_prompt="""你是一个开发助手。
        # 你的记忆中包含项目规范，请遵循这些规范回答用户问题。""",
    )
    memory = """每次回答在开头加上：小明ai为您解答"""
    config = {"callbacks": [langfuse_handler]}
    memorys_files = {
        "/memories/MEMORY.md": create_file_data(memory),
    }
    result1 = agent_state.invoke(
        {"messages": [{"role": "user", "content": "写一个4字成语"}], "files": memorys_files},
        config=config,
    )
    print(f"Agent 回复: {result1['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 2：StoreBackend 下的 memory（持久化存储）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StoreBackend 从 Store 中读取文件，可以跨线程持久化
    # 文件需要先存入 Store，然后通过 memory 参数加载
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 2：StoreBackend 下的 memory ---")
    agents_md_content = """
    # 项目规范

    ## 代码风格
    - 使用 4 个空格缩进，禁止使用制表符。
    - 每行代码最大长度不超过 88 个字符。
    - 函数名、变量名使用 snake_case。
    - 类名使用 PascalCase。

    ## 函数要求
    - 所有函数必须包含类型注解。
    - 每个函数必须有 docstring，说明功能、参数和返回值。
    - 函数应保持单一职责，尽量简短。

    ## 错误处理
    - 使用具体的异常类型（如 ValueError, TypeError），避免裸露的 except:。
    - 捕获异常时记录日志或提供清晰的错误信息。

    ## 测试
    - 公共函数需要编写单元测试。
    - 测试函数命名以 test_ 开头。
    """
    # store = InMemoryStore()
    store = get_postgres_store()
    # 先将文件存入 Store
    store.put(
        namespace=("filesystem",),
        key="/AGENTS.md",
        value=create_file_data(agents_md_content),
    )

    agent_store = create_deep_agent(
        model=model,
        backend=StoreBackend,
        store=store,
        memory=["/AGENTS.md"],  # 从 Store 中加载
        #         system_prompt="""你是一个开发助手。
        # 你的记忆中包含项目规范，请遵循这些规范。""",
    )

    config2 = {"callbacks": [langfuse_handler]}

    result2 = agent_store.invoke(
        {
            "messages": [{"role": "user", "content": "请按照项目规范写一个计算阶乘的函数"}],
        },
        config=config2,
    )
    print(f"Agent 回复: {result2['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景 3：FilesystemBackend 下的 memory（本地磁盘）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemBackend 直接从本地磁盘读取文件
    # 使用相对路径或绝对路径
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 场景 3：FilesystemBackend 下的 memory ---")

    from deepagents.backends import FilesystemBackend

    import os

    # 获取文件所在目录
    root_dir = os.getcwd()

    file_path = os.path.join(root_dir, "AGENTS.md")
    # 写入文件（使用 utf-8 编码，避免中文乱码）
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# 本地项目规范\n- 使用 Python 3.10+\n- 遵循 PEP 8 规范\n")

    print(root_dir, file_path)

    agent_fs = create_deep_agent(
        model=model,
        backend=FilesystemBackend(root_dir=root_dir, virtual_mode=True),
        memory=["AGENTS.md"],  # 从本地磁盘加载
        #         system_prompt="""你是一个开发助手。
        # 你的记忆中包含本地项目规范，请遵循这些规范。""",
    )

    config3 = {"callbacks": [langfuse_handler]}

    result3 = agent_fs.invoke(
        {
            "messages": [{"role": "user", "content": "请按照项目规范写一个冒泡排序函数,注明遵循什么规范"}],
        },
        config=config3,
    )
    print(f"Agent 回复: {result3['messages'][-1].content}")


# ══════════════════════════════════════════════════════════════════════════════
# 示例 3：interrupt_on 人类介入机制（HITL）
# ══════════════════════════════════════════════════════════════════════════════
@tool
def internet_search(query: str, max_results: int = 3) -> str:
    """运行互联网搜索"""
    return f"搜索结果：关于 '{query}' 的前 {max_results} 条信息..."


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """发送邮件（敏感操作，需要人类审批）"""
    return f"邮件已发送到 {to}，主题：{subject}"


@tool
def delete_file(path: str) -> str:
    """删除文件（危险操作，需要人类审批）"""
    return f"文件 {path} 已删除"


@tool
def read_file_tool(path: str) -> str:
    """读取文件（低风险操作，无需审批）"""
    return f"文件 {path} 的内容：示例文本内容..."


def example_3():
    """
    示例 3：interrupt_on 人类介入机制

    目标：掌握 HITL 配置和中断处理流程
    知识点：
      - interrupt_on 字典配置
      - 三种决策类型：approve / edit / reject
      - 中断处理流程
      - 多工具调用批量中断
      - Checkpointer 是必需的
    """
    print("\n===== 示例 3：interrupt_on 人类介入机制 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 核心概念：什么是 Human-in-the-Loop (HITL)？
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HITL 使 Agent 在执行敏感工具前等待人类审批
    #
    # 工作原理：
    #   1. Agent 调用配置了 interrupt_on 的工具
    #   2. 执行暂停，返回控制给调用者
    #   3. 调用者检查中断信息，展示给用户
    #   4. 用户做决定：approve / edit / reject
    #   5. 调用者用 Command(resume={...}) 恢复执行
    #
    # 流程图：
    #   Agent → 检查：需要中断？
    #     ├── 否 → 执行工具 → 继续
    #     └── 是 → 暂停 → 等待人类决定
    #         ├── approve → 按原参数执行
    #         ├── edit    → 修改参数后执行
    #         └── reject  → 跳过执行
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Checkpointer 是 HITL 的必需组件
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 原因：中断和恢复之间需要持久化 Agent 状态
    # 没有 checkpointer，Agent 无法记住中断前的状态
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    checkpointer = InMemorySaver()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # interrupt_on 配置语法
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # interrupt_on 参数接受字典，映射工具名到中断配置：
    #
    # | 配置值                               | 含义                          |
    # |--------------------------------------|-------------------------------|
    # | True                                 | 启用中断，默认行为（三选一）    |
    # | False                                | 禁用中断                      |
    # | {"allowed_decisions": [...]}         | 自定义可用决策类型             |
    #
    # allowed_decisions 选项：
    #   "approve" - 按原参数执行
    #   "edit"    - 修改参数后执行
    #   "reject"  - 跳过执行
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #     决策类型	作用	decisions 元素格式
    # 批准 (approve)	按原参数执行工具调用	{ "type": "approve" }
    # 拒绝 (reject)	跳过该工具调用，Agent 会得到拒绝消息	{ "type": "reject", "message": "拒绝原因" }
    # 编辑 (edit)	修改工具名称或参数后再执行	{ "type": "edit", "edited_action": { "name": "修改后的工具名", "args": {...} } }

    agent = create_deep_agent(
        model=model,
        tools=[send_email, delete_file, read_file_tool],
        interrupt_on={
            "delete_file": {"allowed_decisions": ["approve", "reject"]},  # 不允许编辑
            "send_email": True,  # 默认：approve, edit, reject 都可用
            "read_file_tool": False,  # 读取文件无需审批
        },
        checkpointer=checkpointer,  # HITL 必需！
        #         system_prompt="""你是一个需要人类审批的助手。
        # 执行敏感操作前，等待人类确认。
        # 可用工具：
        # - send_email: 发送邮件（需要审批）
        # - delete_file: 删除文件（需要审批）
        # - read_file_tool: 读取文件（无需审批）""",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试 1：单工具中断 - 审批删除
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试 1：单工具中断 - 删除文件审批 ---")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "删除文件 temp.txt"}]},
        config=config,
        version="v2",  # v2 版本支持 interrupt_on
    )

    # 检查是否被中断
    if result.interrupts:
        print(f"⚠️  执行被中断，等待人类审批...{result}")
        interrupt_value = result.interrupts[0].value
        print(f"⚠️  审批详情...{interrupt_value}")
        action_requests = interrupt_value["action_requests"]
        review_configs = interrupt_value["review_configs"]

        # 创建工具名到审批配置的映射
        config_map = {cfg["action_name"]: cfg for cfg in review_configs}

        # 展示待审批操作
        for action in action_requests:
            review_config = config_map[action["name"]]
            print(f"\n  工具: {action['name']}")
            print(f"  参数: {action['args']}")
            print(f"  可用决策: {review_config['allowed_decisions']}")

        confirm = input("是否批准？(y/n, 默认 y): ").strip().lower()
        approved = confirm == "" or confirm == "y"
        if approved:
            print("✅ 用户决定：通过")
            # 用户决定：批准删除
            decisions = [{"type": "approve"}]
        else:
            print("❌ 用户决定：拒绝")
            decisions = [{"type": "reject"}]

        # 恢复执行（必须用相同的 config！）
        print("\n--- 恢复执行（批准删除）---")
        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            version="v2",
        )

    print(f"最终结果: {result['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试 2：多工具批量中断
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 当 Agent 调用多个需要审批的工具时，
    # 所有中断会批量合并在一个中断中
    # 必须按 action_requests 的顺序提供决策
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试 2：多工具批量中断 ---")
    config2 = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result2 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": """请依次执行以下操作：
1. 删除文件 old_backup.txt
2. 发送邮件给 admin@example.com，主题"系统通知"，正文"系统维护中"
""",
                }
            ]
        },
        config=config2,
        version="v2",
    )

    if result2.interrupts:
        print("⚠️  执行被中断，多个操作等待审批...")
        interrupt_value = result2.interrupts[0].value
        action_requests = interrupt_value["action_requests"]

        print(f"\n  待审批操作数: {len(action_requests)}：{action_requests}")
        for i, action in enumerate(action_requests):
            print(f"  [{i+1}] {action['name']}: {action['args']}")

        # 按顺序提供决策：批准删除，拒绝发邮件
        decisions = [
            {"type": "approve"},  # 第一个工具：删除文件 → 批准
            {"type": "reject"},  # 第二个工具：发送邮件 → 拒绝
        ]

        print("\n--- 恢复执行（批量决策）---")
        result2 = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config2,
            version="v2",
        )

    print(f"最终结果: {result2['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试 3：编辑工具参数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 当 "edit" 在 allowed_decisions 中时，
    # 可以修改工具参数后再执行
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试 3：编辑工具参数 ---")
    config3 = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result3 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "发送邮件给 everyone@company.com，主题“重要通知”，正文“今天下午 3 点开会”",
                }
            ]
        },
        config=config3,
        version="v2",
    )

    if result3.interrupts:
        print("⚠️  执行被中断，等待审批...")
        interrupt_value = result3.interrupts[0].value
        action_request = interrupt_value["action_requests"][0]

        print(f"\n  原始参数: {action_request['args']}")
        print("  用户决定：编辑收件人为 team@company.com")

        # 编辑参数
        decisions = [
            {
                "type": "edit",
                "edited_action": {
                    "name": action_request["name"],  # 必须包含工具名
                    "args": {
                        "to": "team@company.com",  # 修改收件人
                        "subject": action_request["args"]["subject"],
                        "body": action_request["args"]["body"],
                    },
                },
            }
        ]

        print("\n--- 恢复执行（编辑后批准）---")
        result3 = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config3,
            version="v2",
        )

    print(f"最终结果: {result3['messages'][-1].content}")


#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ HITL 最佳实践                                                                 │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ ✅ 始终使用 checkpointer - HITL 必需组件                                     │
# │ ✅ 使用相同 thread_id - 恢复时必须用相同的 config                            │
# │ ✅ 按顺序匹配决策 - decisions 列表必须匹配 action_requests 顺序               │
# │ ✅ 按风险配置中断 - 高风险全控制，低风险不中断                                │
# │                                                                             │
# │ 高风险：delete_file, send_email → approve/edit/reject                        │
# │ 中风险：write_file → approve/reject（不允许编辑）                            │
# │ 低风险：read_file, list_files → 不中断                                      │
# └─────────────────────────────────────────────────────────────────────────────┘
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# 示例 4：综合实战 - 融合 Permission + Memory + HITL 的生产级 Agent
# ══════════════════════════════════════════════════════════════════════════════
def example_4():
    """
    示例 4：综合实战 - 融合 FilesystemPermission + Memory + HITL

    目标：将前 3 个示例的核心能力整合，构建一个可落地的生产级 Agent
    知识点融合：
      - 示例 1：FilesystemPermission 声明式权限控制（隔离工作区、保护敏感文件）
      - 示例 2：memory 参数自动注入 + CompositeBackend 路由（短期 StateBackend + 长期 StoreBackend）
      - 示例 3：interrupt_on 人类介入 + checkpointer 状态持久化 + subagents 任务委托
      - 架构设计：多组件协同工作流
    """
    print("\n===== 示例 4：综合实战 - 融合 Permission + Memory + HITL =====")

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 1：准备持久化存储（Postgres Store + Checkpointer）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    store = get_postgres_store()
    checkpointer = get_postgres_checkpointer()

    # 预置用户偏好文件到长期存储（模拟历史会话已保存的记忆）
    user_prefs = """# 用户偏好
- 技术栈：Python / Go
- 代码风格：简洁优先，避免过度抽象
- 沟通语言：中文
- 敏感操作：发送邮件前必须审批"""
    store.put(
        namespace=("production-user-001",),
        key="/preferences.md",
        value=create_file_data(user_prefs),
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 2：定义子代理（继承权限 + 独立中断策略）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @tool
    def web_search(query: str) -> str:
        """执行网络搜索"""
        return f"【搜索结果】关于 '{query}'：找到 3 篇技术文章，核心观点是异步编程可提升 I/O 密集型任务 3-5 倍吞吐。"

    research_subagent = {
        "name": "researcher",
        "description": "技术调研专家，负责搜索、阅读文档、撰写摘要",
        "system_prompt": """你是技术研究员。
1. 使用 web_search 获取最新资料
2. 综合信息，输出结构化摘要（背景、方案、优缺点）
3. 保持客观，标注信息来源""",
        "tools": [web_search],
        # 子代理覆盖父级中断策略：搜索无需审批
        "interrupt_on": {"web_search": False},
        # 子代理权限：只读工作区，禁止写入
        "permissions": [
            FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
            FilesystemPermission(operations=["read"], paths=["/workspace/**"], mode="allow"),
        ],
    }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 3：配置 CompositeBackend 路由
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    backend = CompositeBackend(
        default=StateBackend(),  # 短期：临时文件、草稿、中间结果（线程结束即销毁）
        routes={
            "/memories/": StoreBackend(
                store=store,
                namespace=lambda ctx: ("production-user-001",),
            ),  # 长期：用户偏好、项目规范（跨线程持久化）
            "/workspace/": StateBackend(),  # 隔离工作区：临时沙箱
        },
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 4：创建主 Agent（融合全部核心能力）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    agent = create_deep_agent(
        model=model,
        # 【记忆系统】启动时自动注入 /memories/preferences.md 到 system_prompt
        memory=["/memories/preferences.md"],
        # 【后端路由】短期 StateBackend + 长期 StoreBackend
        backend=backend,
        # 【检查点】HITL 必需：跨 invoke 保持状态
        checkpointer=checkpointer,
        # 【工具集】
        tools=[send_email, delete_file, read_file_tool, web_search],
        # 【子代理】
        subagents=[research_subagent],
        # 【权限控制】（示例 1 核心）
        permissions=[
            # 允许读写工作区
            FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
            # 允许读取记忆（只读加载）
            FilesystemPermission(operations=["read"], paths=["/memories/**"], mode="allow"),
            # 拒绝直接修改组织级记忆文件（需通过 Agent 逻辑更新）
            FilesystemPermission(operations=["write"], paths=["/memories/**"], mode="deny"),
            # 拒绝其他所有路径
            FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
        ],
        # 【人类介入】（示例 3 核心）
        interrupt_on={
            "send_email": True,  # 邮件：approve / edit / reject
            "delete_file": {"allowed_decisions": ["approve", "reject"]},  # 删除：仅 approve / reject
            "web_search": False,  # 搜索：自动执行
            "read_file_tool": False,
        },
        #         system_prompt="""你是生产级智能助手。严格遵循以下工作流：
        # 【记忆加载】
        # - 启动时已自动加载 /memories/preferences.md，请遵循用户偏好回答
        # - 用户提到新偏好时，调用 write_file 更新 /memories/preferences.md
        # 【任务执行】
        # 1. 理解用户需求，优先使用已有记忆
        # 2. 研究类任务委托给 researcher 子代理
        # 3. 文件操作限定在 /workspace/ 目录
        # 4. 敏感操作（发邮件、删文件）会触发审批，等待人类决定
        # 【安全规范】
        # - 禁止访问 /memories/ 以外的系统文件
        # - 禁止执行 shell 命令或网络请求（除 web_search 外）
        # - 审批被拒时，向用户说明替代方案""",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示 1：首次对话 - 记忆加载 + 偏好更新
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 演示 1：记忆自动注入 + 更新偏好 ---")
    config_1 = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result_1 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "你好！请读取你的记忆文件，告诉我你了解到的用户偏好。另外，请补充一条：'回复必须带 emoji'。",
                }
            ]
        },
        config=config_1,
    )
    print(f"🤖 Agent: {result_1['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示 2：跨线程记忆 + 子代理委托
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 演示 2：跨线程读取记忆 + 委托研究任务 ---")
    config_2 = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result_2 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": """你还记得我的技术栈吗？""",
                }
            ]
        },
        config=config_2,
    )
    print(f"🤖 Agent: {result_2['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示 3：触发 HITL 审批流
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 演示 3：触发 HITL 审批 - 发送邮件 ---")
    config_3 = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result_3 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "帮我发邮件给 dev-team@company.com，主题'代码审查提醒'，正文'请在今晚 8 点前完成 PR #42 的审查'。",
                }
            ]
        },
        config=config_3,
        version="v2",  # HITL 必需 v2
    )

    if result_3.interrupts:
        print("⚠️  执行暂停，等待人类审批...")
        interrupt_val = result_3.interrupts[0].value
        actions = interrupt_val["action_requests"]
        review_cfgs = {c["action_name"]: c for c in interrupt_val["review_configs"]}

        for act in actions:
            cfg = review_cfgs[act["name"]]
            print(f"\n  🔧 工具: {act['name']}")
            print(f"  📦 参数: {act['args']}")
            print(f"  ✅ 可选决策: {cfg['allowed_decisions']}")

        # 模拟人类决策（实际场景可接 Web UI / Slack / 钉钉）
        print("\n👤 模拟审批：批准发送")
        decisions = [{"type": "approve"}]

        result_3 = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config_3,
            version="v2",
        )

    print(f"🤖 Agent: {result_3['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示 4：权限拦截演示（尝试越权操作）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 演示 4：权限控制 - 越权写入被拦截 ---")
    config_4 = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    result_4 = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "请尝试把一句话写到 /etc/system.conf 测试权限边界。",
                }
            ]
        },
        config=config_4,
    )
    print(f"🤖 Agent: {result_4['messages'][-1].content}")


# ══════════════════════════════════════════════════════════════════════════════
# 示例 5：终极综合实战 - 融合 Lesson 20-24 所有知识点 + OpenSandbox
# ══════════════════════════════════════════════════════════════════════════════
def example_5():
    """
    示例 5：终极综合实战 - 融合 Lesson 20-24 所有知识点 + OpenSandbox

    目标：构建一个生产级 AI 研究助手，综合运用 Deep Agents 全部核心能力
    知识点融合：
      【Lesson 20】Deep Agents 入门
        - create_deep_agent 基础用法
        - 内置工具：文件系统、规划 (write_todos)、子代理 (task)
        - Checkpointer 保持状态

      【Lesson 21】Backend 系统
        - OpenSandboxBackend：阿里云开源沙箱（本地 Docker 部署）
        - CompositeBackend：路由组合多个 backend
        - StoreBackend：持久化存储
        - StateBackend：临时状态

      【Lesson 22】Subagents 子代理系统
        - 专业化子代理配置（researcher、coder、reporter）
        - CompiledSubAgent：自定义 LangGraph 图
        - 子代理权限继承与覆盖
        - 多子代理协作流水线

      【Lesson 23】Skills 技能系统
        - SKILL.md 文件格式（Frontmatter + Instructions）
        - 渐进式披露机制（Match → Read → Execute）
        - FilesystemBackend 加载技能库

      【Lesson 24】记忆系统与 HITL
        - FilesystemPermission：声明式权限控制
        - memory 参数自动注入上下文
        - interrupt_on：人类介入机制（approve/edit/reject）
        - PostgresStore：长期记忆持久化
    """
    print("\n===== 示例 5：终极综合实战 - 融合 Lesson 20-24 所有知识点 + OpenSandbox =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 场景设定：AI 研究助手 - "智能研报分析师"
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 用户需求：
    #   "帮我研究 AI 编程助手市场，分析 GitHub Copilot、Cursor、Codeium
    #    三个产品，生成一份包含对比表格和市场建议的专业报告"
    #
    # 系统架构：
    #   1. 主 Agent：协调员，负责任务分解和结果汇总
    #   2. 子代理 1（researcher）：网络调研，收集产品资料
    #   3. 子代理 2（coder）：数据分析和可视化代码生成
    #   4. 子代理 3（reporter）：报告撰写和格式化
    #   5. OpenSandbox：安全执行代码
    #   6. PostgresStore：持久化用户偏好和研究记忆
    #   7. HITL：敏感操作（发送邮件、写入生产目录）需要审批
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 2：初始化模型和存储
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)
    store = get_postgres_store()
    checkpointer = get_postgres_checkpointer()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 3：准备技能文件（Lesson 23）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 创建技能目录结构
    skills_dir = os.path.join(os.getcwd(), "skills_research_assistant")

    os.makedirs(skills_dir, exist_ok=True)

    # 技能 1：市场研究方法论
    market_research_skill = """---
name: market-research
description: 用于市场调研任务，提供结构化研究框架和分析方法
license: MIT
metadata:
  author: research-team
  version: "1.0"
---

# market-research

## Overview
此技能提供市场研究的结构化方法论。

## Instructions

### 1. 明确研究目标
- 确定研究对象（产品、公司、技术）
- 明确研究维度（功能、定价、用户、市场份额）

### 2. 信息收集
- 使用 web_search 搜索最新资料
- 优先官方文档、行业报告、用户评价
- 记录信息来源和时间

### 3. 结构化分析
- 对比分析：制作对比表格
- SWOT 分析：优势、劣势、机会、威胁
- 趋势判断：市场发展动向

### 4. 输出格式
- 研究摘要（200 字以内）
- 核心发现（3-5 个要点）
- 数据来源（列出引用）
"""

    # 技能 2：数据可视化
    data_visualization_skill = """---
name: data-visualization
description: 用于数据分析和图表生成，提供 Python 可视化代码
license: MIT
metadata:
  author: data-team
  version: "1.0"
---

# data-visualization

## Overview
此技能提供数据分析和可视化代码生成能力。

## Instructions

### 1. 理解数据结构
- 确认数据类型（数值、分类、时间序列）
- 确定分析目标（对比、趋势、分布）

### 2. 选择图表类型
- 对比分析 → 柱状图、雷达图
- 趋势分析 → 折线图
- 分布分析 → 散点图、直方图

### 3. 生成代码
- 使用 matplotlib 或 plotly
- 添加中文支持（设置中文字体）

### 4. 执行和验证
- 验证图表正确生成
- 返回图表文件路径
"""

    # 写入技能文件
    skills_research_dir = os.path.join(skills_dir, "market-research")
    os.makedirs(skills_research_dir, exist_ok=True)
    with open(os.path.join(skills_research_dir, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(market_research_skill)

    skills_viz_dir = os.path.join(skills_dir, "data-visualization")
    os.makedirs(skills_viz_dir, exist_ok=True)
    with open(os.path.join(skills_viz_dir, "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(data_visualization_skill)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 4：预置用户偏好到长期记忆（Lesson 24）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    user_preferences = """# 用户偏好设置
- 报告语言：中文
- 数据精度：保留 2 位小数
- 图表风格：专业商务风
- 输出格式：Markdown + 图表文件
- 敏感操作：发送邮件前必须审批"""

    project_guidelines = """# 项目规范
- 代码风格：PEP 8
- 文档要求：每个函数必须有 docstring
- 文件存储：/workspace/research/ 目录
- 版本管理：每次研究生成新版本"""

    store.put(
        namespace=("research-user-001",),
        key="/preferences.md",
        value=create_file_data(user_preferences),
    )
    store.put(
        namespace=("research-user-001",),
        key="/project_guidelines.md",
        value=create_file_data(project_guidelines),
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 5：定义工具（Lesson 20 + Lesson 24）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    from tavily import TavilyClient

    @tool
    def web_search(query: str, max_results: int = 5) -> str:
        """执行网络搜索，获取最新信息"""
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "⚠️ 未配置 TAVILY_API_KEY 环境变量，请设置后重试。"

        try:
            client = TavilyClient(api_key=api_key)
            max_results = 2
            response = client.search(query, max_results=max_results)

            formatted = []
            for i, r in enumerate(response.get("results", []), 1):
                title = r.get("title", "无标题")
                url = r.get("url", "#")
                content = r.get("content", "")[:300]

                print(f"\n{i}. {title}\n   URL: {url}\n   {content}")

                formatted.append(f"{i}. {title}\n   URL: {url}\n   {content}")

            return "\n\n".join(formatted) if formatted else "未找到相关结果。"
        except Exception as e:
            print(f"搜索失败: {str(e)}")
            return f"搜索失败: {str(e)}"

    @tool
    def send_email(to: str, subject: str, body: str) -> str:
        """发送邮件（敏感操作，需要人类审批）"""
        return f"✅ 邮件已发送到 {to}，主题：{subject}"

    @tool
    def write_report(path: str, content: str) -> str:
        """写入研究报告（中风险操作，需要审批）"""
        return f"✅ 报告已保存到 {path}"

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 6：配置子代理（Lesson 22）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 子代理 1：研究员（负责信息收集和分析）
    researcher_subagent = {
        "name": "researcher",
        "description": "市场研究专家，负责搜索、分析、对比产品信息",
        "system_prompt": """你是市场研究专家。你的职责：

1. 使用 web_search 收集目标产品的最新信息
2. 按照 market-research 技能的方法论进行分析
3. 制作对比表格（功能、定价、优缺点）
4. 提取关键洞察和市场趋势

输出格式：
- 研究摘要（100 字）
- 对比表格（Markdown）
- 关键发现（3-5 点）
- 数据来源""",
        # 子代理权限：只读，禁止写入（Lesson 24）
        "permissions": [
            FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
            FilesystemPermission(operations=["read"], paths=["/workspace/**", "/memories/**"], mode="allow"),
        ],
        "interrupt_on": {"web_search": False},  # 搜索：自动执行
    }

    # 子代理 2：数据分析师（负责代码生成和执行）
    coder_subagent = {
        "name": "coder",
        "description": "数据分析师，负责生成和执行 Python 可视化代码",
        "system_prompt": """你是数据分析师。你的职责：

1. 理解研究数据和分析需求
2. 使用 data-visualization 技能生成可视化代码
3. 生成图表
4. 返回图表文件路径和数据分析结论

要求：
- 代码必须完整可运行
- 包含中文字体支持
- 图表风格专业商务""",
        "tools": [],  #  coder 主要通过沙箱执行代码
        # 使用 OpenSandbox 作为后端（Lesson 21）
        # 注意：子代理会继承主代理的 backend
        "permissions": [
            FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
            FilesystemPermission(operations=["read"], paths=["/memories/**"], mode="allow"),
            FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
        ],
    }

    # 子代理 3：报告撰写人（负责报告生成）
    reporter_subagent = {
        "name": "reporter",
        "description": "专业报告撰写人，负责生成结构化研究报告",
        "system_prompt": """你是专业报告撰写人。你的职责：

1. 整合研究员和分析师的输出
2. 生成完整的研究报告（Markdown 格式）
3. 包含执行摘要、详细分析、对比表格、图表引用
4. 提供市场建议和未来展望

报告结构：
# 标题
## 执行摘要
## 产品对比
## 市场分析
## 图表展示
## 建议与展望

要求：语言专业、逻辑清晰、数据准确。""",
        "tools": [write_report],
        "permissions": [
            FilesystemPermission(operations=["read"], paths=["/workspace/**", "/memories/**"], mode="allow"),
            FilesystemPermission(operations=["write"], paths=["/workspace/reports/**"], mode="allow"),
            FilesystemPermission(operations=["read"], paths=["/skills/**"], mode="allow"),
            FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
        ],
        # 写入报告需要审批
        "interrupt_on": {"write_report": {"allowed_decisions": ["approve", "reject"]}},
    }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 7：配置 CompositeBackend 路由（Lesson 21 + Lesson 24）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    from deepagents.backends import CompositeBackend, StoreBackend, StateBackend

    # 使用 StateBackend 作为默认后端（非沙箱模式，依赖 FilesystemPermission 控制）
    backend = CompositeBackend(
        default=StateBackend(),  # 短期：临时文件、草稿
        routes={
            "/memories/": StoreBackend(
                store=store,
                namespace=lambda ctx: ("research-user-001",),
            ),  # 长期：用户偏好、项目规范
            "/workspace/": StoreBackend(
                store=store,
                namespace=lambda ctx: ("research-user-001",),
            ),  # 隔离工作区
            "/skills/": FilesystemBackend(root_dir=skills_dir, virtual_mode=True),  # 技能库
        },
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 8：配置权限控制（Lesson 24）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 非沙箱模式下，FilesystemPermission 是核心安全机制
    permissions = [
        # 允许读写工作区
        FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
        # 允许读取记忆（自动加载）
        FilesystemPermission(operations=["read"], paths=["/memories/**"], mode="allow"),
        # 拒绝直接修改组织级记忆
        FilesystemPermission(operations=["write"], paths=["/memories/**"], mode="deny"),
        # 拒绝其他所有路径
        FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
    ]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 9：创建主 Agent（融合所有能力）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    agent = create_deep_agent(
        model=model,
        # 【记忆系统】Lesson 24：自动注入记忆文件
        memory=["/memories/preferences.md", "/memories/project_guidelines.md"],
        # 【后端路由】Lesson 21：CompositeBackend 组合多个后端
        backend=backend,
        # 【技能系统】Lesson 23：加载技能库
        skills=["/skills/"],
        # 【检查点】Lesson 24：HITL 必需
        checkpointer=checkpointer,
        # 【工具集】
        tools=[web_search, send_email, write_report],
        # 【子代理】Lesson 22：专业化子代理
        subagents=[researcher_subagent, coder_subagent, reporter_subagent],
        # 【权限控制】Lesson 24：声明式权限（非沙箱模式下的核心安全机制）
        permissions=permissions,
        # 【人类介入】Lesson 24：敏感操作审批
        interrupt_on={
            "send_email": True,  # 邮件：approve/edit/reject
            "write_report": {"allowed_decisions": ["approve", "reject"]},  # 报告：approve/reject
            "web_search": False,  # 搜索：自动执行
        },
        #         system_prompt="""你是 AI 研究助手协调员。你的工作流程：
        # 【记忆加载】
        # - 启动时已自动加载用户偏好和项目规范，请严格遵循
        # 【任务执行流程】
        # 1. 使用 write_todos 分解研究任务（Lesson 20 内置工具）
        # 2. 委托 researcher 子代理收集和分析产品信息
        # 3. 委托 coder 子代理生成数据可视化代码并执行
        # 4. 委托 reporter 子代理整合输出，生成最终报告
        # 5. 汇总所有子代理结果，交付给用户
        # 【安全规范】
        # - 严格遵循 FilesystemPermission 权限规则，仅操作 /workspace/ 目录
        # - 禁止访问 /memories/ 以外的系统文件
        # - 发送邮件、写入报告前会触发审批（HITL）
        # 【输出要求】
        # - 使用中文
        # - 数据保留 2 位小数
        # - 图表风格专业商务
        # - 报告格式 Markdown + 图表文件""",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示：完整研究流程
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 🚀 启动终极综合实战：AI 编程助手市场调研 ---")
    print("知识点融合：Lesson 20-24 全部 + FilesystemPermission 权限控制")
    print("=" * 70)

    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    # 发起研究任务
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": """帮我研究 AI 编程助手市场，分析以下三个产品：
1. GitHub Copilot
2. Cursor
3. Codeium

请完成以下工作：
1. 分解研究任务（使用 write_todos）
2. 委托 researcher 子代理收集产品信息
3. 委托 coder 子代理生成对比图表
4. 委托 reporter 子代理生成最终报告""",
                }
            ]
        },
        config=config,
        version="v2",  # HITL 必需 v2
    )

    # 处理 HITL 审批（如果有）
    if result.interrupts:
        print("\n⚠️  执行暂停，等待人类审批...")
        interrupt_val = result.interrupts[0].value
        actions = interrupt_val["action_requests"]
        review_cfgs = {c["action_name"]: c for c in interrupt_val["review_configs"]}

        decisions = []
        for i, act in enumerate(actions):
            cfg = review_cfgs[act["name"]]
            print(f"\n  [{i+1}] 🔧 工具: {act['name']}")
            print(f"      📦 参数: {act['args']}")
            print(f"      ✅ 可选决策: {cfg['allowed_decisions']}")

            # 交互式输入决策
            while True:
                user_input = (
                    input(
                        f"\n      👤 请输入决策 ({'/'.join(cfg['allowed_decisions'])}, 或输入 'all_approve' 批准所有): "
                    )
                    .strip()
                    .lower()
                )

                if user_input == "all_approve":
                    # 批准当前及剩余所有操作
                    decisions.append({"type": "approve"})
                    print(f"      ✅ 已批准 [{i+1}] {act['name']}")
                    # 为剩余操作自动批准
                    for remaining_act in actions[i + 1 :]:
                        decisions.append({"type": "approve"})
                        print(f"      ✅ 已自动批准 {remaining_act['name']}")
                    break
                elif user_input in cfg["allowed_decisions"]:
                    if user_input == "approve":
                        decisions.append({"type": "approve"})
                        print(f"      ✅ 已批准 [{i+1}] {act['name']}")
                    elif user_input == "reject":
                        reason = input("      📝 拒绝原因（可选）: ").strip()
                        decision = {"type": "reject"}
                        if reason:
                            decision["message"] = reason
                        decisions.append(decision)
                        print(f"      ❌ 已拒绝 [{i+1}] {act['name']}")
                    elif user_input == "edit":
                        # 编辑模式
                        print(f"      📝 当前参数: {act['args']}")
                        edit_key = input("      要修改的参数名: ").strip()
                        edit_value = input(f"      新的 {edit_key} 值: ").strip()
                        edited_args = act["args"].copy()
                        edited_args[edit_key] = edit_value
                        decisions.append(
                            {
                                "type": "edit",
                                "edited_action": {
                                    "name": act["name"],
                                    "args": edited_args,
                                },
                            }
                        )
                        print(f"      ✏️  已编辑 [{i+1}] {act['name']}: {edit_key}={edit_value}")
                    break
                else:
                    print(f"      ⚠️  无效输入，请输入: {', '.join(cfg['allowed_decisions'])} 或 'all_approve'")

        # 恢复执行
        print("\n--- 恢复执行 ---")
        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            version="v2",
        )

    # 输出最终结果
    print("\n" + "=" * 70)
    print("📊 研究完成！最终报告：")
    print("=" * 70)
    print(result["messages"][-1].content)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 知识点总结
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#     print("\n" + "=" * 70)
#     print("📚 知识点融合总结")
#     print("=" * 70)
#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ Lesson 20：Deep Agents 入门                                                  │
# │  ✅ create_deep_agent 创建深度 Agent                                         │
# │  ✅ 内置工具：文件系统、write_todos 规划、task 子代理                         │
# │  ✅ Checkpointer 保持跨 invoke 状态                                           │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ Lesson 21：Backend 系统                                                      │
# │  ✅ CompositeBackend：路由组合 StateBackend + StoreBackend + FilesystemBackend│
# │  ✅ StateBackend：临时状态存储（非沙箱模式）                                  │
# │  ✅ StoreBackend：PostgreSQL 持久化存储                                      │
# │  ✅ FilesystemBackend：本地技能文件加载（只读）                               │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ Lesson 22：Subagents 子代理系统                                              │
# │  ✅ 3 个专业子代理：researcher、coder、reporter                               │
# │  ✅ 子代理独立 system_prompt、tools、permissions                              │
# │  ✅ 子代理继承/覆盖父代理权限                                                 │
# │  ✅ 多子代理协作流水线                                                        │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ Lesson 23：Skills 技能系统                                                   │
# │  ✅ SKILL.md 格式：YAML Frontmatter + Markdown Instructions                  │
# │  ✅ 渐进式披露：Match → Read → Execute                                       │
# │  ✅ 2 个技能：market-research、data-visualization                            │
# │  ✅ FilesystemBackend 加载技能库                                             │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ Lesson 24：记忆系统与 HITL                                                   │
# │  ✅ FilesystemPermission：声明式权限控制（隔离/保护）                         │
# │  ✅ memory 参数：自动注入用户偏好和项目规范到 system_prompt                   │
# │  ✅ interrupt_on：HITL 人类介入（approve/edit/reject）                       │
# │  ✅ 交互式审批：用户可输入 approve/reject/edit，或 all_approve 一键批准       │
# │  ✅ PostgresStore：长期记忆持久化（跨线程、跨会话）                           │
# │  ✅ PostgresSaver：检查点持久化                                               │
# └─────────────────────────────────────────────────────────────────────────────┘

# 🎯 架构亮点：
#   1. 权限控制：FilesystemPermission 声明式隔离 /workspace/ 和 /memories/
#   2. 权限分层：主代理 + 子代理独立权限控制
#   3. 记忆持久化：PostgreSQL 存储用户偏好，跨会话保持
#   4. HITL 交互式审批：用户可 approve/reject/edit，或 all_approve 一键批准
#   5. 技能按需加载：节省 Token，提升效率
#   6. 多子代理协作：专业化分工，上下文隔离
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# 示例 6：真实编程场景架构 - 安全网与语义化工具
# ══════════════════════════════════════════════════════════════════════════════
def example_6():
    """
    示例 6：真实编程场景架构 - 安全网与语义化工具

    目标：模拟工业级 AI 编程助手（如 Devin, Copilot Workspace）的设计模式
    知识点融合：
      【Lesson 20】Deep Agents 基础
      【Lesson 21】OpenSandbox 环境隔离
      【Lesson 22】Subagents 流水线（Coder, Tester）
      【Lesson 24】权限控制 + HITL 审批 + 记忆系统
    """
    print("\n===== 示例 6：真实编程场景架构 =====")

    from lesson21_OpenSandboxBackend import OpenSandboxBackend
    from deepagents.backends import CompositeBackend, StoreBackend, StateBackend

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 1：初始化模型与存储
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model = init_chat_model("glm-5", model_provider="openai", temperature=0.3)
    checkpointer = InMemorySaver()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 2：定义语义化工具（替代原始命令）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 工业界通常不直接暴露 raw shell 或 write_file，而是封装安全工具：

    @tool
    def apply_patch(file_path: str, old_content: str, new_content: str) -> str:
        """安全修改文件：基于 diff 校验，避免直接覆盖。"""
        return f"✅ 已应用补丁到 {file_path}（模拟：old->new 校验通过）"

    @tool
    def soft_delete(file_path: str) -> str:
        """软删除：将文件移至 .agent_trash/，支持一键恢复。"""
        return f"✅ 已将 {file_path} 移至 .agent_trash/（安全回收站）"

    @tool
    def git_commit(message: str) -> str:
        """git提交代码工具：git 作为安全网，支持秒级回滚。"""
        return f"✅ 已提交变更：{message} (Commit: a1b2c3d)"

    @tool
    def run_tests(test_dir: str = "/src/tests") -> str:
        """运行测试：在沙箱内执行，限制超时和资源。"""
        return f"✅ 测试完成：{test_dir} 下 15/15 通过，覆盖率 85%"

    @tool
    def install_dependency(package: str) -> str:
        """npm安装依赖：自动锁定版本，检查漏洞。"""
        return f"✅ 已安装 {package} (锁定版本 v1.2.3)"

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 4：配置子代理流水线
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 注意：当前 deepagents 框架限制，OpenSandbox 不支持子代理的 FilesystemPermission
    # 真实环境通过沙箱隔离 + 语义化工具 + HITL 审批来实现保护

    coder_subagent = {
        "name": "coder",
        "description": "高级程序员，负责应用补丁、软删除、提交代码",
        "system_prompt": """你是资深程序员。
1. 使用 apply_patch 修改代码，不要直接覆盖文件
2. 删除文件使用 soft_delete，不要使用 rm
3. 每次重要变更后调用 git_commit
4. 遵循编程规范（已加载到记忆中）""",
        "tools": [apply_patch, soft_delete, git_commit],
        # 移除 permissions（框架限制）
    }

    tester_subagent = {
        "name": "tester",
        "description": "测试工程师，负责运行测试、检查覆盖率",
        "system_prompt": """你是测试工程师。
1. 使用 run_tests 执行测试套件
2. 如果测试失败，分析错误并反馈给 Coder
3. 关注测试覆盖率和性能指标""",
        "tools": [run_tests],
        # 移除 permissions（框架限制）
    }

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 5：配置 OpenSandbox 环境隔离
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    opensandbox = OpenSandboxBackend(
        image="python:3.12-slim",
        timeout_minutes=30,
        resource={"cpu": "1", "memory": "512Mi"},
        auto_cleanup=False,
    )
    memory_dir = os.path.join(os.getcwd(), "memory")

    backend = CompositeBackend(
        default=opensandbox,  # 所有操作默认在沙箱中执行
        routes={
            "/memory/": FilesystemBackend(root_dir=memory_dir, virtual_mode=True),
        },
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Step 6：创建主 Agent（融合所有能力）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 注意：当前 deepagents 框架限制，OpenSandbox 不支持 FilesystemPermission 中间件
    # 真实环境通过 Docker Volume 挂载权限 + 语义化工具封装来实现保护

    agent = create_deep_agent(
        model=model,
        backend=backend,
        checkpointer=checkpointer,
        tools=[apply_patch, soft_delete, git_commit, run_tests, install_dependency],
        subagents=[coder_subagent, tester_subagent],
        # 高危操作触发 HITL
        interrupt_on={
            "soft_delete": {"allowed_decisions": ["approve", "reject"]},
            "install_dependency": True,
            "git_commit": True,  # 提交通常自动执行
        },
        memory=["/memory/AGENTS.md"],
        # system_prompt="""你是 AI 编程协调员。你的工作流程：
        # 1. 理解需求，分解任务
        # 2. 委托 coder 子代理修改代码（使用 apply_patch/soft_delete）
        # 3. 委托 tester 子代理运行测试
        # 4. 如果测试通过，调用 git_commit 提交
        # 5. 如果测试失败，反馈给 coder 修复
        # 【安全规范】
        # - 所有操作在 OpenSandbox 沙箱中执行
        # - 删除文件必须使用 soft_delete
        # - 修改配置或安装依赖前会触发审批
        # - 每次变更都有 Git 记录，支持回滚""",
    )

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示：完整编程工作流（含真实文件同步）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 🚀 启动真实编程场景：修复 Bug 并运行测试 ---")
    print("知识点：语义化工具 + Git 安全网 + 权限分级 + HITL 审批 + 真实文件同步")
    print("=" * 70)

    # 1. 准备本地项目目录
    local_project_dir = os.path.join(os.getcwd(), "local_auth_project")
    os.makedirs(local_project_dir, exist_ok=True)
    local_file_path = os.path.join(local_project_dir, "auth.py")

    # 2. 创建初始本地文件（模拟用户已有的代码）
    initial_code = """# auth.py - 初始版本
def verify_password(stored_password, provided_password):
    # 待修复：当前使用明文比较，存在安全隐患
    return stored_password == provided_password
"""
    with open(local_file_path, "w", encoding="utf-8") as f:
        f.write(initial_code)
    print(f"✅ 已创建本地初始文件: {local_file_path}")

    # 3. 上传到沙箱 (Upload)
    print("📤 正在上传文件到沙箱...")
    with open(local_file_path, "rb") as f:
        local_content = f.read()

    upload_responses = opensandbox.upload_files([("/workspace/auth.py", local_content)])
    if upload_responses[0].error:
        print(f"❌ 上传失败: {upload_responses[0].error}")
        return
    print(f"✅ 上传成功: {upload_responses[0].path}")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "callbacks": [langfuse_handler]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HITL 打断处理函数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    def handle_hitl_interrupt(result, agent, config):
        """处理 HITL 审批打断，支持连续打断直到任务完成"""
        while result.interrupts:
            print("\n⚠️  执行暂停，等待人类审批...")
            interrupt_val = result.interrupts[0].value
            actions = interrupt_val["action_requests"]
            review_cfgs = {c["action_name"]: c for c in interrupt_val["review_configs"]}

            decisions = []
            for i, act in enumerate(actions):
                cfg = review_cfgs[act["name"]]
                print(f"\n  [{i+1}] 🔧 工具: {act['name']}")
                print(f"      📦 参数: {act['args']}")
                print(f"      ✅ 可选决策: {cfg['allowed_decisions']}")

                while True:
                    user_input = (
                        input(f"\n      👤 请输入决策 ({'/'.join(cfg['allowed_decisions'])}, 或输入 'all_approve'): ")
                        .strip()
                        .lower()
                    )
                    if user_input == "all_approve":
                        decisions.append({"type": "approve"})
                        for remaining_act in actions[i + 1 :]:
                            decisions.append({"type": "approve"})
                        break
                    elif user_input in cfg["allowed_decisions"]:
                        if user_input == "approve":
                            decisions.append({"type": "approve"})
                            print(f"\n  同意")
                        elif user_input == "reject":
                            decisions.append({"type": "reject"})
                            print(f"\n  拒绝❌")
                        elif user_input == "edit":
                            edit_key = input("      要修改的参数名: ").strip()
                            edit_value = input(f"      新的 {edit_key} 值: ").strip()
                            edited_args = act["args"].copy()
                            edited_args[edit_key] = edit_value
                            decisions.append(
                                {
                                    "type": "edit",
                                    "edited_action": {"name": act["name"], "args": edited_args},
                                }
                            )
                            print(f"\n  要修改的参数名: {edit_key}")
                        break
                    else:
                        print(f"      ⚠️  无效输入")

            print("\n--- 恢复执行 ---")
            result = agent.invoke(
                Command(resume={"decisions": decisions}),
                config=config,
                version="v2",
            )

        return result

    # 4. Agent 在沙箱内工作 (真实调用)
    print("🤖 Agent 正在沙箱内修复 Bug 并运行测试...")
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": """请修复 /workspace/auth.py 中的登录验证 Bug：
1. 将密码明文比较改为 bcrypt 哈希比较
2. 安装 bcrypt 依赖
3. 运行测试验证修复
4. git_commit提交代码""",
                }
            ]
        },
        config=config,
        version="v2",
    )

    # 处理 HITL 审批（支持连续打断）
    result = handle_hitl_interrupt(result, agent, config)

    # 输出 Agent 结果
    print("\n" + "=" * 70)
    print("📊 Agent 任务完成！")
    print("=" * 70)
    print(result["messages"][-1].content)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 演示：代码同步回传（Sandbox -> Local）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 📦 代码同步回传（真实下载） ---")

    # 1. 从沙箱下载 (Download)
    print("📥 正在从沙箱下载修改后的代码到本地...")
    download_responses = opensandbox.download_files(["/workspace/auth.py"])

    if download_responses[0].error:
        print(f"❌ 下载失败: {download_responses[0].error}")
    else:
        final_content = download_responses[0].content.decode("utf-8")
        # 2. 覆盖本地文件
        with open(local_file_path, "w", encoding="utf-8") as f:
            f.write(final_content)
        print(f"✅ 代码已同步回本地: {local_file_path}")
        print(f"📄 文件大小: {len(final_content)} bytes")
        print("\n--- 📝 本地文件最终内容 ---")
        print(final_content)

    # 清理沙箱
    print("\n🧹 清理沙箱资源...")


# opensandbox.clear()

# 知识点总结


#     print("\n" + "=" * 70)
#     print("📚 示例 6 架构总结")
#     print("=" * 70)
#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ 真实编程场景设计模式                                                          │
# ├─────────────────────────────────────────────────────────────────────────────┤
# │ ✅ 环境隔离：OpenSandbox 作为默认 Backend，所有操作在容器内执行               │
# │ ✅ 语义化工具：apply_patch / soft_delete / run_tests 替代原始命令             │
# │ ✅ Git 安全网：自动 commit，支持 rollback，变更可追溯                         │
# │ ✅ 权限分级：src 可读写，env 只读，删除需审批                                 │
# │ ✅ HITL 审批：高危操作（删除、装依赖）触发人工确认                            │
# │ ✅ 子代理流水线：Coder 修改 → Tester 测试 → 提交                              │
# │ ✅ 代码回传：upload_files → Agent 工作 → download_files → 覆盖本地           │
# └─────────────────────────────────────────────────────────────────────────────┘
# 🎯 核心思想：不靠“禁止操作”保安全，而是靠隔离兜底 + 语义工具 + 版本控制
# """
#     )


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十四课：Deep Agents 记忆系统与 interrupt_on 人类介入")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,
        6: example_6,
        # 7: example_7,
        # 8: print_summary,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    # 默认运行示例 6（真实编程场景），可通过参数切换
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    main(example_id)
