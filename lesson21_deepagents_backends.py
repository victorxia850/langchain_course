"""
Deep Agents Backend 系统详解
============================
第二十一课：Backend 配置与选择
模块：6.2
目标：掌握 Deep Agents 的各种 Backend 配置、对比和选择指南
知识点：
  - StateBackend：临时状态存储（默认）
  - StoreBackend：LangGraph 持久化存储
  - FilesystemBackend：本地文件持久化
  - LocalShellBackend：本地 Shell 命令执行
  - SandboxBackend：沙箱隔离（云端 API vs 本地 Docker）
  - CompositeBackend：路由组合多个 backend
  - OpenSandbox Backend：阿里云开源沙箱（本地 Docker 部署）- 示例 7
  - 各 Backend 的对比和选择指南
"""

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler

from dotenv import load_dotenv
import os
import json
import asyncio
from datetime import timedelta
from typing import Optional

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Backend 系统核心导入
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from deepagents import create_deep_agent
from deepagents.backends import (
    StateBackend,
    FilesystemBackend,
    LocalShellBackend,
    StoreBackend,
    CompositeBackend,
)
from langgraph.store.memory import InMemoryStore

load_dotenv()
langfuse_handler = CallbackHandler()


def example_1():
    """
    示例 1：StateBackend 临时存储
    """
    print("\n===== 示例 1：StateBackend 临时存储 =====")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model, system_prompt="你是一个测试助手，使用 StateBackend（默认）。", backend=StateBackend
    )

    config = {"configurable": {"thread_id": "state-backend-001"}, "callbacks": [langfuse_handler]}

    print("\n--- 测试：写入文件（StateBackend） ---")
    result = agent.invoke(
        {"messages": [("user", "当前目录写一个测试文件 test.txt，内容写'这是 StateBackend 测试'")]}, config=config
    )
    print(f"AI: {result['messages'][-1].content[:150]}...")
    print("\n--- 测试 2：列出目录内容 ---")
    result3 = agent.invoke({"messages": [("user", "列出当前目录下有哪些文件")]}, config=config)
    print(f"AI: {result3['messages'][-1].content[:150]}...")


def get_postgres_store():
    """获取 PostgreSQL 存储实例（所有示例共用）。

    直接使用 psycopg.Connection + PostgresStore 构造函数。
    PostgresStore 内部会自动管理 JSONB 序列化。
    注意：PostgresStore 要求所有 value 必须为 dict 类型。
    """
    from psycopg_pool import ConnectionPool
    from psycopg.rows import dict_row
    from langgraph.store.postgres import PostgresStore

    DB_URI = "postgresql://xiaoming:123123@localhost:5433/ai_memory"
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


def example_2():
    """
    示例 2：StoreBackend 持久化存储
    """
    print("\n===== 示例 2：StoreBackend 持久化存储 =====")
    from deepagents.backends import StoreBackend  # 直接从 backends 导入
    from langchain.tools import tool
    from dataclasses import dataclass

    @dataclass
    class UserContext:
        """用户上下文。"""

        user_id: str
        user_level: str  # "new", "regular", "vip"

    @tool
    def store_data(namespace: str, key: str, value_str: str) -> str:
        """存储数据到 Store。"""
        try:
            value = json.loads(value_str)
        except:
            value = {"raw": value_str}
        store.put((namespace,), key, value)
        print(f"已存储：{namespace}/{key}")
        return f"已存储：{namespace}/{key}"

    @tool
    def get_data(namespace: str, key: str) -> str:
        """从 Store 获取数据。"""
        data = store.get((namespace,), key)
        if not data:
            return f"未找到：{namespace}/{key}"
        return f"{namespace}/{key} = {json.dumps(data.value, ensure_ascii=False)}"

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # store = InMemoryStore()
    store = get_postgres_store()
    agent = create_deep_agent(
        model=model,
        # tools=[store_data, get_data],
        system_prompt="""你是一个测试助手。""",
        backend=StoreBackend(store=store, namespace=lambda rt: (rt.context.user_id,)),
        context_schema=UserContext,
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StoreBackend 参数详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 参数：
    #   runtime: Any (默认：None)
    #     运行时上下文，由框架自动注入。
    #
    #   store: BaseStore | None (默认：None)
    #     LangGraph Store 实例。
    #     - InMemoryStore: 内存存储，重启丢失
    #     - PostgresStore: PostgreSQL 持久化（生产推荐）
    #     - RedisStore: Redis 存储（高速缓存）
    #
    #   namespace: Callable[[Runtime], tuple[str, ...]] | None (默认：None)
    #     命名空间工厂函数，用于数据隔离。
    #     - lambda rt: (rt.server_info.user.identity,): 按用户隔离
    #     - lambda rt: ("org", rt.org_id): 按组织隔离
    #
    #   file_format: Literal['v1', 'v2'] (默认：'v2')
    #     文件格式版本，推荐使用 v2。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    config = {"configurable": {"thread_id": "state-backend-001"}, "callbacks": [langfuse_handler]}

    print("\n--- 测试：存储和检索数据 ---")
    result = agent.invoke(
        {"messages": [("user", "存储数据：键 U001，值 {'name': '张三', 'role': 'engineer'}")]},
        config=config,
        context=UserContext(user_id="uid001", user_level="vip"),
    )

    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 测试 2：列出目录内容 ---")
    result = agent.invoke(
        {"messages": [("user", "获取数据：键 U001")]},
        config=config,
        context=UserContext(user_id="uid001", user_level="vip"),
    )
    print(f"AI: {result['messages'][-1].content}")


def example_3():
    """
    示例 3：FilesystemBackend 本地持久化
    """
    print("\n===== 示例 3：FilesystemBackend 本地持久化 =====")

    demo_dir = os.path.join(os.getcwd(), "deepagents_fs_demo")
    os.makedirs(demo_dir, exist_ok=True)

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        backend=FilesystemBackend(
            root_dir=demo_dir,
            virtual_mode=True,
            max_file_size_mb=10,
        ),
        system_prompt="你是一个文件管理助手。",
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemBackend 参数详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 参数：
    #   root_dir: str | Path | None (默认：None)
    #     根目录路径。
    #     - None: 使用当前工作目录
    #     - str: 目录路径，如 "./project"
    #
    #   virtual_mode: bool | None (默认：None)
    #     虚拟文件系统模式（安全沙箱）。
    #
    #     【启用时 (True)】：
    #     - 路径逃逸防护：阻止 `..` 上级目录跳转，防止访问 root_dir 之外的文件
    #     - 特殊路径防护：阻止 `~` (家目录)、`/` (绝对路径根) 等快捷方式
    #     - 符号链接防护：阻止通过软链接访问外部目录
    #     - 路径规范化：所有路径会被规范化并限制在 root_dir 内
    #     - 错误提示：尝试访问外部路径时返回权限错误，而非抛出异常
    #
    #     【禁用时 (False)】：
    #     - Agent 可以访问文件系统任意路径
    #     - 存在安全风险：可能读取敏感文件（如 /etc/passwd、~/.ssh/id_rsa）
    #     - 仅在完全受信任的环境中使用
    #
    #     【使用建议】：
    #     - 生产环境/云端部署：必须启用 (True)
    #     - 本地开发测试：建议启用 (True)
    #     - 特殊需求（如需要访问多个目录）：禁用 (False) 但需配合其他安全措施
    #
    #   max_file_size_mb: int (默认：10)
    #     单文件最大大小（MB）。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemBackend 支持的操作能力
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 文件读取 (read)
    #    - 按行读取，支持分页 (offset/limit)
    #    - 自动检测文本/二进制文件
    #    - 二进制文件返回 base64 编码
    #    - 文本文件默认 UTF-8 解码
    #
    # 2. 文件写入 (write)
    #    - 仅支持创建新文件（已存在文件会报错）
    #    - 自动创建父目录（如果不存在）
    #    - 防止符号链接攻击（O_NOFOLLOW 标志）
    #
    # 3. 文件编辑 (edit)
    #    - 字符串替换：指定 old_string → new_string
    #    - 支持单处替换（默认）或全部替换（replace_all=True）
    #    - 精确匹配：如果多处相同内容会报错，防止误改
    #    - 自动规范化行 endings（\r\n → \n）
    #
    # 4. 目录列表 (ls)
    #    - 列出指定目录下的文件和子目录
    #    - 非递归（只列一层）
    #    - 返回目录：is_dir=True, path 以 / 结尾
    #    - 返回文件：包含 size、modified_at 等元信息
    #
    # 5. 文本搜索 (grep)
    #    - 全文本内容搜索（字面匹配，非正则）
    #    - 优先使用 ripgrep（如果系统已安装）
    #    - 支持 glob 过滤文件名（如 "*.py"）
    #    - 返回：文件路径 + 行号 + 匹配文本
    #
    # 6. 文件匹配 (glob)
    #    - Glob 模式匹配文件名
    #    - 支持通配符：*、?、**（递归）、{}（多模式）
    #    - 示例："**/*.py" 匹配所有 Python 文件
    #    - 返回：文件路径 + 大小 + 修改时间
    #
    # 7. 文件上传 (upload_files)
    #    - 上传二进制文件到文件系统
    #    - 自动处理编码：文本→UTF-8，二进制→base64
    #
    # 8. 文件下载 (download_files)
    #    - 从文件系统下载文件
    #    - 返回 bytes 格式内容
    #
    # 不支持的操作：
    #   - ❌ 文件复制（需用 Shell 命令：cp source dest）
    #   - ❌ 文件移动/重命名（需用 Shell 命令：mv source dest）
    #   - ❌ 文件删除（需用 Shell 命令：rm file）
    #   - ❌ 目录创建（write 时会自动创建父目录）
    #   - ❌ 权限修改（需用 Shell 命令：chmod）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    config = {"configurable": {"thread_id": "fs-backend-001"}, "callbacks": [langfuse_handler]}

    print("\n--- 测试：创建和读取文件 ---")
    result = agent.invoke({"messages": [("user", "创建一个文件 hello.py，内容写'Hello, Deep Agents!'")]}, config=config)
    print(f"AI: {result['messages'][-1].content[:150]}...")
    print(f"\n[提示] 文件已保存到：{demo_dir}")

    print("\n--- 任务 2：本地复制 ---")
    result = agent.invoke(
        {"messages": [("user", "把hello.py，内容写复制到test2.py")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")


def example_4():
    """
    示例 4：LocalShellBackend 本地 Shell
    """
    print("\n===== 示例 4：LocalShellBackend 本地 Shell =====")

    demo_dir = os.path.join(os.getcwd(), "deepagents_shell_demo")
    os.makedirs(demo_dir, exist_ok=True)

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        backend=LocalShellBackend(
            root_dir=demo_dir,
            virtual_mode=True,
            timeout=120,
            max_output_bytes=100000,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            inherit_env=False,
        ),
        system_prompt="你是一个 Shell 助手。",
    )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LocalShellBackend 参数详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 参数：
    #   root_dir: str | Path | None (默认：None)
    #     根目录路径。
    #     ⚠️ 注意：仅限制文件操作（read/write/ls），Shell 命令可绕过此限制！
    #     例如：`cat /etc/passwd` 仍可执行，但 `agent.read("/etc/passwd")` 会被阻止。
    #
    #   virtual_mode: bool | None (默认：None)
    #     虚拟文件系统模式。
    #     ⚠️ 注意：仅对文件操作（read/write/ls/glob）生效，Shell 命令不受此限制！
    #
    #     【重要区别】：
    #     - 文件操作受限：agent.write("/tmp/x.txt") 会被限制在 root_dir 内
    #     - Shell 命令自由：`echo x > /tmp/x.txt` 可以写入任意位置
    #
    #     原因：Shell 命令通过 subprocess 直接执行，无法被路径限制。
    #     如需真正的沙箱隔离，请使用 SandboxBackend
    #
    #   timeout: int (默认：120)
    #     命令超时时间（秒）。超时后命令会被终止。
    #
    #   max_output_bytes: int (默认：100000)
    #     命令输出最大字节数。超过部分会被截断。
    #
    #   env: dict[str, str] | None (默认：None)
    #     自定义环境变量。建议只设置必要的 PATH。
    #
    #   inherit_env: bool (默认：False)
    #     是否继承父进程环境变量。
    #     ⚠️ 警告：设为 True 可能暴露敏感信息（如 API_KEY、数据库密码等）！
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 安全警告：
    #   - Agent 可执行任意 Shell 命令，包括：rm -rf、curl | bash、nc 反弹 shell 等
    #   - 无容器隔离，可直接访问宿主机文件系统
    #   - 无资源限制，可能耗尽 CPU/内存
    #   - 仅在完全受信任的环境中使用（如本地开发）
    #   - 生产环境必须使用 SandboxBackend（Docker 容器隔离）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    config = {"configurable": {"thread_id": "shell-backend-001"}, "callbacks": [langfuse_handler]}

    print("\n--- 测试：执行命令 ---")
    result = agent.invoke({"messages": [("user", "列出当前目录下的文件")]}, config=config)
    print(f"AI: {result['messages'][-1].content}")
    print("\n[警告] LocalShellBackend 无沙箱保护，生产环境请使用 SandboxBackend。")


def example_5():
    """
    示例 5：SandboxBackend 沙箱隔离
    """
    print("\n===== 示例 5：SandboxBackend 沙箱隔离 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 沙箱方案分为两大类
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #
    # 1. 云端 API 沙箱
    #    - LangSmith Sandbox（推荐用于生产）
    #    - Modal Sandbox（GPU/TPU 需求）
    #
    # 2. 本地 Docker 沙箱
    #    - 本地 Docker（推荐用于开发）
    #    - 自托管 K8s（推荐用于企业）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from langchain.chat_models import init_chat_model
    from deepagents import create_deep_agent
    from daytona import Daytona, DaytonaConfig
    from langchain_daytona import DaytonaSandbox

    config = DaytonaConfig(api_key=os.getenv("DAYTONA_API_KEY"), api_url=os.getenv("DAYTONA_API_URL"))
    # 1. 创建 Daytona 客户端（会自动读取环境变量）
    daytona_client = Daytona(config)

    # 2. 创建沙箱实例
    # sandbox = daytona_client.get("e92efcb1-daf1-4c64-aa94-b82f0725dd17")
    sandbox = daytona_client.create()
    # 3. 包装为 Deep Agent 后端
    backend = DaytonaSandbox(sandbox=sandbox)

    # 4. 初始化模型
    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # 5. 创建 Agent
    agent = create_deep_agent(
        model=model, backend=backend, system_prompt="你是一个安全的编程助手，可以在沙箱中执行代码。"
    )

    # 6. 执行任务
    result = agent.invoke(
        {"messages": [("user", "写/tmp/py/test.py， 内容是：计算 1+2+...+100。并运行它")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(result["messages"][-1].content)

    result = agent.invoke(
        {"messages": [("user", "读/tmp/py/test.py的内容是什么，并列出文件路径")]},
        config={"callbacks": [langfuse_handler]},
    )
    print(result["messages"][-1].content)

    # 7. 清理沙箱（重要！）
    daytona_client.stop(sandbox)


def example_6():
    """
    示例 6：基于 Docker 容器的沙箱实现
    """
    print("\n===== 示例6: 基于 Docker 容器的沙箱实现 =====")
    import docker
    import io
    import tarfile
    from typing import List
    from deepagents.backends.sandbox import BaseSandbox
    from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse

    class DockerSandbox(BaseSandbox):
        """基于 Docker 容器的沙箱实现，支持完整的文件上传和下载功能。"""

        def __init__(
            self,
            image: str = "ubuntu:22.04",
            *,
            timeout: int = 120,
            memory_limit: str = "512m",
            cpu_quota: int = 50000,
            working_dir: str = "/workspace",
            name: str = "deep-docker",
        ) -> None:
            self.client = docker.from_env()
            self.image = image
            self.timeout = timeout
            self.memory_limit = memory_limit
            self.cpu_quota = cpu_quota
            self.working_dir = working_dir
            self.name = name
            self._container = None
            # 新增: 用于存放需要清理的临时文件

        @property
        def id(self) -> str:
            """返回沙箱的唯一标识符。"""
            if self._container:
                return self._container.id
            # 如果容器尚未创建，返回一个虚拟ID
            return "sandbox-not-initialized"

        def _ensure_container(self) -> docker.models.containers.Container:
            """确保容器已启动"""
            if self._container is None:
                # 先清理同名旧容器
                try:
                    old_container = self.client.containers.get(self.name)
                    old_container.stop()
                    old_container.remove()
                    print(f"清理同名旧容器{self.name}")
                except:
                    pass

                self._container = self.client.containers.run(
                    self.image,
                    command="sleep infinity",
                    detach=True,
                    name=self.name,
                    mem_limit=self.memory_limit,
                    cpu_quota=self.cpu_quota,
                    working_dir=self.working_dir,
                )
                print(f"[DockerSandbox] 容器已启动 - 名称：{self.name}, ID: {self._container.id[:12]}")
            return self._container

        def execute(
            self,
            command: str,
            *,
            timeout: int | None = None,
        ) -> ExecuteResponse:
            """在 Docker 容器中执行命令（使用 threading 实现超时控制，限制在 working_dir 内）"""
            import threading

            container = self._ensure_container()
            effective_timeout = timeout or self.timeout

            # 限制命令只能在 working_dir 内执行
            safe_command = f"cd {self.working_dir} && {command}"

            result = {"output": None, "exit_code": None, "error": None}

            def _run():
                try:
                    exec_instance = container.exec_run(
                        cmd=["sh", "-c", safe_command],
                        demux=False,
                        detach=False,
                    )
                    result["output"] = exec_instance.output
                    result["exit_code"] = exec_instance.exit_code
                except Exception as e:
                    result["error"] = e

            thread = threading.Thread(target=_run)
            thread.start()
            thread.join(timeout=effective_timeout)

            if thread.is_alive():
                # 超时处理：无法强制停止 exec，但返回超时错误
                return ExecuteResponse(
                    output=f"Command timed out after {effective_timeout} seconds",
                    exit_code=124,
                    truncated=True,
                )

            if result["error"]:
                return ExecuteResponse(
                    output=f"Error: {result['error']!s}",
                    exit_code=1,
                    truncated=False,
                )

            return ExecuteResponse(
                output=result["output"].decode("utf-8") if result["output"] else "<no output>",
                exit_code=result["exit_code"],
                truncated=False,
            )

        def upload_files(self, files: List[tuple[str, bytes]]) -> List[FileUploadResponse]:
            """将文件上传到沙箱中的 working_dir 目录内。

            Args:
                files: (文件路径，文件内容 bytes) 的元组列表。路径会被限制在 working_dir 内。

            Returns:
                FileUploadResponse 对象列表，包含上传结果。
            """
            container = self._ensure_container()
            results = []

            for path, content in files:
                # 获取文件名，忽略路径（强制限制在 working_dir 内）
                filename = os.path.basename(path)
                # 构建在 working_dir 内的完整路径（去掉开头的 /）
                safe_path = f"{self.working_dir.lstrip('/')}/{filename}".lstrip("/")

                # 确保目标目录存在
                container.exec_run(f"mkdir -p {self.working_dir}")

                # 创建 tar 归档上传文件
                tar_stream = io.BytesIO()
                with tarfile.open(fileobj=tar_stream, mode="w") as tar:
                    tarinfo = tarfile.TarInfo(name=safe_path)
                    tarinfo.size = len(content)
                    tar.addfile(tarinfo, io.BytesIO(content))
                tar_stream.seek(0)

                try:
                    container.put_archive("/", tar_stream)
                    results.append(FileUploadResponse(path=f"{self.working_dir}/{filename}"))
                except Exception as e:
                    results.append(FileUploadResponse(path=f"{self.working_dir}/{filename}", error="permission_denied"))

            return results

        def download_files(self, paths: List[str]) -> List[FileDownloadResponse]:
            """从沙箱中的 working_dir 目录内下载文件。

            Args:
                paths: 沙箱中文件的路径列表。路径会被限制在 working_dir 内。

            Returns:
                FileDownloadResponse 对象列表，包含下载结果。
            """
            container = self._ensure_container()
            results = []

            for path in paths:
                # 获取文件名，忽略路径（强制限制在 working_dir 内）
                filename = os.path.basename(path).lstrip("/")
                # 构建在 working_dir 内的完整路径
                safe_path = f"{self.working_dir.lstrip('/')}/{filename}".lstrip("/")

                try:
                    bits, stat = container.get_archive(safe_path)
                    # 读取 tar 归档内容
                    tar_stream = io.BytesIO()
                    for chunk in bits:
                        tar_stream.write(chunk)
                    tar_stream.seek(0)

                    with tarfile.open(fileobj=tar_stream, mode="r") as tar:
                        members = tar.getmembers()
                        if members:
                            member = members[0]
                            content = tar.extractfile(member).read()
                            results.append(FileDownloadResponse(path=f"{self.working_dir}/{filename}", content=content))
                        else:
                            results.append(
                                FileDownloadResponse(path=f"{self.working_dir}/{filename}", error="file_not_found")
                            )
                except Exception as e:
                    results.append(FileDownloadResponse(path=f"{self.working_dir}/{filename}", error="file_not_found"))

            return results

        def cleanup(self) -> None:
            """清理容器资源"""
            if self._container:
                print(f"[DockerSandbox] 清理容器 - 名称：{self.name}, ID: {self._container.id[:12]}")
                try:
                    self._container.stop()
                except:
                    pass
                try:
                    self._container.remove()
                except:
                    pass
                self._container = None

    from deepagents import create_deep_agent

    # 创建 Docker 沙箱实例
    sandbox = DockerSandbox(
        image="python:3.11-slim",  # 如果需要执行 Python 脚本
        name="deep-docker",
        working_dir="/workspace",
    )

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)
    # 创建使用沙箱的 Agent
    agent = create_deep_agent(
        model=model,
        backend=sandbox,
        system_prompt="你是一个安全的编程助手，在 Docker 容器中执行代码。",
    )

    config = {"configurable": {"thread_id": "docker-sandbox-ex2"}, "callbacks": [langfuse_handler]}

    print("\n--- 步骤 1：创建文件 ---")
    result = agent.invoke(
        {"messages": [("user", "创建一个文件 hello.py，内容是打印 'hello from Docker Sandbox!'")]},
        config=config,
    )
    print(f"AI 响应:\n{result['messages'][-1].content[:300]}...")
    print("\n--- 步骤 2：ls ---")
    result = agent.invoke(
        {"messages": [("user", "列出所有文件")]},
        config=config,
    )
    print(f"AI 响应:\n{result['messages'][-1].content}")

    print("\n--- 步骤 3：运行脚本 ---")
    result = agent.invoke(
        {"messages": [("user", "运行 hello.py 脚本")]},
        config=config,
    )
    print(f"AI 响应:\n{result['messages'][-1].content}")

    # 清理沙箱（重要！）
    # sandbox.cleanup()


def example_7():
    """
    示例 7：OpenSandboxBackend 本地沙箱
    """
    print("\n===== 示例 7：OpenSandboxBackend 本地沙箱 =====")

    from opensandbox import Sandbox
    from opensandbox.config import ConnectionConfig

    from deepagents.backends.sandbox import BaseSandbox
    from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse

    class OpenSandboxBackend(BaseSandbox):
        """
        OpenSandbox 沙箱后端适配器 - 使用 OpenSandbox SDK 原生 API

        特性：
          ✓ 使用 OpenSandbox SDK 原生 API
          ✓ 容器级隔离：每个 sandbox 运行在独立的 Docker 容器中
          ✓ 资源限制：可配置 CPU/内存限制
          ✓ 自动清理：sandbox 使用完毕后自动销毁
        """

        def __init__(
            self,
            image: str = "python:3.12-slim",
            timeout_minutes: int = 30,
            resource: Optional[dict] = None,
            env: Optional[dict] = None,
            auto_cleanup: bool = True,
            domain: str = "localhost:8082",
            protocol: str = "http",
            api_key: Optional[str] = None,
        ):

            self.image = image
            self.timeout = timedelta(minutes=timeout_minutes)
            self.resource = resource or {"cpu": "1", "memory": "512Mi"}
            self.env = env or {}
            self.auto_cleanup = auto_cleanup

            self._sandbox: Optional[Sandbox] = None
            self._sandbox_id: Optional[str] = None
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            self._connection_config = ConnectionConfig(
                domain=domain,
                protocol=protocol,
                api_key=api_key,
            )

        @property
        def id(self) -> str:
            return self._sandbox_id or "not-initialized"

        def _run_async(self, coro):
            return self._loop.run_until_complete(coro)

        def _ensure_sandbox(self) -> Sandbox:
            if self._sandbox is None:
                print(f"[OpenSandbox] 创建 sandbox: image={self.image}")
                self._sandbox = self._run_async(
                    Sandbox.create(
                        self.image,
                        timeout=self.timeout,
                        resource=self.resource,
                        env=self.env,
                        connection_config=self._connection_config,
                    )
                )
                self._sandbox_id = self._sandbox.id
                print(f"[OpenSandbox] Sandbox 已创建：{self._sandbox_id}")
            return self._sandbox

        def execute(self, command: str, *, timeout: Optional[int] = None) -> ExecuteResponse:
            sandbox = self._ensure_sandbox()

            async def _run():
                execution = await sandbox.commands.run(command)
                stdout = "".join(log.text for log in execution.logs.stdout)
                stderr = "".join(log.text for log in execution.logs.stderr)
                return ExecuteResponse(output=stdout + stderr, exit_code=execution.exit_code)

            try:
                return self._run_async(_run())
            except Exception as e:
                return ExecuteResponse(output=f"[执行错误] {type(e).__name__}: {str(e)}", exit_code=-1)

        async def aexecute(self, command: str, *, timeout: Optional[int] = None) -> ExecuteResponse:
            sandbox = self._ensure_sandbox()
            execution = await sandbox.commands.run(command)
            stdout = "".join(log.text for log in execution.logs.stdout)
            stderr = "".join(log.text for log in execution.logs.stderr)
            return ExecuteResponse(output=stdout + stderr, exit_code=execution.exit_code)

        def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
            sandbox = self._ensure_sandbox()

            async def _upload():
                responses = []
                for path, content in files:
                    try:
                        await sandbox.files.write_file(path, content)
                        responses.append(FileUploadResponse(path=path, error=None))
                    except Exception as e:
                        responses.append(FileUploadResponse(path=path, error=str(e)))
                return responses

            return self._run_async(_upload())

        async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
            responses = []
            for path, content in files:
                try:
                    await self._sandbox.files.write_file(path, content)
                    responses.append(FileUploadResponse(path=path, error=None))
                except Exception as e:
                    responses.append(FileUploadResponse(path=path, error=str(e)))
            return responses

        def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
            sandbox = self._ensure_sandbox()

            async def _download():
                responses = []
                for path in paths:
                    try:
                        content = await sandbox.files.read_file(path)
                        responses.append(FileDownloadResponse(path=path, content=content.encode("utf-8")))
                    except Exception as e:
                        responses.append(
                            FileDownloadResponse(
                                path=path,
                                content=None,
                                error="file_not_found" if "not found" in str(e).lower() else str(e),
                            )
                        )
                return responses

            return self._run_async(_download())

        async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
            responses = []
            for path in paths:
                try:
                    content = await self._sandbox.files.read_file(path)
                    responses.append(FileDownloadResponse(path=path, content=content.encode("utf-8")))
                except Exception as e:
                    responses.append(
                        FileDownloadResponse(
                            path=path, content=None, error="file_not_found" if "not found" in str(e).lower() else str(e)
                        )
                    )
            return responses

        def close(self):
            if self._sandbox and self.auto_cleanup:
                print(f"[OpenSandbox] 清理 sandbox: {self._sandbox_id}")
                self._run_async(self._sandbox.kill())
                self._sandbox = None
                self._sandbox_id = None

        def __del__(self):
            self.close()

    backend = OpenSandboxBackend(
        image="python:3.12-slim",
        timeout_minutes=10,
    )

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        backend=backend,
        system_prompt="你是一个文件管理助手，在 OpenSandbox 容器中操作文件。",
    )

    config = {"configurable": {"thread_id": "opensandbox-008"}, "callbacks": [langfuse_handler]}

    print("\n--- 任务 1：创建 Python 脚本 ---")
    result = agent.invoke(
        {"messages": [("user", "在 /workspace 目录下创建 hello.py，内容是打印 'Hello from OpenSandbox!'")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 2：运行脚本 ---")
    result = agent.invoke(
        {"messages": [("user", "运行 /workspace/hello.py")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 3：列出 /workspace 目录 ---")
    result = agent.invoke(
        {"messages": [("user", "列出 /workspace 目录下的所有文件")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    # backend.close()


def example_8():
    """
    示例 8：CompositeBackend 组合使用
    """
    print("\n===== 示例 8：CompositeBackend 组合使用 =====")

    model = init_chat_model("doubao-seed-2.0-lite", model_provider="openai", temperature=0.3)

    # composite_backend = CompositeBackend(
    #     default=StateBackend(),
    #     routes={
    #         "/persistent/": FilesystemBackend(root_dir=demo_dir, virtual_mode=True),
    #     },
    # )
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # CompositeBackend 参数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    #   default: BackendProtocol
    #     默认 backend。
    #
    #   routes: dict[str, BackendProtocol]
    #     路径前缀到 backend 的映射。
    #     更长路径前缀优先匹配。
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from daytona import Daytona, DaytonaConfig
    from langchain_daytona import DaytonaSandbox

    demo_dir = os.path.join(os.getcwd(), "deepagents_composite_demo")
    os.makedirs(demo_dir, exist_ok=True)

    # config = DaytonaConfig(api_key=os.getenv("DAYTONA_API_KEY"), api_url=os.getenv("DAYTONA_API_URL"))
    # 1. 创建 Daytona 客户端（会自动读取环境变量）
    # daytona_client = Daytona(config)

    # 2. 创建沙箱实例
    # sandbox = daytona_client.get("e92efcb1-daf1-4c64-aa94-b82f0725dd17")
    # sandbox = daytona_client.create()
    # 3. 包装为 Deep Agent 后端
    # daytona_backend = DaytonaSandbox(sandbox=sandbox)

    from lesson21_OpenSandboxBackend import OpenSandboxBackend

    daytona_backend = OpenSandboxBackend(
        image="python:3.12-slim",
        timeout_minutes=10,
    )

    composite_backend = CompositeBackend(
        default=daytona_backend,
        routes={
            "/local/": FilesystemBackend(root_dir=demo_dir, virtual_mode=True),
        },
    )
    agent = create_deep_agent(
        model=model,
        backend=composite_backend,
        system_prompt="""你是一个文件管理助手，可以访问两种存储空间：
1. /local/本地目录。
2. 其他目录-沙箱的隔离环境。
**所有 Shell 命令 / 运行脚本**：必须且只能在沙箱环境中执行（使用 `execute` 工具）。绝对禁止在本地执行任何 shell 命令。
**需要运行本地文件时**：先使用 `read_file` 读取 `/local/` 下的文件内容，然后使用 `write_file` 将内容写入沙箱中的某个路径（例如 `/work_dir/copied.py`），最后在沙箱中执行该文件。""",
    )

    config = {"configurable": {"thread_id": "composite-backend-001"}, "callbacks": [langfuse_handler]}

    result = agent.invoke(
        {"messages": [("user", "在 /work_dir 目录下创建 hello.py，内容是打印 'Hello你好啊'")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 2：运行脚本 ---")
    result = agent.invoke(
        {"messages": [("user", "运行 /work_dir/hello.py")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 3：列出/work_dir 目录 ---")
    result = agent.invoke(
        {"messages": [("user", "列出/work_dir目录下的所有文件")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 4：删除沙箱文件 ---")
    result = agent.invoke(
        {"messages": [("user", "删除/work_dir目录下的所有文件")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print(
        "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━任务 4：本地Filesystem测试━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    )
    result = agent.invoke(
        {
            "messages": [
                ("user", "在 /local/ 目录下创建一个名为 'local_test.py' 的文件，内容为打印 '你啊啊啊好deepagents'。")
            ]
        },
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")
    print("\n--- 任务 5：编辑脚本 ---")
    result = agent.invoke(
        {"messages": [("user", "修改/local/local_test.py，内容修改为 'Hello 修改了'")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 6：列出 目录 ---")
    result = agent.invoke(
        {"messages": [("user", "列出 /local 目录下的所有文件")]},
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    print("\n--- 任务 8：本地复制到沙箱运行 ---")
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    "运行 /local 目录下的local_test.py",
                )
            ]
        },
        config=config,
    )
    print(f"AI: {result['messages'][-1].content}")

    # daytona_client.stop(sandbox)


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十一课：Deep Agents Backend 系统详解")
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

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    main(8)
