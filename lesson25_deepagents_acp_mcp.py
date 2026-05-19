"""
ACP 与 MCP 协议集成
==================
第二十五课：Agent 通信协议与工具上下文协议
模块：7.1 & 7.2
短标题：ACP 与 MCP 协议实践
目标：掌握 ACP（Agent Client Protocol）和 MCP（Model Context Protocol）的核心概念与集成方法
知识点：
  - ACP 协议：将 Deep Agents 暴露给 IDE/编辑器
  - MCP 协议：标准化 LLM 工具与上下文提供方式
  - MultiServerMCPClient 连接多个 MCP 服务器
  - 工具、资源、提示词的加载与使用
  - 工具拦截器与状态管理
"""

from langchain.agents import create_agent
from dotenv import load_dotenv
import asyncio
from langchain.chat_models import init_chat_model
import os

from langfuse.langchain import CallbackHandler

load_dotenv()
langfuse_handler = CallbackHandler()

model = init_chat_model("glm-5", model_provider="openai", temperature=0.3)


def example_1():
    """
    示例 1：ACP 协议 - 将 Deep Agent 暴露给 IDE

    目标：掌握 ACP 的核心概念与服务端配置
    知识点：
      - ACP 协议简介（Agent Client Protocol）
      - AgentServerACP 服务器类
      - stdio 通信模式
      - IDE 集成配置（Zed/VS Code/JetBrains）
    """
    print("\n===== 示例 1：ACP 协议 - Deep Agent 与 IDE 集成 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ACP 协议核心概念
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ACP（Agent Client Protocol）是 LangChain 提供的协议，用于：
    #
    # 1. 标准化通信
    #    - 将 Deep Agent 暴露给代码编辑器/IDE
    #    - 代理与编辑器之间的标准化交互
    #    - 支持项目上下文注入和状态更新
    #
    # 2. 适用场景
    #    - 专为"代理-编辑器"集成设计
    #    - 若需调用外部服务器托管的工具，应使用 MCP
    #
    # 3. 支持的客户端
    #    - Zed（原生支持）
    #    - VS Code（通过 vscode-acp 插件）
    #    - JetBrains IDEs
    #    - Neovim（通过兼容插件）
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- ACP 服务端配置示例 ---")
    print("已创建独立 ACP 服务器文件：acp_server.py")
    print("\n--- VS Code 配置步骤 ---")
    print("1. 安装 vscode-acp 插件")
    print("2. 配置 ACP 服务器命令（指向 acp_server.py）")
    print("3. 在 Agent 面板中启动 DeepAgents 会话")

    print("\n[提示] 安装依赖：")
    print("  pip install deepagents-acp acp")
    print("  vscode安装插件： 搜索 ACP Client")

    print("\n[重要] ACP 服务器运行方式：")
    print("  方式1：直接运行独立文件")
    print("    python acp_server.py")
    print("\n  方式2：在 VS Code settings.json 中配置：")
    print('    "acp.command": "python",')
    print('    "acp.args": ["acp_server.py"]')

    print("\n[注意] ACP 使用 stdio 通信，服务器文件不能有任何  输出！")


def example_2():
    """
    示例 2：MCP 协议 - 连接多个 MCP 服务器

    目标：掌握 MCP 的核心概念与 MultiServerMCPClient 使用
    知识点：
      - MCP 协议简介（Model Context Protocol）
      - MultiServerMCPClient 连接多服务器
      - stdio 和 HTTP 传输方式
      - 工具加载与代理创建
      - MCP vs Tools vs Skills 对比分析
    """
    print("\n===== 示例 2：MCP 协议 - 多服务器连接 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MCP vs Tools vs Skills 核心对比
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # LangChain 提供了三种工具/能力抽象方式，各有适用场景：
    #
    # 1. LangChain Tools（内置工具）
    #    - 定义方式：@tool 装饰器或继承 BaseTool
    #    - 运行位置：与代理同一进程
    #    - 适用场景：简单、独立的本地功能
    #    - 优势：简单直接、无需额外配置
    #    - 劣势：无法跨进程、无法远程调用
    #    - 示例：
    #      @tool
    #      def calculate(expression: str) -> str:
    #          return str(eval(expression))
    #
    # 2. LangChain Skills（技能组合）
    #    - 定义方式：将多个工具/代理组合为可复用的技能
    #    - 运行位置：与代理同一进程
    #    - 适用场景：需要组合多个步骤的复杂任务
    #    - 优势：可复用、可组合、支持复杂逻辑
    #    - 劣势：仍需本地部署、无法跨进程
    #    - 示例：
    #      skill = create_skill([search_tool, analyze_tool, report_tool])
    #
    # 3. MCP（Model Context Protocol）
    #    - 定义方式：独立的 MCP 服务器（FastMCP）
    #    - 运行位置：独立进程或远程服务器
    #    - 适用场景：跨进程、远程调用、多代理共享
    #    - 优势：标准化协议、支持远程、多代理共享、解耦
    #    - 劣势：需要额外部署、配置复杂
    #    - 示例：
    #      client = MultiServerMCPClient({"server": {"transport": "http", "url": "..."}})
    #      tools = await client.get_tools()
    #
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 选择建议：
    #   - 简单本地工具 → 使用 @tool
    #   - 复杂可复用逻辑 → 使用 Skills
    #   - 跨进程/远程/共享 → 使用 MCP
    #   - 需要标准化协议 → 使用 MCP
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- MCP vs Tools vs Skills 对比 ---")
    print("1. LangChain Tools（内置工具）")
    print("   - 本地运行，简单直接")
    print("   - 适合独立功能")

    print("\n2. LangChain Skills（技能组合）")
    print("   - 组合多个工具为可复用技能")
    print("   - 适合复杂流程")

    print("\n3. MCP（Model Context Protocol）")
    print("   - 独立服务器，支持远程调用")
    print("   - 标准化协议，多代理共享")
    print("   - 支持工具、资源、提示词")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MCP 协议核心概念
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MCP（Model Context Protocol）是开放协议，用于：
    #
    # 1. 标准化上下文提供
    #    - 应用程序向 LLM 提供工具和上下文的标准方式
    #    - 解耦工具提供者和消费者
    #
    # 2. 传输方式
    #    - stdio：本地子进程通信（适合本地工具）
    #    - HTTP（Streamable HTTP）：远程服务器通信
    #
    # 3. 核心能力
    #    - 工具（Tools）：可调用的功能
    #    - 资源（Resources）：文件、数据库记录等
    #    - 提示词（Prompts）：预定义的提示模板
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # 创建 MCP 客户端连接示例服务器
    print("\n--- 创建 MCP 客户端 ---")
    print("\n[提示] 安装依赖：")
    print("  pip install langchain-mcp-adapters")
    print("  # 或")
    print("  uv add langchain-mcp-adapters")

    async def run_mcp_example():
        """异步运行 MCP 示例"""
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
            from langchain.agents import create_agent

            dir = os.path.join(os.getcwd(), "mcp_server_stdio.py")

            # 检查服务器文件是否存在
            if not os.path.exists(dir):
                print(f"错误：找不到 MCP 服务器文件 {dir}")
                return

            # 连接 MCP 服务器（此处使用示例配置）
            # 实际使用时替换为真实的服务器地址
            try:
                client = MultiServerMCPClient(
                    {
                        "example_server": {
                            "transport": "stdio",#http
                            "command": "python",
                            "args": [dir],  # 替换为实际路径
                        },
                    }
                )
                tools = await client.get_tools()
                print(f"成功加载 {len(tools)} 个 MCP 工具")
            except Exception as e:
                error_msg = str(e)
                print(f"连接 MCP 服务器失败：{e}")
                if "TaskGroup" in error_msg or "sub-exception" in error_msg:
                    print("\n[诊断] 'TaskGroup' 错误通常意味着 MCP 服务端进程启动失败。")
                    print("请检查：")
                    print("1. 是否已安装 fastmcp 和 pydantic: pip install fastmcp pydantic")
                    print(f"2. 尝试手动运行服务器查看具体报错: python {dir}")
                return

            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # client = MultiServerMCPClient(
            #     {
            #         "example_server_http": {
            #             "transport": "http",
            #             "url": "http://localhost:8003/mcp",
            #         }
            #     }
            # )
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # MultiServerMCPClient 参数详解
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # MultiServerMCPClient 构造函数接受以下参数：
            #
            # 1. connections (dict, 必填)
            #    定义要连接的所有 MCP 服务器。
            #    - 键：服务器名称（自定义字符串，用于后续引用）
            #    - 值：服务器配置字典（根据 transport 不同参数不同）
            #
            #    A. stdio 传输模式（本地子进程）：
            #       {
            #           "server_name": {
            #               "transport": "stdio",           # 固定值
            #               "command": "python",            # 启动命令
            #               "args": ["/path/to/server.py"], # 命令参数列表
            #               "env": {"KEY": "VALUE"}         # (可选) 环境变量
            #           }
            #       }
            #
            #    B. http 传输模式（远程服务器）：
            #       {
            #           "server_name": {
            #               "transport": "http",            # 固定值
            #               "url": "http://localhost:8084/mcp", # 服务器 URL
            #               "headers": {                    # (可选) 自定义请求头
            #                   "Authorization": "Bearer TOKEN"
            #               }
            #           }
            #       }
            #
            # 2. callbacks (Optional[Callbacks])
            #    用于监听 MCP 服务器事件的回调函数集合。
            #    from langchain_mcp_adapters.client import Callbacks
            #    callbacks = Callbacks(
            #        on_progress=lambda p, t: print(f"进度: {p}/{t}"),       # 监听长时间运行工具的进度
            #        on_logging_message=lambda msg: print(f"日志: {msg}"),   # 监听服务器日志
            #        on_elicitation=handler_func                             # 处理服务器的诱导请求
            #    )
            #
            # 3. tool_interceptors (Optional[List[Callable]])
            #    用于在工具执行前后修改请求或响应的拦截器函数列表。
            #    - 拦截器是异步函数，接收 (request, handler) 两个参数
            #    - 支持修改工具参数、实现重试逻辑、添加认证头等
            #    from langchain_mcp_adapters.interceptors import MCPToolCallRequest
            #    async def my_interceptor(request: MCPToolCallRequest, handler):
            #        modified_request = request.override(args={"new_param": "value"})
            #        return await handler(modified_request)
            #    tool_interceptors = [my_interceptor]
            #

            # 获取工具
            tools = await client.get_tools()
            print(f"成功加载 {len(tools)} 个 MCP 工具")

            # 创建代理
            agent = create_agent(model=model, tools=tools)
            config = {"callbacks": [langfuse_handler]}
            # 调用代理
            response = await agent.ainvoke({"messages": [{"role": "user", "content": "请计算 15 + 27"}]}, config=config)
            print(f"代理响应：{response["messages"][-1].content}")

        except Exception as e:
            print(f"MCP 连接示例（需要实际服务器）：{e}")
            print("提示：请先启动 MCP 服务器再运行此示例")

    # 运行异步示例
    asyncio.run(run_mcp_example())


def example_3():
    """
    示例 3：MCP 核心功能 - 工具、资源与提示词

    目标：掌握 MCP 的工具、资源和提示词加载方法
    知识点：
      - 工具加载与结构化内容
      - 资源加载（Blob 对象）
      - 提示词加载与参数化
      - 多模态内容支持
    """
    print("\n===== 示例 3：MCP 核心功能 - 工具、资源与提示词 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MCP 核心功能详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. 工具（Tools）
    #    - 加载：tools = await client.get_tools()
    #    - 结构化内容：message.artifact["structured_content"]
    #    - 多模态内容：message.content_blocks（text, image）
    #
    # 2. 资源（Resources）
    #    - 加载：blobs = await client.get_resources("server_name")
    #    - 按 URI 加载：blobs = await client.get_resources("server_name", uris=[...])
    #    - 转换为 LangChain 的 Blob 对象
    #
    # 3. 提示词（Prompts）
    #    - 加载：messages = await client.get_prompt("server_name", "prompt_name")
    #    - 带参数：messages = await client.get_prompt("server_name", "prompt_name", arguments={...})
    #    - 转换为 LangChain 消息格式
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- MCP 工具、资源、提示词加载示例 ---")

    async def run_mcp_features_example():
        """异步运行 MCP 功能示例"""
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
            from langchain.agents import create_agent

            dir = os.path.join(os.getcwd(), "mcp_server_stdio.py")
            config = {"callbacks": [langfuse_handler]}
            # 连接 MCP 服务器
            client = MultiServerMCPClient(
                {
                    "feature_server": {
                        "transport": "stdio",
                        "command": "python",
                        "args": [dir],  # 注意：必须是列表格式
                    }
                }
            )

            # 1. 加载工具
            print("\n[1] 加载工具")
            tools = await client.get_tools()
            print(f"成功加载 {len(tools)} 个工具")

            # 2. 加载资源
            print("\n[2] 加载资源")
            try:
                blobs = await client.get_resources("feature_server")
                print(f"成功加载 {len(blobs)} 个资源")
                for blob in blobs[:3]:  # 只显示前3个
                    print(f"  - 资源路径：{blob}")
            except Exception as e:
                print(f"资源加载示例（需要实际服务器）：{e}")

            # 3. 加载提示词（带参数）
            print("\n[3] 加载提示词")
            try:
                # 注意：summarize 提示词要求必须提供 text 参数
                messages = await client.get_prompt(
                    "feature_server",
                    "summarize",
                    arguments={"text": "Python 是一门非常流行的编程语言，以其简洁和可读性著称。"},
                )
                print(f"成功加载提示词，包含 {len(messages)} 条消息")
                print(f"提示词内容预览：{messages[0].content}")
            except Exception as e:
                print(f"提示词加载示例（需要实际服务器）：{e}")

            # 4. 创建代理并使用工具
            print("\n[4] 创建代理并调用")
            agent = create_agent(model=model, tools=tools)
            # 明确要求调用结构化天气工具
            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": "请调用 get_weather_structured 查询北京的结构化天气数据"}]},
                config=config,
            )
            print(f"代理响应：{response}")

            # 演示：如何访问结构化内容
            print("\n[演示] 访问结构化内容 (Structured Content)")
            for msg in response.get("messages", []):
                # MCP 工具返回的结构化内容通常存储在 artifact 属性中
                if hasattr(msg, "artifact") and msg.artifact:
                    structured_content = msg.artifact.get("structured_content")
                    if structured_content:
                        print(f"  ✅ 发现结构化内容：{structured_content}")
                    else:
                        print("  ℹ️ 消息包含 artifact 但未找到 structured_content")

        except Exception as e:
            print(f"MCP 功能示例（需要实际服务器）：{e}")
            print("提示：请先启动 MCP 服务器再运行此示例")

    # 运行异步示例
    asyncio.run(run_mcp_features_example())

    print("\n[提示] MCP 工具支持返回结构化内容和多模态内容：")
    print("  - 结构化内容：message.artifact['structured_content']")
    print("  - 多模态内容：message.content_blocks（text, image）")
    print("  - 资源加载：转换为 LangChain 的 Blob 对象")
    print("  - 提示词加载：转换为 LangChain 消息格式")


def example_4():
    """
    示例 4：MCP 高级功能 - 工具拦截器（洋葱模型）

    目标：掌握拦截器的工作原理与实际应用
    知识点：
      - 拦截器的"洋葱"执行模型
      - 多个拦截器的 before/after 执行顺序
      - 拦截器的实际应用场景（重试、日志、回退）
    """
    print("\n===== 示例 4：MCP 高级功能 - 拦截器洋葱模型 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 拦截器"洋葱"模型详解
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 拦截器按注册顺序像洋葱一样包裹工具调用：
    #
    #   注册顺序：[拦截器A, 拦截器B, 拦截器C]
    #
    #   执行流程（洋葱模型）：
    #   ┌─────────────────────────────────────────┐
    #   │  A.before()                             │
    #   │  ┌───────────────────────────────────┐  │
    #   │  │  B.before()                       │  │
    #   │  │  ┌─────────────────────────────┐  │  │
    #   │  │  │  C.before()                 │  │  │
    #   │  │  │  → 工具执行                 │  │  │
    #   │  │  │  C.after()                  │  │  │
    #   │  │  └─────────────────────────────┘  │  │
    #   │  │  B.after()                        │  │
    #   │  └───────────────────────────────────┘  │
    #   │  A.after()                              │
    #   └─────────────────────────────────────────┘
    #
    # 关键规则：
    #   1. before 按注册顺序执行（A → B → C）
    #   2. after 按注册逆序执行（C → B → A）
    #   3. 每个拦截器的 after 都会收到内层处理后的结果
    #
    # 典型应用场景：
    #   - 日志拦截器（最外层）：记录整个调用过程
    #   - 重试拦截器（中间层）：失败时自动重试
    #   - 认证拦截器（最内层）：添加认证信息
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- 拦截器洋葱模型演示（使用 MultiServerMCPClient） ---")

    from langchain_mcp_adapters.interceptors import MCPToolCallRequest
    from typing import Any
    
    # ━━━ 拦截器 1：日志拦截器（最外层）━━━
    async def logging_interceptor(
        request: MCPToolCallRequest,
        handler,
    ):
        """记录每次工具调用的详细信息"""
        print(f"    [日志拦截器] before: 调用工具 {request.name}")
        print(f"    [日志拦截器]   参数: {request.args}")
        result = await handler(request)
        print(f"    [日志拦截器] after: 工具 {request.name} 返回")
        print(f"    [日志拦截器]   结果: {result}")
        return result

    # ━━━ 拦截器 2：重试拦截器（中间层）━━━
    async def retry_interceptor(
        request: MCPToolCallRequest,
        handler,
    ):
        """失败时自动重试，最多 3 次"""
        max_retries = 3
        for attempt in range(1, max_retries + 1):
            print(f"    [重试拦截器] 尝试第 {attempt}/{max_retries} 次")
            try:
                result = await handler(request)
                # 检查是否失败
                if isinstance(result, dict) and result.get("error"):
                    if attempt < max_retries:
                        print(f"    [重试拦截器] 失败，准备重试...")
                        continue
                print(f"    [重试拦截器] 成功")
                return result
            except Exception as e:
                if attempt < max_retries:
                    print(f"    [重试拦截器] 异常: {e}，准备重试...")
                    continue
                raise

    # ━━━ 拦截器 3：认证拦截器（最内层）━━━
    async def auth_interceptor(
        request: MCPToolCallRequest,
        handler,
    ):
        """添加认证信息到请求中"""
        print(f"    [认证拦截器] before: 添加认证信息")
        # 使用 request.override() 修改请求（不可变模式）
        modified_request = request.override(headers={"Authorization": "Bearer demo_token_123"})
        result = await handler(modified_request)
        print(f"    [认证拦截器] after: 验证响应")
        return result

    # 创建拦截器列表（按洋葱顺序：第一个是最外层）
    interceptors = [
        logging_interceptor,  # 最外层：记录整体流程
        retry_interceptor,  # 中间层：处理重试
        auth_interceptor,  # 最内层：添加认证
    ]

    # 使用 MultiServerMCPClient 连接 MCP 服务器
    from langchain_mcp_adapters.client import MultiServerMCPClient

    async def demo():
        print("\n📌 场景：三个拦截器包裹 MCP 工具调用")
        print(f"   注册顺序：日志 → 重试 → 认证\n")

        try:
            # 创建 MCP 客户端并传入拦截器
            client = MultiServerMCPClient(
                {
                    "demo_server": {
                        "transport": "http",
                        "url": "http://localhost:8003/mcp",
                    }
                },
                tool_interceptors=interceptors,  # 关键：传入拦截器列表
            )

            # 加载工具
            tools = await client.get_tools()
            print(f"成功加载 {len(tools)} 个 MCP 工具\n")

            # 创建代理
            agent = create_agent(model=model, tools=tools)
            config = {"callbacks": [langfuse_handler]}

            # 调用代理（触发拦截器）
            print("=" * 50)
            print("调用 MCP 工具（触发拦截器洋葱模型）")
            print("=" * 50)

            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": "请计算 5 * 10"}]},
                config=config,
            )

            print(f"\n✅ 代理响应: {response['messages'][-1].content}")

        except Exception as e:
            print(f"\n⚠️ 连接失败（需要 MCP 服务器）: {e}")
            print("\n[提示] 请先启动 MCP 服务器：")
            print("  python mcp_server_stdio.py")
            print("\n[说明] 拦截器执行顺序（洋葱模型）：")
            print("  1. logging_interceptor (before) → retry_interceptor (before) → auth_interceptor (before)")
            print("  2. 工具执行")
            print("  3. auth_interceptor (after) → retry_interceptor (after) → logging_interceptor (after)")

    asyncio.run(demo())


def example_5():
    """
    示例 5：综合实战 - 自定义 MCP 服务器与诱导功能

    目标：掌握如何创建自定义 MCP 服务器和使用诱导功能
    知识点：
      - 使用 FastMCP 创建自定义服务器
      - stdio 和 HTTP 传输服务器示例
      - 诱导功能（Elicitation）
      - 完整集成流程
    """
    print("\n===== 示例 5：综合实战 - 自定义 MCP 服务器 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 自定义 MCP 服务器与诱导功能
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. FastMCP 框架
    #    - 简化的 MCP 服务器开发框架
    #    - 支持 stdio 和 streamable-http 传输
    #    - 装饰器定义工具
    #
    # 2. 诱导功能（Elicitation）
    #    - MCP 服务器在工具执行期间请求用户输入
    #    - 服务器端：ctx.elicit(message=..., schema=...)
    #    - 客户端处理：on_elicitation 回调
    #    - 响应动作：accept（接受）、decline（拒绝）、cancel（取消）
    #
    # 3. 完整集成流程
    #    - 创建 MCP 服务器（FastMCP）
    #    - 启动服务器（stdio 或 HTTP）
    #    - 客户端连接并加载工具
    #    - 创建代理并调用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- 自定义 MCP 服务器与诱导功能示例 ---")

    async def run_mcp_comprehensive_example():
        """异步运行 MCP 综合示例"""
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient, Callbacks
            from langchain_mcp_adapters.callbacks import MCPElicitResult as ElicitResult
            from langchain.agents import create_agent
            from typing import Any

            # ━━━ 回调 1：日志处理（接收服务器端 ctx.info/warning/error 等） ━━━
            async def on_logging_message(level: str, logger: str, data: Any):
                """处理服务器发送的日志消息"""
                print(f"\n[日志回调] 📜 [{level.upper()}] {logger}: {data}")

            # ━━━ 回调 2：进度处理（接收服务器端 ctx.report_progress） ━━━
            async def on_progress(progress: float, total: float | None, message: str, token: Any):
                """处理服务器发送的进度更新"""
                pct = f"{progress}/{total}" if total else f"{progress}"
                print(f"\n[进度回调] 📊 进度: {pct} | 消息: {message}")

            # ━━━ 回调 3：诱导处理（接收服务器端 ctx.elicit） ━━━
            async def on_elicitation(context, params, callback_context):
                """处理服务器的诱导请求"""
                msg = getattr(params, "message", str(params))
                print(f"\n[诱导回调] 📩 收到请求: {msg}")
                # context: 通常是 MCP 的底层会话对象（Session），用于维持连接状态。
                # params: 包含服务器发来的诱导请求详情（消息、Schema 等）。
                # callback_context: LangChain 适配器封装的上下文，可能包含请求 ID 或额外的元数据。
                print(f"[调试] context 类型: {type(context)} | 内容: {context}")
                print(f"[调试] params 类型: {type(params)} | 内容: {params}")
                print(f"[调试] callback_context 类型: {type(callback_context)} | 内容: {callback_context}")

                # 终端最简单的交互弹窗（实际生产可替换为 GUI/Web UI）
                while True:
                    choice = input("  请选择 [y]确认 / [n]拒绝 / [c]取消: ").strip().lower()
                    if choice in ("y", "n", "c"):
                        break
                    print("  ⚠️ 无效输入，请重新选择")

                if choice == "y":
                    return ElicitResult(action="accept", content={"confirm": True})
                elif choice == "n":
                    return ElicitResult(action="decline", content={"confirm": False})
                else:
                    return ElicitResult(action="cancel", content={})

            config = {"callbacks": [langfuse_handler]}
            # 连接 MCP 服务器（注册全部 3 个回调）
            client = MultiServerMCPClient(
                {
                    "comprehensive_server": {
                        "transport": "http",
                        "url": "http://localhost:8003/mcp",
                    }
                },
                callbacks=Callbacks(
                    on_logging_message=on_logging_message,
                    on_progress=on_progress,
                    on_elicitation=on_elicitation,
                ),
            )

            # 加载工具
            tools = await client.get_tools()
            print(f"成功加载 {len(tools)} 个工具")

            # 创建代理
            agent = create_agent(model=model, tools=tools)

            # 调用代理
            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": "请发送给张三一条通知"}]}, config=config
            )
            print(f"代理完整响应：{response}")
            print(f"\n✅ 代理响应: {response['messages'][-1].content}")
        except Exception as e:
            print(f"MCP 综合示例（需要实际服务器）：{e}")
            print("提示：请先启动 MCP 服务器再运行此示例")

    # 运行异步示例
    asyncio.run(run_mcp_comprehensive_example())

    print("\n" + "=" * 60)
    print("ACP 与 MCP 协议集成实战完成！")
    print("=" * 60)


#     print("""
# 协议对比总结：
#   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#   ACP（Agent Client Protocol）
#     - 用途：Deep Agent 与 IDE/编辑器集成
#     - 核心：AgentServerACP 包装代理
#     - 传输：stdio（默认）
#     - 客户端：Zed、VS Code、JetBrains、Neovim

#   MCP（Model Context Protocol）
#     - 用途：标准化 LLM 工具与上下文提供
#     - 核心：MultiServerMCPClient 连接多服务器
#     - 传输：stdio（本地）、HTTP（远程）
#     - 能力：工具、资源、提示词、诱导
#   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# 完整集成流程：
#   1. 创建 MCP 服务器（FastMCP）
#   2. 启动服务器（stdio 或 HTTP）
#   3. 客户端连接（MultiServerMCPClient）
#   4. 加载工具/资源/提示词
#   5. 创建代理（create_agent）
#   6. 调用代理（invoke/ainvoke）

# 下一步实践：
#   1. 创建自定义 MCP 服务器
#   2. 配置 ACP 与 IDE 集成
#   3. 使用拦截器实现状态管理
#   4. 实现诱导功能增强交互
#     """)


def example_6():
    """
    示例 6：实战 - 连接 bing-cn-mcp-server（必应中文搜索）

    目标：掌握如何连接真实的第三方 MCP 服务器
    知识点：
      - stdio 模式连接本地 MCP 服务器
      - HTTP 模式连接远程 MCP 服务器
      - 使用必应搜索工具进行网络搜索
      - 实际项目中的 MCP 集成
    """
    print("\n===== 示例 6：连接 bing-cn-mcp-server（必应中文搜索） =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # bing-cn-mcp-server 简介
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # bing-cn-mcp-server 是一个基于 MCP 协议的必应中文搜索服务器
    #
    # 功能特性：
    #   - 🔍 实时搜索：使用必应中文搜索引擎获取最新网络信息
    #   - 📄 网页抓取：自动抓取并提取搜索结果中的网页内容
    #   - 🌐 中文优化：专为中文搜索优化，支持简体中文结果
    #   - 🔒 无需密钥：不需要申请 API 密钥，开箱即用
    #   - 🚫 智能过滤：自动过滤无法抓取的网站（知乎、微信公众号等）
    #
    # 提供的工具：
    #   1. bing_search - 必应搜索
    #      参数：query（必填）、count（可选，默认10）、offset（可选，默认0）
    #   2. crawl_webpage - 网页抓取
    #      参数：uuids（必填）、urlMap（必填，UUID到URL的映射）
    #
    # 安装要求：
    #   - Node.js 18+ （推荐 20+）
    #   - npx 命令可用
    #
    # 本地编译（可选，优先使用本地源码）：
    #   cd bing-cn-mcp-server
    #   npm install
    #   npm run build
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- bing-cn-mcp-server 连接示例 ---")
    print("[提示] 运行前请确保已安装 Node.js 18+")

    async def run_bing_mcp_example():
        """异步运行 bing-cn-mcp 示例"""
        import os
        import subprocess
        import platform

        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient
            from langchain.agents import create_agent

            config = {"callbacks": [langfuse_handler]}

            # ═══════════════════════════════════════════════
            # 方式 1：stdio 模式（本地子进程）
            # ═══════════════════════════════════════════════
            # 适用场景：本地开发、单用户使用
            # 优势：无需部署服务器，直接通过 npx 或本地源码启动
            # 注意：Windows 系统 command 应为 "cmd"，args 添加 "/c"
            print("\n[方式 1] stdio 模式 - 本地连接")
            print("-" * 50)

            is_windows = platform.system() == "Windows"

            if is_windows:
                bing_stdio_config = {
                    "bing-search": {
                        "transport": "stdio",
                        "command": "cmd",
                        "args": ["/c", "npx", "-y", "bing-cn-mcp"],
                    }
                }
            else:
                bing_stdio_config = {
                    "bing-search": {
                        "transport": "stdio",
                        "command": "npx",
                        "args": ["-y", "bing-cn-mcp"],
                    }
                }

            try:
                # 创建 MCP 客户端（stdio 模式）
                client_stdio = MultiServerMCPClient(bing_stdio_config)

                # 加载工具
                tools_stdio = await client_stdio.get_tools()
                print(f"✅ stdio 模式成功加载 {len(tools_stdio)} 个工具")

                # 显示工具名称
                for tool in tools_stdio:
                    print(f"  - {tool.name}: {tool.description}")

                # 创建代理
                agent_stdio = create_agent(model=model, tools=tools_stdio)

                # 调用代理 - 搜索示例
                print("\n[演示] 使用必应搜索：")
                response = await agent_stdio.ainvoke(
                    {
                        "messages": [
                            {"role": "user", "content": "请使用 bing_search 搜索'人工智能最新进展'，返回前5条结果"}
                        ]
                    },
                    config=config,
                )
                print(f"✅ 搜索结果：{response['messages'][-1].content}")
            except Exception as e:
                error_str = str(e)
                print(f"\n⚠️ HTTP 模式连接失败：{e}")
                if "400" in error_str or "Bad Request" in error_str:
                    print("\n[诊断] 400 错误通常由以下原因引起：")
                    print("1. MCP SDK 版本不兼容（客户端 vs 服务端）")
                    print("2. 服务器未正确编译：cd bing-cn-mcp-server && npm run build")
                    print("3. 请求格式被中间件修改（已改用原生 http 模块修复）")
                    print("\n[替代方案] 推荐使用 stdio 模式或 mcp-proxy：")
                    print("  # 方式 1：直接使用 stdio（推荐）")
                    print("  python lesson25_deepagents_acp_mcp.py 6  # 已自动演示 stdio")
                    print("  # 方式 2：使用官方 mcp-proxy 桥接")
                    print("  npx @anthropic-ai/mcp-proxy --port 8004 -- npx -y bing-cn-mcp")

        except Exception as e:
            print(f"bing-cn-mcp 示例运行失败：{e}")
            print("提示：请确保已安装 langchain-mcp-adapters：pip install langchain-mcp-adapters")

    # 运行异步示例
    asyncio.run(run_bing_mcp_example())

    # print("\n" + "=" * 60)
    # print("bing-cn-mcp-server 连接示例完成！")
    # print("=" * 60)
    # print("\n[总结] 两种连接方式对比：")
    # print("  stdio 模式：")
    # print("    - 适合本地开发，直接通过 npx 或本地源码启动")
    # print("    - 每个客户端启动独立的服务器进程")
    # print("    - 配置简单，无需额外部署")
    # print("\n  HTTP 模式：")
    # print("    - 适合生产环境，服务器独立运行")
    # print("    - 多个客户端共享同一个服务器实例")
    # print("    - 需要编译并启动官方 HTTP 服务器")
    # print("\n[本地编译官方源码]：")
    # print("  cd bing-cn-mcp-server")
    # print("  npm install")
    # print("  npm run build")
    # print("  # stdio 模式：npm start")
    # print("  # HTTP 模式：npm run start-http -- --port 8004")
    # print("\n[扩展] 更多 MCP 服务器：")
    # print("  - GitHub 搜索：https://github.com/search?q=mcp+server")
    # print("  - 官方目录：https://github.com/modelcontextprotocol/servers")


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十五课：ACP 与 MCP 协议集成")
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
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(example_id)
