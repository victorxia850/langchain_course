"""
mcp_server.py - MCP 服务端示例
=============================
使用 FastMCP 框架创建的 MCP 服务器，支持 stdio 和 HTTP 传输模式。
运行方式：
  1. stdio 模式：python mcp_server.py
  2. HTTP 模式：python mcp_server.py --transport http
"""

# pip install fastmcp
from fastmcp import FastMCP, Context
from pydantic import BaseModel, Field
import argparse
import sys
import asyncio

# 1. 创建服务器实例
mcp = FastMCP("ExampleServerHttp")


# 定义诱导请求的 Pydantic 模型
# ⚠️ FastMCP 限制：使用 BaseModel 时，标题和描述必须定义在 Field 中，不能传给 elicit() 的参数
class ConfirmSchema(BaseModel):
    confirm: bool = Field(title="确认发送", description="是否确认发送此通知？")


# 2. 定义工具（使用装饰器）
@mcp.tool()
def add(a: int, b: int) -> int:
    """加法运算工具"""
    return a + b


@mcp.tool()
async def get_weather(city: str) -> str:
    """获取天气信息"""
    # 实际应用中可调用天气 API
    return f"{city} 的天气：晴，25°C"


@mcp.tool()
async def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        # 注意：实际生产环境中应使用更安全的计算方式
        result = eval(expression)
        return f"计算结果：{result}"
    except Exception as e:
        return f"计算错误：{str(e)}"


@mcp.tool()
async def send_notification(ctx: Context, recipient: str) -> str:
    """发送通知（演示 MCP 诱导、日志与进度功能）"""
    print(f"[服务器] 准备向 {recipient} 发送通知，触发诱导请求...")
    #     ctx: Context 就是当前工具调用的运行时上下文。

    # 在 MCP（Model Context Protocol）和 FastMCP 框架中，它不仅仅是一个“上下文”，更是一个工具与客户端交互的控制接口。它让工具在执行过程中能够感知环境、报告状态、甚至向客户端“提问”。

    # 结合你代码中的用法，ctx 主要提供以下核心能力：

    # 能力	方法	作用	对应客户端回调
    # 进度报告	ctx.report_progress()	向客户端报告长任务进度（如 0.25 → 0.75 → 1.0）	on_progress
    # 诱导交互	ctx.elicit()	向客户端发起确认请求，等待用户反馈（如“是否确认发送？”）	on_elicitation
    # 日志推送	ctx.info() / ctx.warning() / ctx.error()	向客户端发送结构化日志	on_logging_message
    # 资源读取	ctx.read_resource()	读取 MCP 服务器定义的资源（如配置、数据）	-
    # LLM 采样	ctx.sample()	向客户端的 LLM 发起采样请求（高级用法）	-
    # 💡 为什么需要它？
    # 如果没有 ctx，工具只能是一个纯计算函数（输入 → 输出）。有了 ctx，工具就变成了交互式节点：

    # 可以分阶段反馈（进度条）
    # 可以请求人类决策（诱导确认）
    # 可以向外输出日志（调试/审计）
    await ctx.info("调用mcp工具开始")
    # 1. 发送进度更新
    await ctx.report_progress(progress=0.25, message="正在验证收件人地址...")
    await asyncio.sleep(0.5)

    # 2. 触发诱导：向客户端请求用户确认（FastMCP 使用 response_type 参数）
    # ⚠️ 注意：使用 BaseModel 时，不能传 response_title/response_description，它们已定义在 Field 中
    result = await ctx.elicit(
        message=f"确认向 {recipient} 发送通知吗？",
        response_type=ConfirmSchema,
    )
    await ctx.info("恢复")
    # 3. 继续进度
    await ctx.report_progress(progress=0.75, message=f"处理用户响应{result}")
    await asyncio.sleep(0.5)

    # 4. 根据诱导结果执行（处理 accept / decline / cancel 三种情况）
    if result.action == "accept":
        is_confirmed = result.data.confirm if hasattr(result.data, "confirm") else result.data.get("confirm")
        if is_confirmed:
            await ctx.report_progress(progress=1.0, message="发送完成")
            return f"✅ 通知已成功发送给 {recipient}"
        return f"⛔ 用户确认不发送"
    elif result.action == "decline":
        return f"🚫 用户拒绝了发送通知的请求"
    elif result.action == "cancel":
        return f"⏸️ 用户取消了发送通知的操作"
    return f"❓ 未知操作结果"


# 3. 定义资源（可选）
@mcp.resource("config://settings")
def get_settings() -> str:
    """获取配置信息"""
    return "App Version: 1.0.0\nDebug Mode: False"


@mcp.resource("data://users")
async def get_users() -> str:
    """获取用户列表"""
    return "User1, User2, User3"


# 4. 定义提示词（可选）
@mcp.prompt()
def summarize(text: str) -> str:
    """总结提示词"""
    return f"请总结以下内容：\n{text}"


@mcp.prompt()
def code_review(language: str, code: str) -> str:
    """代码审查提示词"""
    return f"请审查以下 {language} 代码：\n{code}"


# 5. 启动服务器
def main():
    """解析命令行参数并启动服务器"""
    parser = argparse.ArgumentParser(description="MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="http",
        help="传输模式：stdio（默认）或 http",
    )
    args = parser.parse_args()

    print(f"启动 MCP 服务器，传输模式：{args.transport}")

    if args.transport == "stdio":
        # stdio 传输模式（默认）
        mcp.run(transport="stdio")
    elif args.transport == "http":
        # HTTP 传输模式（Streamable HTTP）
        mcp.run(transport="streamable-http", host="0.0.0.0", port=8003)


if __name__ == "__main__":
    main()
