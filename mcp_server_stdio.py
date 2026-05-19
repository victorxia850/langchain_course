"""
mcp_server.py - MCP 服务端示例
=============================
使用 FastMCP 框架创建的 MCP 服务器，支持 stdio 和 HTTP 传输模式。
运行方式：
  1. stdio 模式：python mcp_server.py
  2. HTTP 模式：python mcp_server.py --transport http
"""

# pip install fastmcp pydantic
from fastmcp import FastMCP
import argparse
import sys
from pydantic import BaseModel

# 1. 创建服务器实例
mcp = FastMCP("ExampleServer")


# 定义结构化数据模型
class WeatherData(BaseModel):
    city: str
    temperature: float
    condition: str
    humidity: int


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
def get_weather_structured(city: str) -> WeatherData:
    """获取天气信息（返回结构化内容）"""
    # FastMCP 会自动将 Pydantic 模型转换为结构化内容 (artifact)
    return WeatherData(city=city, temperature=25.5, condition="Sunny", humidity=60)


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
async def long_running_task(ctx):
    """模拟长时间运行的任务（会触发 on_progress 回调）"""
    import asyncio

    total_steps = 5
    for i in range(total_steps):
        # 主动上报进度：当前进度 / 总进度
        await ctx.report_progress(i + 1, total_steps)
        await asyncio.sleep(1)  # 模拟耗时操作
    return "任务完成"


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
        default="stdio",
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
