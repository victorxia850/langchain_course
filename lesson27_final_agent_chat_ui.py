"""
LangChain UI - Agent Chat UI
=============================
第二十七课：LangChain Agent Chat UI
模块：8
短标题：LangChain UI
目标：学习使用 LangChain 官方开源的 Agent 对话界面
知识点：
  - LangChain UI 概述与核心特性
  - 安装与快速启动
  - 配置与连接 Agent
  - 使用示例与交互流程
  - 自定义界面与高级功能
"""

# 注意：本课主要讲解 LangChain Agent Chat UI 的使用方法
# 代码示例以配置和启动说明为主，实际运行需要 Node.js 环境


def example_1():
    """
    示例 1：LangChain UI 概述与核心特性

    目标：了解 LangChain Agent Chat UI 是什么，能做什么
    知识点：
      - 核心定位：基于 Next.js 的开源对话界面
      - 核心能力：实时聊天、工具调用可视化、时间旅行调试、状态分叉
      - 兼容性：无缝对接 create_agent 创建的 Agent
      - 扩展性：支持生成式 UI，代码开源可自由定制
    """
    print("\n===== 示例 1：LangChain UI 概述与核心特性 =====")

    print("""
📖 LangChain Agent Chat UI 简介
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

核心定位：
  • 基于 Next.js 的开源对话界面
  • 专为 LangChain Agent 设计
  • 提供低代码的交互体验

核心能力：
  ✅ 实时聊天：与 Agent 进行自然语言对话
  ✅ 工具调用可视化：自动渲染工具调用过程和结果
  ✅ 时间旅行调试 (Time-Travel Debugging)：回溯和重放对话历史
  ✅ 状态分叉 (State Forking)：从任意对话节点创建新分支
  ✅ 中断线程可视化与交互

兼容性：
  • 无缝对接使用 create_agent 创建的 Agent
  • 支持本地运行或部署环境（如 LangSmith）
  • 自动解析并渲染工具调用及结果消息

扩展性：
  • 开箱即用渲染工具调用及结果消息
  • 支持生成式 UI（Generative UI）
  • 代码开源，可自由定制界面

官方仓库：https://github.com/langchain-ai/agent-chat-ui
托管版本：https://agentchat.vercel.app
官方文档：https://docs.langchain.com/oss/python/langchain/ui
    """)

    print("示例 1 演示完成！")
    print("=" * 60)


def example_2():
    """
    示例 2：安装与快速启动

    目标：掌握 LangChain UI 的安装和启动方法
    知识点：
      - 方式一：托管版（最快）
      - 方式二：本地开发（脚手架）
      - 方式三：克隆官方仓库
    """
    print("\n===== 示例 2：安装与快速启动 =====")

    print("""
🚀 方式一：托管版（最快，推荐新手）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
直接访问：https://agentchat.vercel.app

无需安装，打开浏览器即可使用。
输入 Agent 部署地址或本地服务地址即可连接。


🚀 方式二：本地开发 - 使用脚手架（推荐）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. 创建项目
npx create-agent-chat-app --project-name my-chat-ui

# 2. 进入项目目录
cd my-chat-ui

# 3. 安装依赖
pnpm install

# 4. 启动开发服务器
pnpm dev

访问 http://localhost:3000 即可使用 UI


🚀 方式三：克隆官方仓库（适合二次开发）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. 克隆仓库
git clone https://github.com/langchain-ai/agent-chat-ui.git

# 2. 进入目录
cd agent-chat-ui

# 3. 安装依赖
pnpm install

# 4. 启动开发服务器
pnpm dev

访问 http://localhost:3000 即可使用 UI


📝 前置要求：
  • Node.js 18+
  • pnpm (推荐) 或 npm/yarn
  • 已部署的 LangChain Agent 服务
    """)

    print("示例 2 演示完成！")
    print("=" * 60)


def example_3():
    """
    示例 3：配置与连接 Agent

    目标：学会如何配置 UI 以连接自己的 Agent
    知识点：
      - Graph ID 配置
      - Deployment URL 配置
      - LangSmith API Key（可选）
      - 自动行为与验证
    """
    print("\n===== 示例 3：配置与连接 Agent =====")

    print("""
🔧 配置步骤：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

启动 UI 后，在界面配置面板中填写以下参数：

1️⃣ Graph ID（图 ID）
──────────────────────────────────────
输入你的 Agent 图名称。

获取方式：查看 langgraph.json 文件中的 graphs 字段

示例 langgraph.json：
{
  "graphs": {
    "my_agent": "./agent.py:build_agent"
  }
}

则 Graph ID 为：my_agent


2️⃣ Deployment URL（部署 URL）
──────────────────────────────────────
输入 Agent 服务端点地址。

本地开发：http://localhost:2024
生产环境：https://your-domain.com/api

注意：确保 Agent 服务已启动并可访问


3️⃣ LangSmith API Key（可选）
──────────────────────────────────────
如果不是本地部署，需要填写 API Key 用于鉴权。

获取方式：
1. 访问 https://smith.langchain.com
2. 登录账户
3. 在 Settings > API Keys 中创建


✅ 配置完成后：
  • UI 会自动拉取 Agent 的中断线程
  • 显示可用的对话线程列表
  • 可以直接开始对话


📋 配置示例：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Graph ID:          my_customer_agent
Deployment URL:    http://localhost:2024
LangSmith API Key: lsv2_pt_xxxxxxxxxxxx (可选)


🔌 除了 langgraph-cli，还有哪些方式可以创建 Agent 服务地址？
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

除了使用 langgraph-cli (langgraph dev/up)，还有以下几种方式：


方式 1：使用 FastAPI 直接部署（推荐，灵活）
──────────────────────────────────────
# agent_server.py
from fastapi import FastAPI
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.api import create_langgraph_server

@tool
def search_database(query: str) -> str:
    '搜索数据库'
    return f"搜索结果: {query}"

# 创建 Agent
agent = create_agent(
    model="gpt-4",
    tools=[search_database],
    system_prompt="你是一个数据库查询助手"
)

# 创建 LangGraph 服务器
app = create_langgraph_server(
    agent,
    path="/invoke",
    config={"configurable": {"thread_id": "default"}}
)

# 启动服务
# uvicorn agent_server:app --host 0.0.0.0 --port 2024

# UI 配置：
# Deployment URL: http://localhost:2024
# Graph ID: agent (或你在 create_langgraph_server 中指定的名称)


方式 2：使用 Flask 部署（轻量级）
──────────────────────────────────────
# flask_agent.py
from flask import Flask, request, jsonify
from langchain.agents import create_agent

app = Flask(__name__)

agent = create_agent(
    model="gpt-4",
    tools=[],
    system_prompt="你是一个助手"
)

@app.route("/invoke", methods=["POST"])
def invoke_agent():
    data = request.json
    messages = data.get("messages", [])
    result = agent.invoke({"messages": messages})
    return jsonify({"messages": result["messages"]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=2024)

# 启动：python flask_agent.py
# UI 配置：http://localhost:2024


方式 3：使用 LangGraph Platform Cloud（托管，最简单）
──────────────────────────────────────
# 无需本地部署，直接使用 LangChain 官方托管服务

1. 在 LangSmith 中创建 Deployment
2. 上传你的 agent.py 和 langgraph.json
3. 获取云端 URL

# UI 配置：
# Deployment URL: https://api.langchain.com/v1/deployments/your-deployment-id
# Graph ID: your_agent_name
# LangSmith API Key: 必填


方式 4：使用 Docker 自定义部署（完整实战）
──────────────────────────────────────
📁 项目结构
my-agent/
├── agent_server.py      # FastAPI 服务代码
├── requirements.txt     # Python 依赖
├── .env                 # 环境变量（API Key 等）
├── Dockerfile           # 镜像构建文件
└── docker-compose.yml   # (推荐) 一键编排


📝 步骤 1：创建 agent_server.py
──────────────────────────────────────
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(title="LangChain Agent Server")

@tool
def search_db(query: str) -> str:
    '模拟数据库搜索'
    return f"搜索结果: {query}"

model = init_chat_model("gpt-4", model_provider="openai")
agent = create_react_agent(model, [search_db])

class ChatRequest(BaseModel):
    messages: list[dict]

@app.post("/invoke")
async def invoke(req: ChatRequest):
    try:
        result = agent.invoke({"messages": req.messages})
        return {"messages": result["messages"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


📝 步骤 2：创建 requirements.txt
──────────────────────────────────────
fastapi==0.155.0
uvicorn==0.34.0
langchain==0.3.0
langchain-openai==0.3.0
langgraph==0.2.0
python-dotenv==1.0.0
pydantic==2.10.0


📝 步骤 3：创建 .env
──────────────────────────────────────
OPENAI_API_KEY=sk-xxxxx
OPENAI_BASE_URL=https://api.openai.com  # 兼容接口可替换


📝 步骤 4：创建 Dockerfile
──────────────────────────────────────
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 2024
CMD ["uvicorn", "agent_server:app", "--host", "0.0.0.0", "--port", "2024"]


📝 步骤 5：创建 docker-compose.yml (强烈推荐)
──────────────────────────────────────
version: '3.8'
services:
  agent-server:
    build: .
    ports:
      - "2024:2024"
    env_file:
      - .env
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:2024/docs"]
      interval: 30s
      timeout: 10s
      retries: 3


🐳 步骤 6：构建与运行
──────────────────────────────────────
# 方式 A：使用 docker-compose (推荐，一行命令)
docker-compose up -d --build

# 方式 B：手动构建运行
docker build -t my-agent-server .
docker run -d --name agent -p 2024:2024 --env-file .env my-agent-server


🧪 步骤 7：验证服务
──────────────────────────────────────
# 查看运行日志
docker logs -f agent

# 访问 Swagger 自动文档
open http://localhost:2024/docs

# 手动调用测试
curl -X POST http://localhost:2024/invoke \\
  -H "Content-Type: application/json" \\
  -d '{"messages": [{"role": "user", "content": "你好"}]}'


🔗 UI 配置
──────────────────────────────────────
Deployment URL: http://localhost:2024
Graph ID: agent (或留空，取决于 UI 版本)


方式 5：使用 Serverless 部署（AWS Lambda / Vercel Functions）
──────────────────────────────────────
# vercel_function/api/agent.py
from langchain.agents import create_agent
import json

agent = create_agent(model="gpt-4", tools=[])

def handler(event, context):
    body = json.loads(event["body"])
    messages = body.get("messages", [])
    result = agent.invoke({"messages": messages})

    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"messages": result["messages"]})
    }

# UI 配置：
# Deployment URL: https://your-project.vercel.app/api/agent


📊 方式对比：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
方式              | 难度 | 灵活性 | 适用场景
──────────────────┼──────┼────────┼────────────────
langgraph-cli     | ⭐   | ⭐⭐⭐   | 本地开发、快速原型
FastAPI           | ⭐⭐  | ⭐⭐⭐⭐⭐| 生产环境、自定义需求
Flask             | ⭐⭐  | ⭐⭐⭐   | 简单项目、轻量级
LangGraph Cloud   | ⭐   | ⭐⭐    | 快速上线、不想运维
Docker            | ⭐⭐⭐ | ⭐⭐⭐⭐ | 容器化部署、微服务
Serverless        | ⭐⭐⭐ | ⭐⭐⭐   | 弹性伸缩、按需付费
    """)

    print("示例 3 演示完成！")
    print("=" * 60)


def example_4():
    """
    示例 4：使用示例与交互流程

    目标：掌握 LangChain UI 的实际使用方法
    知识点：
      - 启动服务与建立连接
      - 开始对话
      - 工具调用可视化
      - 中断处理
    """
    print("\n===== 示例 4：使用示例与交互流程 =====")

    print("""
💬 完整使用流程：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

步骤 1：启动 Agent 服务
──────────────────────────────────────
# 确保你的 LangChain Agent 已部署并运行
# 本地开发通常运行在 http://localhost:2024


步骤 2：启动 UI 并建立连接
──────────────────────────────────────
# 启动 UI（如果还没启动）
pnpm dev

# 浏览器访问 http://localhost:3000
# 在配置面板填写 Graph ID、Deployment URL、API Key


步骤 3：开始对话
──────────────────────────────────────
连接成功后，在聊天框输入自然语言指令：

示例对话：
  用户: "帮我查询订单 ORD-2026-002 的状态"

  UI 会自动显示：
  ┌─────────────────────────────────┐
  │ 🤖 Agent: 正在查询订单信息...     │
  │ 🔧 工具调用: order_lookup        │
  │    参数: {order_id: "ORD-..."}   │
  │ 📊 结果: 订单状态 - 处理中        │
  │ 🤖 Agent: 您的订单正在处理中...   │
  └─────────────────────────────────┘


步骤 4：查看工具调用过程
──────────────────────────────────────
UI 会自动渲染：
  ✓ 工具调用过程与参数
  ✓ 工具执行结果
  ✓ Agent 的思考和推理过程
  ✓ 最终回复


步骤 5：处理中断 (Interrupts)
──────────────────────────────────────
如果 Agent 需要用户确认或额外信息：
  • UI 会显示中断提示
  • 提供输入框让用户补充信息
  • 支持继续执行或取消操作


💡 实用技巧：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  • 多线程管理：左侧面板可创建和管理多个对话线程
  • 历史回溯：使用的时间旅行功能查看历史对话
  • 状态分叉：右键点击任意消息创建新分支
  • 调试模式：开启详细日志查看完整执行链
    """)

    print("示例 4 演示完成！")
    print("=" * 60)


def example_5():
    """
    示例 5：自定义界面与高级功能

    目标：学习如何自定义 UI 和使用高级功能
    知识点：
      - 隐藏特定消息类型
      - 自定义消息显示逻辑
      - 生成式 UI
      - 部署到生产环境
    """
    print("\n===== 示例 5：自定义界面与高级功能 =====")

    print("""
🎨 自定义界面：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1️⃣ 隐藏特定消息类型
──────────────────────────────────────
编辑前端代码，修改消息渲染逻辑：

// 在 components/chat-message.tsx 中
const shouldHideMessage = (message: Message) => {
  // 隐藏工具调用的中间结果
  if (message.type === 'tool_result' && message.hidden) {
    return true;
  }
  return false;
};


2️⃣ 自定义消息样式
──────────────────────────────────────
修改主题和样式：

// 在 app/globals.css 中
:root {
  --primary-color: #4F46E5;
  --bg-color: #F9FAFB;
  --message-bg: #FFFFFF;
}

// 自定义工具调用卡片
.tool-call-card {
  border-left: 3px solid var(--primary-color);
  padding: 12px;
  background: #F3F4F6;
}


3️⃣ 生成式 UI (Generative UI)
──────────────────────────────────────
让 Agent 动态生成 UI 组件：

# 在 Agent 中返回结构化数据
from langchain_core.messages import ToolMessage

def my_tool(query: str) -> str:
    result = fetch_data(query)
    # 返回可渲染的 JSON 格式
    return json.dumps({
        "type": "chart",
        "data": result,
        "config": {"type": "bar", "title": "销售数据"}
    })

UI 会根据返回类型自动渲染对应组件


🚀 部署到生产环境：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

方式 1：Vercel（推荐，最简单）
──────────────────────────────────────
# 1. 将代码推送到 GitHub
git push

# 2. 在 Vercel 导入项目
# 3. 设置环境变量
VERCEL_ENV=production
NEXT_PUBLIC_AGENT_URL=https://your-agent-api.com

# 4. 部署
vercel --prod


方式 2：Docker 部署
──────────────────────────────────────
# Dockerfile
FROM node:18-alpine
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build
EXPOSE 3000
CMD ["npm", "start"]

# 构建和运行
docker build -t agent-chat-ui .
docker run -p 3000:3000 agent-chat-ui


方式 3：自托管 (Node.js)
──────────────────────────────────────
# 构建
npm run build

# 启动生产服务器
npm start

# 或使用 PM2 管理进程
pm2 start npm --name "agent-chat" -- start


📚 进阶资源：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  • 官方文档：https://docs.langchain.com/oss/python/langchain/ui
  • GitHub 仓库：https://github.com/langchain-ai/agent-chat-ui
  • 在线演示：https://agentchat.vercel.app
  • 自定义指南：参考仓库中的 Hiding Messages in the Chat 文档
    """)

    print("示例 5 演示完成！")
    print("=" * 60)


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十七课：LangChain Agent Chat UI")
    print("模块 8 | 短标题：LangChain UI")
    print("=" * 60)

    examples = {1: example_1, 2: example_2, 3: example_3, 4: example_4, 5: example_5}

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(example_id)
