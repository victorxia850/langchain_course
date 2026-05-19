# LangChain 系统性自学课程大纲

## 课程目标
完成本课程后，学员将能够：
- **熟练掌握 LangChain**：构建高级 AI 应用，包括 RAG、Agent、多代理系统
- **精通 LangGraph**：使用图 API 和函数式 API 构建复杂的状态化工作流
- **熟练使用 Deep Agents**：利用深度代理框架进行数据分析和深度研究

---

## 第一阶段：基础入门（1-2 周）

### 模块 1.1：环境搭建与快速入门
- LangChain 生态系统概述
- 安装配置（使用`pip install langchain`或`uv sync`导入项目所有依赖
- 第一个 Hello World 应用
- 基础 LLM 调用与消息格式
- 流式输出基础

### 模块 1.2：核心组件 - 模型与消息
- Chat Models 与 LLM Models 的区别
- Message 类型：HumanMessage、AIMessage、SystemMessage
- 模型选择与配置
- 结构化输出（Structured Output）
- 工具调用基础（Tool Calling）

### 模块 1.3：核心组件 - 工具（Tools）
- 工具定义与装饰器
- 内置工具与自定义工具
- 工具错误处理
- 工具流式输出

### 模块 1.4：核心组件 - 提示词工程
- 静态提示词模板
- 动态提示词
- 前后模型钩子（Pre/Post-model hooks）
- 中间件系统（Middleware）

---

## 第二阶段：LangChain 核心应用（2-3 周）

### 模块 2.1：Agent 基础
- Agent 概念与架构
- `create_agent` API 使用
- ReAct Agent 模式
- Agent 状态管理

### 模块 2.2：RAG 系统构建
- **语义搜索引擎构建**
  - PDF 文档处理
  - 嵌入模型集成
  - 向量存储配置
  - 检索器设计
- **RAG Agent 实现**
  - 检索增强生成流程
  - 自定义 RAG Agent（LangGraph 实现）
  - 检索优化策略

### 模块 2.3：数据库交互 - SQL Agent
- SQL Agent 架构
- 数据库连接与安全
- 人类介入审核（Human-in-the-loop）
- **自定义 SQL Agent**（LangGraph 原生实现）

### 模块 2.4：语音 Agent
- 语音输入输出处理
- 实时交互设计
- 音频流处理

### 模块 2.5：上下文工程（Context Engineering）
- 静态运行时上下文
- 动态运行时上下文（State）
- 跨对话上下文（Store）
- 可变性与生命周期管理

---

## 第三阶段：记忆系统（1-2 周）

### 模块 3.1：记忆概念与架构
- 短期记忆（线程作用域）
  - 对话历史
  - 会话内状态
- 长期记忆（跨线程）
  - 语义记忆
  - 情景记忆
  - 程序性记忆

### 模块 3.2：记忆实现
- Profile vs. Collection 方法
- 热路径写入 vs. 后台写入
- 记忆持久化与检索
- 记忆在 Agent 中的应用

### 模块 3.3：长期记忆实践
- 用户画像构建
- 集合管理
- 跨会话上下文维护

---

## 第四阶段：LangGraph 深度掌握（2-3 周）

### 模块 4.1：LangGraph 基础
- 图 API 核心概念
  - 节点（Nodes）与边（Edges）
  - 状态图（StateGraph）
  - 消息图（MessageGraph）
- 函数式 API
  - 单函数代理构建
  - 入口函数设计
- 思考方式：Thinking in LangGraph

### 模块 4.2：图的高级用法
- 子图（Subgraphs）
  - 图嵌套与隔离
  - 子图状态传递
- 时间旅行（Time Travel）
  - 状态快照
  - 状态回滚与重放
- 中断机制（Interrupts）HITL

### 模块 4.3：持久化与流式
- 检查点系统（Checkpointer）
  - 状态持久化
  - 内存添加与管理
- 流式输出
  - 事件流
  - 实时更新
- 图执行前端集成

### 模块 4.4：LangGraph 实战
- **自定义 RAG Agent**
  - 使用 LangGraph 原语构建
  - 细粒度控制检索流程
- **自定义 SQL Agent**
  - 最大灵活性的数据库交互

---

## 第五阶段：多代理系统（2-3 周）

### 模块 5.1：多代理架构模式
- 子代理（Subagents）
  - 个人助理案例
  - 代理分解与委托
- 异步子代理
  - 并行执行
  - 异步状态管理

### 模块 5.2：代理交接（Handoffs）
- **客户支持工作流**
  - 代理状态转换
  - 多阶段处理流程
- 代理间协调

### 模块 5.3：路由器（Router）
- **多源知识库**
  - 查询路由到专用代理
  - 动态路由决策
- 路由策略优化

### 模块 5.4：工具系统（Tools）
- **SQL 助理案例**
  - 渐进式技能加载
  - 按需上下文加载
- 工具注册与管理

### 模块 5.5：自定义工作流
- 代理与自定义流程混合
- 复杂业务逻辑实现

---

## 第六阶段：Deep Agents 框架（2-3 周）

### 模块 6.1：Deep Agents 入门
- **Lesson 20: Deep Agents 概述**
  - create_deep_agent API 详解
  - 与 create_agent 的区别
  - 内置工具：文件系统（ls/read/write/edit_file）
  - 内置规划：write_todos 任务分解
  - 内置子代理：task 工具委托
  - 综合实战：完整研究工作流程

### 模块 6.2：Backend 系统
- **Lesson 21: Backend 配置与选择**
  - StateBackend：临时状态存储
  - FilesystemBackend：本地文件持久化
  - StoreBackend：跨线程长期记忆
  - SandboxBackend：沙箱隔离执行
  - Backend 对比表和选择指南
  - 组合使用模式

### 模块 6.3：子代理与技能系统
- **Lesson 22: subagents、task、详解**
  - subagents 预定义子代理配置
  - task 工具临时委托
  - subagents vs task 对比
  - 组合使用模式
  - 综合实战：多代理协作系统

### 模块 6.4：Skills系统
- **Lesson 23: Skills 技能系统详解与 backend**
  - skills 技能详解
  - backend配合
  - 综合实战：个性化助手
### 模块 6.5：permissions、记忆系统和interrupt_on
- **Lesson 24: permissions、memory、interrupt_on、HITL**
  - permissions详解
  - memory 参数详解
  - 短期记忆 vs 长期记忆
  - 记忆文件格式和管理
  - interrupt_on 人类介入机制
  - 综合实战： Agent 系统

### 模块 6.6：ACP 与 MCP 协议集成
- **Lesson 25: ACP 与 MCP 协议实践**
  - **ACP（Agent Client Protocol）**
    - ACP 协议概述与应用场景
    - `AgentServerACP` 服务器实现
    - stdio 通信模式
    - IDE 集成配置（Zed/VS Code/JetBrains/Neovim）
  - **MCP（Model Context Protocol）**
    - MCP 协议概述与核心概念
    - `langchain-mcp-adapters` 库安装与配置
    - `MultiServerMCPClient` 使用详解
    - 传输协议：stdio（本地）、HTTP（远程）
    - MCP vs Tools vs Skills 对比分析
  - **MCP 核心功能**
    - 工具加载与结构化内容处理
    - 资源（Resources）加载与 Blob 对象
    - 提示词（Prompts）加载与参数化
    - 多模态内容支持（图片、文本等）
  - **MCP 高级功能**
    - 工具拦截器（Tool Interceptors）
    - 拦截器"洋葱模型"执行机制
    - 拦截器应用场景：日志、重试、认证
    - 回调系统（Callbacks）：日志、进度、诱导
    - 诱导功能（Elicitation）：服务器请求用户输入
  - **综合实战**
    - 自定义 MCP 服务器开发（FastMCP）
    - 完整集成流程：服务器 → 客户端 → 代理
    - ACP + MCP 组合使用模式

---

## 第七阶段：可观测性、测试与部署（2-3 周）
### 模块 7.1 & 7.2：Langfuse 可观测性与测试评估（Lesson 26）
- **代码集成（Python 侧）**
  - 安装配置与环境变量（`LANGFUSE_*`）
  - `CallbackHandler` 注入与自动追踪（Tracing）
  - 手动记录用户反馈、评分与标签
- **平台操作（Langfuse UI 侧）**
  - Trace 查看、过滤与时间线分析
  - Span 展开、延迟瓶颈与调用链定位
  - Token 消耗与成本监控面板
  - Prompt 版本管理与在线对比

---


## 第八阶段：Agent Chat UI

### Agent Chat UI
- 安装和使用
- 课程总结
