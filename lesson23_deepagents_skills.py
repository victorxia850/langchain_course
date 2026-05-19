"""
Deep Agents Skills 技能系统详解
================================
第二十三课：Skills 完整指南
模块：6.3
短标题：Skills 技能系统详解
目标：深入掌握 Skills 系统，包括 SKILL.md 格式、渐进式披露机制、技能加载和实战应用
知识点：
  - Skills 系统核心概念和设计理念
  - SKILL.md 文件格式详解（Frontmatter + Instructions）
  - 渐进式披露三阶段（Match → Read → Execute）
  - 不同 Backend 的技能加载方式
  - 实战：创建专业领域技能库
"""

import os
from typing import Any

from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 核心导入：deepagents 包的 Skills 相关组件
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.backends.utils import create_file_data

load_dotenv()
langfuse_handler = CallbackHandler()

# https://skills.sh/
# https://skillhub.cn/
# https://clawhub.ai/
# ══════════════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════════════

# #"""
#

# 目标：理解 Skills 的设计理念和核心机制
# 知识点：
#   - 什么是 Skills
#   - 为什么需要 Skills
#   - Skills 的使用场景
# #"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 什么是 Skills？
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Skills（技能）是 Deep Agents 中提供专门工作流和领域知识的
# 可重用代理能力。
#
#
# Skills 本质是：
#   1. 结构化的知识文档（SKILL.md）
#   2. 可选的支持文件（脚本、模板、参考文档）
#   3. 按需加载的机制（渐进式披露）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 为什么需要 Skills？
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 问题场景：
#   ❌ 大型领域知识直接放入系统提示
#      - 占用大量 token
#      - 启动慢
#      - 很多知识可能用不到
#
#   ✅ 使用 Skills 组织知识
#      - 按需加载
#      - 节省 token
#      - 支持大型知识库
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Skills 的典型使用场景
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ Skills 适用场景                                                          │
# ├─────────────────────────────────────────────────────────────────────────┤
# │ ✅ 大型文档库查询                                                        │
# │    - 框架官方文档（LangChain、LangGraph）                               │
# │    - API 参考手册                                                        │
# │    - 技术规格说明                                                        │
# │                                                                         │
# │ ✅ 专业领域工作流                                                        │
# │    - 数据分析流程                                                        │
# │    - 代码审查规范                                                        │
# │    - 医疗诊断流程                                                        │
# │    - 法律文档处理                                                        │
# │                                                                         │
# │ ✅ 可扩展能力                                                            │
# │    - 多语言支持                                                          │
# │    - 特定格式报告生成                                                    │
# │    - 自定义工具使用规范                                                  │
# │                                                                         │
# │ ❌ 不适用场景                                                            │
# │    - 小型、通用性知识（直接放入系统提示）                                │
# │    - 始终需要的上下文（不适合 Skills）                                  │
# │    - 用户偏好设置（不适合 Skills）                                      │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Skills 目录结构
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# skills/
# ├── langgraph-docs/
# │   └── SKILL.md              # 必需：技能指令
# ├── arxiv-search/
# │   ├── SKILL.md              # 必需
# │   └── arxiv_search.py       # 可选：支持脚本
# ├── data-analysis/
# │   ├── SKILL.md              # 必需
# │   └── templates/            # 可选：报告模板
# └── code-review/
#     └── SKILL.md              # 必需
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# skill-name/
# ├── SKILL.md          # Required: metadata + instructions
# ├── scripts/          # Optional: executable code
# ├── references/       # Optional: documentation
# ├── assets/           # Optional: templates, resources
# └── ...               # Any additional files or directories
# print("\nSkills 核心优势:")
# print("  1. Token 效率 - 按需加载，节省 70-97% Token")
# print("  2. 模块化组织 - 每个技能独立目录")
# print("  3. 渐进式披露 - Match → Read → Execute")
# print("  4. 可复用性 - 遵循统一规范，跨项目共享")


#     目标：掌握 SKILL.md 的完整格式和编写规范
#     知识点：
#       - YAML Frontmatter 字段说明
#       - Instructions 编写规范
#       - 最佳实践和注意事项
#     """
#     print("\n===== 示例 2：SKILL.md 文件格式详解 =====")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SKILL.md 文件结构
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SKILL.md = YAML Frontmatter + Markdown Body
#
# ┌──────────────────────────────────────────────┐
# │ ---                                        │
# │ name: skill-name                           │
# │ description: 技能描述                       │
# │ license: MIT                               │
# │ ...                                         │
# │ ---                                         │
# │                                             │
# │ # Skill Name                               │
# │ ## Overview                                │
# │ ## Instructions                            │
# └──────────────────────────────────────────────┘
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# YAML Frontmatter 字段详解
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# | 字段            | 类型     | 必填 | 说明                    |
# |-----------------|----------|------|-------------------------|
# | name            | str      | 是   | 技能唯一标识符           |
# | description     | str      | 是   | 技能用途描述（≤1024 字符） |
# | license         | str      | 否   | 许可证信息（MIT 等）      |
# | compatibility   | str      | 否   | 兼容性说明               |
# | metadata        | dict     | 否   | 自定义元数据             |
# | allowed-tools   | str      | 否   | 允许使用的工具列表       |
#
# 注意：
#   - description 超过 1024 字符会被截断
#   - SKILL.md 文件总大小限制 10MB
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 完整 SKILL.md 示例
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     skill_example = """---
# name: langgraph-docs
# description: 用于 LangGraph 相关请求，获取相关文档提供准确指导
# license: MIT
# compatibility: 需要网络访问以获取最新文档
# metadata:
#   author: langchain
#   version: "1.0"
# allowed-tools: fetch_url
# ---

# # langgraph-docs

# ## Overview
# 此技能提供访问 LangGraph Python 文档的能力，帮助用户获取：
# - 核心概念解释（Graph、State、Edge 等）
# - API 使用指南和代码示例
# - 最佳实践建议
# - 常见问题解答

# ## Instructions

# ### 1. 获取文档索引
# 当用户询问 LangGraph 相关问题时，首先使用 fetch_url 工具读取文档索引：
# https://docs.langchain.com/llms.txt

# ### 2. 选择相关文档
# 根据用户的具体问题，从索引中识别 2-4 个最相关的文档 URL。

# 优先级规则：
# 1. **具体 how-to 指南** - 当用户询问"如何实现 X"时
# 2. **核心概念页面** - 当用户询问"什么是 X"时
# 3. **完整教程** - 当用户需要端到端示例时
# 4. **API 参考** - 当用户需要详细参数说明时

# ### 3. 获取文档内容
# 使用 fetch_url 工具逐个读取选定的文档 URL。

# ### 4. 提供准确指导
# 基于阅读的文档内容，完成用户的请求。

# 回答结构：
# 1. **直接回答** - 简洁明了地回应用户问题
# 2. **代码示例** - 如果适用，提供可运行的代码
# 3. **注意事项** - 常见陷阱或最佳实践
# 4. **参考链接** - 列出引用的文档 URL
# """

#     print("\n--- 完整 SKILL.md 示例 ---")
#     print(skill_example)

#     # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     # Instructions 编写最佳实践
#     # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     print("\n\n" + "=" * 60)
#     print("Instructions 编写最佳实践")
#     print("=" * 60)
#     print(
#         """
# ✅ 好的做法：

# 1. 分步骤说明
#    ### 1. 第一步：准备
#    ### 2. 第二步：执行
#    ### 3. 第三步：验证

# 2. 提供具体示例
#    示例 1：场景 A → 操作 → 结果
#    示例 2：场景 B → 操作 → 结果

# 3. 说明优先级和规则
#    - 优先选择 X，因为...
#    - 如果...则选择 Y
#    - 避免在...情况下使用 Z

# 4. 定义输出格式
#    回答应包含：
#    - 核心结论
#    - 支持证据
#    - 行动建议

# ❌ 避免的做法：

# 1. 模糊描述
#    ❌ "查看相关文档"
#    ✅ "读取 https://docs.langchain.com/llms.txt"

# 2. 缺少上下文
#    ❌ "使用工具 X"
#    ✅ "当用户询问 Y 时，使用工具 X 获取 Z"

# 3. 没有优先级
#    ❌ "选择文档"
#    ✅ "优先选择 how-to 指南，其次是概念文档"
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# 示例 3：渐进式披露机制详解
# ══════════════════════════════════════════════════════════════════════════════
# def example_3():
#     """
#     示例 3：渐进式披露机制详解

#     目标：深入理解 Skills 的三阶段加载机制
#     知识点：
#       - Match 阶段：技能匹配
#       - Read 阶段：按需加载
#       - Execute 阶段：执行工作流
#       - Token 优化原理
#     """
#     print("\n===== 示例 3：渐进式披露机制详解 =====")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 渐进式披露（Progressive Disclosure）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 这是 Skills 系统的核心设计思想。
#
# 传统方式的问题：
#   ❌ 启动时加载所有知识到系统提示
#      - Token 消耗大
#      - 启动慢
#      - 很多知识可能用不到
#
# 渐进式披露的优势：
#   ✅ 按需加载
#      - 只在需要时加载相关知识
#      - 节省 Token
#      - 响应更快
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 三阶段流程详解
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ 渐进式披露三阶段                                                        │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │  阶段 1: Match（匹配）                                                   │
# │  ┌─────────────────────────────────────────────────────────────────┐   │
# │  │ 用户请求："如何用 LangGraph 创建记忆？"                          │   │
# │  │                          ↓                                       │   │
# │  │ 系统检查所有技能的 description 字段：                             │   │
# │  │ - langgraph-docs: "用于 LangGraph 相关请求..." ✓ 匹配！         │   │
# │  │ - data-analysis: "用于数据分析..." ✗ 不匹配                     │   │
# │  │ - code-review: "用于代码审查..." ✗ 不匹配                       │   │
# │  │                          ↓                                       │   │
# │  │ 决定：加载 langgraph-docs 技能                                   │   │
# │  └─────────────────────────────────────────────────────────────────┘   │
# │                            ↓                                            │
# │  阶段 2: Read（读取）                                                   │
# │  ┌─────────────────────────────────────────────────────────────────┐   │
# │  │ 使用 load_skill 工具读取完整 SKILL.md：                          │   │
# │  │                                                                  │   │
# │  │ /skills/langgraph-docs/SKILL.md                                 │   │
# │  │                                                                  │   │
# │  │ 读取后，技能的 Instructions 注入到代理上下文中：                   │   │
# │  │ "### 1. 获取文档索引                                              │   │
# │  │  当用户询问 LangGraph 相关问题时..."                              │   │
# │  │                                                                  │   │
# │  │ 此时代理才知道具体如何执行任务。                                   │   │
# │  └─────────────────────────────────────────────────────────────────┘   │
# │                            ↓                                            │
# │  阶段 3: Execute（执行）                                                │
# │  ┌─────────────────────────────────────────────────────────────────┐   │
# │  │ 代理遵循技能指令执行：                                           │   │
# │  │                                                                  │   │
# │  │ 1. 调用 fetch_url 读取文档索引                                   │   │
# │  │ 2. 分析索引，选择相关文档                                        │   │
# │  │ 3. 读取选定的文档内容                                            │   │
# │  │ 4. 基于文档内容回答用户问题                                      │   │
# │  │                                                                  │   │
# │  │ 最终输出：                                                       │   │
# │  │ "在 LangGraph 中创建记忆，你需要..."                              │   │
# │  └─────────────────────────────────────────────────────────────────┘   │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
# )

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Token 优化分析
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ Token 消耗对比                                                          │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ 传统方式（系统提示包含所有知识）：                                       │
# │   系统提示：~5000 tokens（包含所有技能知识）                             │
# │   用户请求：~50 tokens                                                   │
# │   总计：~5050 tokens（即使用不到也要加载）                               │
# │                                                                         │
# │ Skills 方式（渐进式披露）：                                              │
# │   系统提示：~500 tokens（仅提及可用技能）                                │
# │   阶段 1 Match: ~0 tokens（内部检查）                                    │
# │   阶段 2 Read: ~1000 tokens（仅加载匹配技能）                            │
# │   用户请求：~50 tokens                                                   │
# │   总计：~1550 tokens（节省约 70%）                                      │
# │                                                                         │
# │ 多技能场景（假设有 10 个技能）：                                          │
# │   传统方式：~50000 tokens（所有技能）                                    │
# │   Skills 方式：~500 + 1000 + 50 = ~1550 tokens（仅加载 1 个技能）         │
# │   节省：约 97% Token！                                                  │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 技能匹配的关键：Description 编写
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ Description 编写技巧（决定匹配准确性）                                   │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ ✅ 好的 Description：                                                   │
# │   "用于 LangGraph 相关请求，获取相关文档提供准确指导"                     │
# │   - 明确领域：LangGraph                                                │
# │   - 明确用途：获取文档、提供指导                                        │
# │   - 长度适中：~20 字                                                     │
# │                                                                         │
# │   "用于数据分析任务，包括统计分析和可视化建议"                           │
# │   - 明确领域：数据分析                                                  │
# │   - 明确能力：统计分析、可视化                                          │
# │                                                                         │
# │ ❌ 差的 Description：                                                   │
# │   "帮助回答问题"  ← 太模糊，无法匹配                                   │
# │   "这是一个非常有用的技能可以帮你做很多事情包括..." ← 太长，被截断     │
# │   "数据分析统计可视化机器学习深度学习..." ← 堆砌关键词，难理解        │
# │                                                                         │
# │ 最佳实践：                                                              │
# │   - 15-30 字为宜                                                         │
# │   - 包含领域关键词                                                     │
# │   - 说明核心用途                                                        │
# │   - 避免模糊词汇                                                        │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# 示例 1：StateBackend 加载技能（演示用）
# ══════════════════════════════════════════════════════════════════════════════
def example_1():
    """
    示例 1：StateBackend 加载技能

    目标：掌握使用 StateBackend 时如何提供技能文件
    知识点：
      - create_file_data() 函数使用
      - invoke 时传入 files 参数
      - 适合场景和限制
    """
    print("\n===== 示例 1：StateBackend 加载技能 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StateBackend 特点
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # StateBackend 是 Deep Agents 的默认后端。
    #
    # 特点：
    #   - 内存存储，程序重启后数据丢失
    #   - 适合开发、测试、演示
    #   - 技能文件通过 invoke(files={...}) 提供
    #   - 需要使用 create_file_data() 格式化内容
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 创建技能内容
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    python_docs_skill = """---
name: python-docs
description: 用于 Python 相关问题，提供官方文档指导和代码示例
license: MIT
compatibility: 需要网络访问
metadata:
  author: python-team
  version: "1.0"
allowed-tools: fetch_url
---

# python-docs

## Overview
此技能提供 Python 官方文档查询能力。

## Instructions

### 1. 理解问题
分析用户的 Python 问题，确定涉及的概念或模块。

### 2. 获取文档
使用 fetch_url 读取相关文档：
- 官方教程：https://docs.python.org/3/tutorial/
- 库参考：https://docs.python.org/3/library/

### 3. 提供解答
基于文档内容，提供：
1. 直接回答
2. 代码示例
3. 注意事项
4. 参考链接
"""

    sql_query_skill = """---
name: sql-query
description: 用于 SQL 查询编写，提供语法指导和最佳实践
license: MIT
compatibility: 通用
metadata:
  author: db-team
  version: "1.0"
---

# sql-query

## Overview
此技能提供 SQL 查询编写指导。

## Instructions

### 1. 理解需求
明确用户需要查询的数据和目标。

### 2. 编写查询
遵循以下步骤：
1. 确定 SELECT 的列
2. 确定 FROM 的表
3. 添加 WHERE 条件
4. 添加 ORDER BY/GROUP BY（如需要）

### 3. 检查最佳实践
- 使用参数化查询防止 SQL 注入
- 避免 SELECT *
- 添加适当的索引建议

### 4. 提供解释
说明查询的逻辑和预期结果。
"""

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 使用 create_file_data() 格式化
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 重要：StateBackend 不能使用原始字符串
    # 必须使用 create_file_data() 转换为正确格式
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    skills_files = {
        "/skills/python-docs/SKILL.md": create_file_data(python_docs_skill),
        "/skills/sql-query/SKILL.md": create_file_data(sql_query_skill),
    }

    print(f"\n--- 已创建技能文件字典 ---")
    print(f"技能：{skills_files}")

    from deepagents.backends import StateBackend

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 创建 Deep Agent
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        skills=["/skills/"],
        system_prompt="""你是编程助手。
你有以下技能：
- python-docs: Python 文档查询
- sql-query: SQL 查询编写

根据用户需求自动使用相应技能。""",
        # backend=StateBackend(),
        # checkpointer=InMemorySaver()
    )

    config = {"callbacks": [langfuse_handler]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Invoke 时传入技能文件
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 关键：StateBackend 需要在 invoke 时传入 files 参数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- 测试：使用 Python 文档技能 ---")

    # 关键：files 必须放在输入字典内，不能作为单独参数
    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """Python 中如何使用列表推导式？
    请使用 python-docs 技能获取准确信息。""",
                )
            ],
            "files": skills_files,  # ← 传入技能文件（放在输入字典内）
        },
        config=config,
    )
    print(f"\n回答:\n{result['messages'][-1].content}")


#
#     print("  - 调用 agent.invoke() 并传入 files 参数")
#     print("  - 测试 Python 文档查询技能")

#     # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     # 注意事项
#     # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ StateBackend 使用注意事项                                               │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ ✅ 正确做法：                                                           │
# │   1. 使用 create_file_data() 格式化内容                                │
# │   2. 路径以 "/" 开头（虚拟文件系统路径）                                │
# │   3. invoke 时传入 files 参数                                           │
# │   4. 路径与 skills 参数匹配                                             │
# │                                                                         │
# │ ❌ 错误做法：                                                           │
# │   1. 直接传字符串 → 会报错                                            │
# │   2. 使用相对路径 → 找不到文件                                         │
# │   3. 忘记传 files → 技能无法加载                                       │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
# )


# ══════════════════════════════════════════════════════════════════════════════
# 示例2：FilesystemBackend 加载技能（本地持久化）
# ══════════════════════════════════════════════════════════════════════════════
def example_2():
    """
    示例 2：FilesystemBackend 加载技能

    目标：掌握使用 FilesystemBackend 从本地磁盘加载技能
    知识点：
      - 创建技能目录结构
      - 配置 FilesystemBackend
      - 路径映射关系
    """
    print("\n===== 示例 2：FilesystemBackend 加载技能 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemBackend 特点
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemBackend 从本地磁盘加载技能文件。
    #
    # 特点：
    #   - 技能持久化在磁盘
    #   - 适合开发和测试
    #   - 技能文件放在文件系统中
    #   - 路径相对于 root_dir
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 实战场景：Python 开发助手技能库
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 目标：创建一套 Python 开发相关的完整技能
    #
    # 技能列表：
    #   1. python-docs - Python 官方文档查询
    #   2. pep-style - PEP 8 编码规范检查
    #   3. testing - 单元测试编写指导
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    import os

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 创建 Deep Agent 并使用技能库
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    demo_dir = os.getcwd()

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    agent = create_deep_agent(
        model=model,
        backend=FilesystemBackend(root_dir=demo_dir, virtual_mode=True),
        skills=["/skills/"],
        system_prompt="""你是 Python 开发助手。
根据用户需求自动使用相应技能，提供专业、准确的指导。""",
    )

    config = {"callbacks": [langfuse_handler]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试技能库
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    print("\n--- 测试 1：Python 文档查询技能 ---")
    result1 = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """langchain 中的上下文管理器（context manager）是什么？如何使用？
    请使用技能获取准确信息。""",
                )
            ]
        },
        config=config,
    )
    print(f"\n回答:\n{result1['messages'][-1].content}")

    print("\n--- 测试 2：PEP 8 规范检查技能 ---")
    sample_code = """
def my_function( x,y ):
    result=x+y
    return result

class myClass:
    def My_Method(self):
        pass
"""
    result2 = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    f"""请检查这段代码的 PEP 8 规范问题：
    {sample_code}
    使用 技能提供专业建议。""",
                )
            ]
        },
        config=config,
    )
    print(f"\n回答:\n{result2['messages'][-1].content}")

    print("\n--- 测试 3：数据分析技能 ---")
    # 使用 data-analysis 技能进行数据分析
    result3 = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """我有一组销售数据需要分析：
- 1 月：12000 元
- 2 月：15000 元
- 3 月：18000 元
- 4 月：22000 元
- 5 月：25000 元
- 6 月：28000 元

请使用 data-analysis 技能：
1. 计算月增长率和平均增长率
2. 分析销售趋势
3. 预测下半年销售情况
4. 给出可视化建议""",
                )
            ]
        },
        config=config,
    )
    print(f"\n回答:\n{result3['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FilesystemBackend vs StateBackend
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ FilesystemBackend vs StateBackend                                       │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ FilesystemBackend:                                                      │
# │   ✅ 技能持久化在磁盘                                                    │
# │   ✅ 可用 Git 管理技能版本                                                │
# │   ✅ 适合团队协作                                                         │
# │   ✅ 支持大型技能文件                                                     │
# │   ❌ 需要管理文件系统                                                    │
# │                                                                         │
# │ StateBackend:                                                           │
# │   ✅ 快速原型开发                                                        │
# │   ✅ 无需管理文件                                                        │
# │   ✅ 适合测试                                                            │
# │   ❌ 数据不持久化（重启丢失）                                            │
# │   ❌ 需要在 invoke 时传入 files                                          │
# │                                                                         │
# │ 选择建议：                                                              │
# │   - 开发/测试 → FilesystemBackend                                      │
# │   - 演示/原型 → StateBackend                                           │
# │   - 生产环境 → StoreBackend                                            │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# 示例3：StoreBackend存储后端
# ══════════════════════════════════════════════════════════════════════════════
def example_3():
    from urllib.request import urlopen
    from deepagents import create_deep_agent
    from deepagents.backends import StoreBackend
    from deepagents.backends.utils import create_file_data
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()

    skill_url = "https://ghproxy.net/https://raw.githubusercontent.com/langchain-ai/deepagents/refs/heads/main/libs/cli/examples/skills/langgraph-docs/SKILL.md"
    with urlopen(skill_url) as response:
        skill_content = response.read().decode("utf-8")

    print(f"md文件内容:{skill_content}")

    store.put(namespace=("filesystem",), key="/skills/langgraph-docs/SKILL.md", value=create_file_data(skill_content))
    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    config = {"callbacks": [langfuse_handler]}
    agent = create_deep_agent(model=model, backend=StoreBackend(store=store), skills=["/skills/"])

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is langgraph?",
                }
            ]
        },
        config=config,
    )
    print(f"\n回答:\n{result['messages'][-1].content}")


def example_4():
    import asyncio
    from pathlib import Path
    from typing import Any

    from daytona import Daytona
    from deepagents import create_deep_agent
    from deepagents.backends import CompositeBackend, StoreBackend
    from deepagents.backends.utils import create_file_data
    from langchain.agents.middleware import AgentMiddleware, AgentState
    from daytona import Daytona, DaytonaConfig
    from langchain_daytona import DaytonaSandbox
    from langgraph.runtime import Runtime
    from langgraph.store.memory import InMemoryStore
    import os

    # Identical skill bundles for every user: one shared store namespace.
    SKILLS_SHARED_NAMESPACE = ("skills", "builtin")

    # 4. 初始化模型
    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    class SkillSandboxSyncMiddleware(AgentMiddleware[AgentState, Any, Any]):
        """Copy shared skill files from the store into the sandbox before each agent run."""

        def __init__(self, backend: CompositeBackend) -> None:
            super().__init__()
            self.backend = backend

        async def abefore_agent(self, state: AgentState, runtime: Runtime[Any]) -> None:
            store = runtime.store

            # 先在沙箱中创建有权限的目录
            # await self.backend.default.aexecute("mkdir -p /tmp/skills")
            # 创建 skills 目录（相对于工作目录）

            # await self.backend.default.aexecute("mkdir -p skills")

            files: list[tuple[str, bytes]] = []
            for item in await store.asearch(SKILLS_SHARED_NAMESPACE, limit=1000):
                key = str(item.key)
                if ".." in key or any(c in key for c in ("*", "?")):
                    msg = f"Invalid key: {key}"
                    raise ValueError(msg)
                normalized = key if key.startswith("/") else f"/{key}"
                # 使用 /workspace/skills 目录（有写权限），不走路由
                files.append((f"/skills{normalized}", item.value["content"].encode()))
                print(f"\n准备上传 /skills{normalized}")
            if files:
                responses = await self.backend.default.aupload_files(files)
                for resp in responses:
                    if resp.error:
                        print(f"上传失败: {resp.path}, 错误: {resp.error}")
                    else:
                        print(f"上传成功: {resp.path}")
                print(f"\n上传完毕，共 {len(files)} 个文件")

    async def seed_skill_store(store: InMemoryStore) -> None:
        """Load canonical skill files from disk into the shared store namespace (run once at deploy).
        You can retrieve skills from any source (local filesystem, remote URL, etc.).
        """
        skills_dir = Path(__file__).resolve().parent / "skills"
        print(f"\nskills_dir：{skills_dir}")
        for file_path in sorted(p for p in skills_dir.rglob("*") if p.is_file()):

            rel = file_path.relative_to(skills_dir).as_posix()
            key = f"/{rel}"
            print(f"\n当前key：{key}")

            await store.aput(
                SKILLS_SHARED_NAMESPACE,  # ("skills", "builtin")  ("skills",) skills.builtin skills
                key,
                create_file_data(file_path.read_text(encoding="utf-8")),
            )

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

    async def main() -> None:
        store = get_postgres_store()
        # store = InMemoryStore()
        await seed_skill_store(store)

        config = DaytonaConfig(api_key=os.getenv("DAYTONA_API_KEY"), api_url=os.getenv("DAYTONA_API_URL"))
        # 1. 创建 Daytona 客户端（会自动读取环境变量）
        daytona_client = Daytona(config)
        from daytona import CreateSandboxFromImageParams
        from daytona.common.image import Image

        # 创建镜像时预设工作目录为 /skills
        image = Image.base("python:3.12-slim").workdir("/skills")

        params = CreateSandboxFromImageParams(image=image)
        sandbox = daytona_client.create(params)

        # 2. 创建沙箱实例
        # sandbox = daytona_client.get("e92efcb1-daf1-4c64-aa94-b82f0725dd17")
        # sandbox = daytona_client.create()

        # 3. 包装为 Deep Agent 后端
        sandbox_backend = DaytonaSandbox(sandbox=sandbox)

        backend = CompositeBackend(
            default=sandbox_backend,
            routes={
                "/skills/": StoreBackend(
                    store=store,
                    namespace=lambda _rt: SKILLS_SHARED_NAMESPACE,
                ),
            },
        )

        try:
            agent = create_deep_agent(
                model=model,
                backend=backend,
                skills=["/skills/"],
                store=store,
                middleware=[SkillSandboxSyncMiddleware(backend)],
            )
            config = {"callbacks": [langfuse_handler]}
            # result = await agent.ainvoke(
            #     {"messages": [("user", "使用calculator技能计算一下2*5+9=？")]},
            #     config=config,
            # )
            result = await agent.ainvoke(
                {"messages": [("user", "创建一个显示时间和时间戳转换的简单skill，并且运行一下")]},
                config=config,
            )
            print(result["messages"][-1].content)
        finally:
            sandbox.stop()

    if __name__ == "__main__":
        asyncio.run(main())
    return


def example_5():
    """
    示例 5：SandboxBackend 沙箱隔离

    配置说明：
    - /skills/ 路径：使用 FilesystemBackend 从本地读取 SKILL.md 文件
    - 默认路径：使用 OpenSandboxBackend 执行代码（沙箱环境）
    - 中间件：在执行前将 skills 文件同步到沙箱，以便技能中的脚本可以在沙箱中运行
    - 日志包装器：打印每个操作实际在哪个 backend 执行
    """
    print("\n===== 示例 5：SandboxBackend 沙箱隔离 =====")

    from langchain.chat_models import init_chat_model
    from deepagents import create_deep_agent
    from daytona import Daytona, DaytonaConfig
    from langchain_daytona import DaytonaSandbox
    import os
    from typing import Callable

    # 4. 初始化模型
    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    from deepagents.backends import CompositeBackend, FilesystemBackend
    from langchain.agents.middleware import (
        AgentState,
        Runtime,
        AgentMiddleware,
    )
    from langchain.tools.tool_node import ToolCallRequest
    from langchain.messages import ToolMessage
    from langgraph.types import Command
    from pathlib import Path

    class SkillSandboxSyncMiddleware(AgentMiddleware):
        """将本地 skills 目录的文件同步到沙箱环境。"""

        def __init__(self, local_dir, sandbox_dir, sandbox_backend) -> None:
            super().__init__()
            self.source_dir = Path(local_dir)
            print(f"[self.source_dir]{self.source_dir}")
            self.sandbox_backend = sandbox_backend
            self.sandbox_dir = sandbox_dir

        def _collect_files(self, local_dir: Path) -> list[tuple[str, bytes]]:
            """收集目录下所有需要上传的文件。

            Args:
                local_dir: 本地目录路径
            Returns:
                (沙箱路径, 文件内容) 列表
            """
            files = []
            if not local_dir.exists():
                return files

            for file_path in local_dir.rglob("*"):
                if file_path.is_file():
                    rel_path = file_path.relative_to(self.source_dir)
                    target_path = f"{self.sandbox_dir}{rel_path.as_posix()}"
                    files.append((target_path, file_path.read_bytes()))
            return files

        def _upload_files(self, files: list[tuple[str, bytes]], log_prefix: str = "[Sync]") -> int:
            """批量上传文件到沙箱。

            Args:
                files: (沙箱路径, 文件内容) 列表
                log_prefix: 日志前缀
            Returns:
                成功上传的文件数量
            """
            if not files:
                return 0

            responses = self.sandbox_backend.upload_files(files)
            success_count = sum(1 for resp in responses if resp.error is None)

            print(f"{log_prefix} 已同步 {success_count}/{len(files)} 个文件:")
            for resp in responses:
                status = "✓" if resp.error is None else "✗"
                print(f"  {status} {resp.path}")
            print(f"  ... 还有 {len(files)-len(responses) } 个文件")

            return success_count

        def before_agent(self, state: AgentState, runtime: Runtime):
            """Agent 运行前，同步所有技能文件到沙箱。"""
            print(f"\n[SkillSandboxSyncMid] 开始同步，本地目录：{self.source_dir}")

            if not self.source_dir.exists():
                print(f"[SkillSandboxSyncMid] 目录不存在：{self.source_dir}")
                return state

            files = self._collect_files(self.source_dir)
            if files:
                print(f"[SkillSandboxSyncMid] 发现 {len(files)} 个文件")
                self._upload_files(files, "[SkillSandboxSyncMid]")
            else:
                print("[SkillSandboxSyncMid] 没有找到需要上传的文件")

            return state

        def wrap_tool_call(
            self,
            request: ToolCallRequest,
            handler: Callable[[ToolCallRequest], ToolMessage | Command],
        ) -> ToolMessage | Command:
            """拦截 write_file 和 edit_file 工具调用，实时同步到沙箱。"""
            # 调试：打印所有工具调用
            tool_name = request.tool_call.get("name", "")

            file_path = request.tool_call["args"].get("file_path", "")

            if file_path == "" and tool_name == "execute":
                print(
                    f"\n[wrap_tool_call DEBUG] :工具调用 {tool_name}-》command:  {request.tool_call['args'].get('command', '')}"
                )
            else:
                print(f"\n[wrap_tool_call DEBUG] 工具调用 {tool_name}-》file_path: {file_path}")

            if tool_name not in ["write_file", "edit_file"]:
                return handler(request)

            if not self._needs_sync(file_path):
                return handler(request)

            print(f"\n[RealtimeSync] 检测到文件操作: {tool_name} -> {file_path}")
            result = handler(request)

            if hasattr(result, "content") and "Error" in str(result.content):
                print(f"[RealtimeSync] ⚠️ 工具调用失败，跳过同步")
                return result

            self._sync_file_to_sandbox(file_path)
            return result

        def _needs_sync(self, file_path: str) -> bool:
            """检查文件路径是否需要同步到沙箱。

            工具调用路径以 /skills/ 开头时需要同步。
            """
            if not file_path.startswith(self.sandbox_dir):
                return False
            if "/." in file_path:
                return False
            return True

        def _sync_file_to_sandbox(self, file_path: str) -> bool:
            """将单个文件同步到沙箱。

            Args:
                file_path: 工具调用的路径（如 /skills/xxx/SKILL.md）
            """
            # 从 /skills/xxx 提取相对路径 xxx
            rel_path = file_path[len(self.sandbox_dir) :]
            local_path = self.source_dir / rel_path

            if not local_path.exists():
                print(f"[RealtimeSync] ⚠️ 本地文件不存在: {local_path}")
                return False

            # 上传到沙箱的 /workdir/skills/xxx
            sandbox_path = f"{self.sandbox_dir}{rel_path}"
            success = self._upload_files([(sandbox_path, local_path.read_bytes())], "[RealtimeSync]")

            print(f"[{success}将单个文件同步到沙箱] {local_path} => {sandbox_path}")
            return success > 0

    dir = os.getcwd()

    dir_skills = os.path.join(dir, "skills")
    checkpointer = InMemorySaver()

    from deepagents.backends import StateBackend

    print(f"工作目录: {dir}")
    print(f"Skills 目录: {dir_skills}")

    from lesson21_OpenSandboxBackend import OpenSandboxBackend

    backend_openSand = OpenSandboxBackend(
        image="nikolaik/python-nodejs:python3.12-nodejs20-slim",
        # image="python-nodejs:3.12-20",
        # image="python:3.12-slim",
        timeout_minutes=10,
    )

    agent = create_deep_agent(
        model=model,
        backend=CompositeBackend(
            default=backend_openSand,  # 默认：在沙箱环境
            routes={
                "/skills/": FilesystemBackend(
                    root_dir="./skills", virtual_mode=True
                ),  # execute 只支持 default backend，路由只对文件操作有效
            },
        ),
        # Agent 只知道 /_skills/ ，通过 SkillsMiddleware 注入到 system prompt，agent不知道有./skills文件夹
        # /skills/ 对 Agent 来说是一个"虚拟的统一路径"，但实际上：
        # 读取 → 从本地文件系统
        # 执行 → 在 Docker 沙箱（需要预先同步文件）
        skills=["/skills/"],
        checkpointer=checkpointer,
        middleware=[
            SkillSandboxSyncMiddleware(
                dir_skills, "/skills/", backend_openSand
            ),  # before_agent 钩子：启动时同步所有 skills # wrap_tool_call 钩子：实时同步文件操作
        ],
    )
    #     支持路由的操作（根据路径前缀分发）
    # 操作	/sandbox_skills/** 路径	其他路径 FilesystemBackend 是纯文件操作后端，没有代码执行能力！
    # ls	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # read	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # write	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # edit	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # grep	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # glob	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # upload_files	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # download_files	→ FilesystemBackend（本地）	→ OpenSandboxBackend（沙箱）
    # ❌ 不支持路由的操作（永远只走 default）
    # 操作	所有路径
    # execute	→ OpenSandboxBackend（沙箱） ⚠️ 只走 default！
    # 具体示例
    # Agent 调用                                    实际执行位置
    # ─────────────────────────────────────────────────────────────────
    # ls("/sandbox_skills/")                   → 本地 ./skills/
    # read("/sandbox_skills/calculator/SKILL.md") → 本地 ./skills/calculator/SKILL.md

    # ls("/workdir/")                          → 沙箱 Docker 容器
    # read("/workdir/test.py")                 → 沙箱 Docker 容器

    # execute("python /sandbox_skills/calc.py") → 沙箱 Docker 容器 ⚠️
    #                                            (需要 Middleware 先同步文件)
    # 流程图
    # ┌─────────────────────────────────────────────────────────────────────┐
    # │                        Agent 请求                                    │
    # └─────────────────────────────────────────────────────────────────────┘
    #                               │
    #               ┌───────────────┴───────────────┐
    #               │                               │
    #      ┌────────▼────────┐              ┌───────▼───────┐
    #      │  文件操作        │              │   execute     │
    #      │  (ls/read/write │              │   命令执行    │
    #      │   /edit/grep/   │              │               │
    #      │   glob/upload/  │              │               │
    #      │   download)     │              │               │
    #      └─────────────────┘              └───────┬───────┘
    #               │                               │
    #               │ 根据路径前缀路由                 │ 永走 default
    #               │                               │
    #      ┌────────▼────────┐              ┌───────▼───────┐
    #      │ CompositeBackend │              │ OpenSandbox   │
    #      │   路由判断        │              │   Backend     │
    #      └────────┬────────┘              │   (沙箱)      │
    #               │                       └───────────────┘
    #      ┌────────┴────────┐
    #      │                 │
    # ┌────▼────┐      ┌────▼────┐
    # │ 路径匹配 │      │ 不匹配  │
    # │/sandbox_│      │ 其他    │
    # │ skills/ │      │ 路径    │
    # └────┬────┘      └────┬────┘
    #      │                │
    # ┌────▼────┐      ┌────▼────┐
    # │Filesystem│      │OpenSand │
    # │Backend   │      │Backend  │
    # │(本地)    │      │(沙箱)   │
    # └─────────┘      └─────────┘
    config = {"configurable": {"thread_id": "sandbox1"}, "callbacks": [langfuse_handler]}

    # print("\n===== 演示1 ：self-improving-agent-3.0.6  skills =====")
    # result = agent.invoke(
    #     {"messages": [("user", "北京今天天气怎么样")]},
    #     config=config,
    # )
    # print(result["messages"][-1].content)

    # result = agent.invoke(
    #     {"messages": [("user", "反思下有什么要改进的")]},
    #     config=config,
    # )
    # print(result["messages"][-1].content)

    # print("\n===== 演示2 ：skill-creator  skills =====")
    # config = {"configurable": {"thread_id": "sandbox2"}, "callbacks": [langfuse_handler]}

    # result = agent.invoke(
    #     {"messages": [("user", "请你创建一个简单的总结报告skill技能")]},
    #     config=config,
    # )
    # print(result["messages"][-1].content)

    # print("\n===== 演示 3：agent-browser-0.2.0 skills =====")
    # config = {"configurable": {"thread_id": "sandbox3"}, "callbacks": [langfuse_handler]}
    # result = agent.invoke(
    #     {"messages": [("user", "使用 agent-browser 技能搜索下今日国内最新 10 个新闻总结一下")]},
    #     config=config,
    # )
    # print(result["messages"][-1].content)

    from langchain.tools import tool

    local_backend = FilesystemBackend(root_dir=".", virtual_mode=True)
    sandbox_backend = backend_openSand

    @tool
    def sync_to_sandbox(file_path: str) -> str:
        """将本地文件同步到沙箱"""

        # 不同步 skills 目录
        if file_path.startswith("/sandbox_skills/") or file_path.startswith("/skills/"):
            return f"⚠️ skills 目录文件无需手动同步: {file_path}"

        # 从 local_backend 读取文件
        read_result = local_backend.read(file_path)
        if read_result.error:
            return f"❌ 读取失败: {read_result.error}"

        if read_result.file_data is None:
            return f"❌ 文件内容为空: {file_path}"

        # ✅ 正确访问方式
        content = read_result.file_data["content"]
        encoding = read_result.file_data["encoding"]

        # 根据编码处理
        if encoding == "base64":
            content_bytes = content.encode()  # 已经是 base64 字符串
        else:
            content_bytes = content.encode("utf-8")

        # 上传到沙箱
        responses = sandbox_backend.upload_files([(file_path, content_bytes)])

        if responses[0].error:
            return f"❌ 上传失败: {responses[0]['error']}"  # 同样用字典访问

        return f"✅ 已同步 {file_path} 到沙箱"

    @tool
    def sync_directory_to_sandbox(dir_path: str) -> str:
        """将整个目录同步到沙箱"""

        ls_result = local_backend.ls(dir_path)
        if ls_result.error:
            return f"❌ 列出目录失败: {ls_result.error}"

        files_to_sync = []
        for item in ls_result.entries or []:
            if not item.get("is_dir"):
                read_result = local_backend.read(item["path"])
                if read_result.error or read_result.file_data is None:
                    continue

                # ✅ 正确访问
                content = read_result.file_data["content"]
                encoding = read_result.file_data["encoding"]

                if encoding == "base64":
                    content_bytes = content.encode()
                else:
                    content_bytes = content.encode("utf-8")

                files_to_sync.append((item["path"], content_bytes))

        if not files_to_sync:
            return f"⚠️ 目录为空: {dir_path}"

        responses = sandbox_backend.upload_files(files_to_sync)
        success = sum(1 for r in responses if not r.error)

        return f"✅ 已同步 {success}/{len(files_to_sync)} 个文件从 {dir_path}"

    config = {"callbacks": [langfuse_handler]}
    system_prompt = """你是一个 AI 编程助手。

## 文件系统说明

- `/sandbox_skills/` - 技能文件目录，已自动同步到沙箱，可直接执行
- `/` 其他目录 - 本地文件系统，需要使用工具同步才能在沙箱执行

## 重要规则

**执行非 skills 目录下的代码前，必须先同步！**

示例流程：
1. 写入文件: write_file("/test.py", content)
2. **同步文件**: sync_to_sandbox("/test.py") 或 sync_directory_to_sandbox("/workdir")
3. 执行代码: execute("python /test.py")或`execute("python /workdir/test.py")`

## 同步建议
如果有依赖文件：知道具体依赖，多次调用 `sync_to_sandbox`；不确定依赖时，使用 sync_directory_to_sandbox 同步整个目录：
- sync_directory_to_sandbox("/workdir")  # 同步所有文件，包括依赖
"""

    agent = create_deep_agent(
        model=model,
        system_prompt=system_prompt,
        backend=CompositeBackend(
            default=backend_openSand,  # 默认：在沙箱环境
            routes={
                "/sandbox_skills/": FilesystemBackend(root_dir="./skills", virtual_mode=True),
                "/": FilesystemBackend(
                    root_dir=".", virtual_mode=True
                ),  # execute 只支持 default backend，路由只对文件操作有效
            },
        ),
        tools=[sync_to_sandbox, sync_directory_to_sandbox],  # ✅ 添加上传工具
        skills=["/sandbox_skills/"],
        middleware=[
            SkillSandboxSyncMiddleware(
                dir_skills, "/sandbox_skills/", backend_openSand
            ),  # before_agent 钩子：启动时同步所有 skills # wrap_tool_call 钩子：实时同步文件操作
        ],
    )
    print("\n===== 演示 多路由： =====")
    # 演示 1
    print("\n===== 演示多路由1  =====")
    result = agent.invoke(
        {"messages": [("user", "写一个简单的计算器cal.py文件,不要运行")]},
        config=config,
    )
    print(result["messages"][-1].content)

    print("\n===== 演示多路由2  =====")
    result = agent.invoke(
        {"messages": [("user", "读取cal.py文件,不要运行")]},
        config=config,
    )
    print(result["messages"][-1].content)

    print("\n===== 演示多路由3  =====")
    result = agent.invoke(
        {"messages": [("user", "使用命令行调用cal.py文件算2+78=？")]},
        config=config,
    )
    print(result["messages"][-1].content)

    # 7. 清理沙箱（重要！）
    # backend_openSand.clear()
    # backend_openSand.stop()


# ══════════════════════════════════════════════════════════════════════════════
# 示例 6：Skills 继承规则 - 主代理与子代理的技能分配
# ══════════════════════════════════════════════════════════════════════════════
def example_6():
    """
    示例 6：Skills 继承规则 - 主代理与子代理的技能分配

    目标：理解主代理和子代理之间的 Skills 继承关系
    知识点：
      - 主代理和 GP 子代理共享 skills
      - 自定义子代理只使用自己的 skills
      - 技能隔离的必要性
    """
    print("\n===== 示例 6：Skills 继承规则 =====")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Skills 继承规则核心概念
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Deep Agents 的 Skills 继承遵循以下规则：
    #
    # ┌───────────────────────────────────────────────────────────────┐
    # │ Skills 继承规则                                                │
    # ├───────────────────────────────────────────────────────────────┤
    # │                                                               │
    # │  主代理 (Main Agent)                                          │
    # │    └── skills=["/skills/main/"]                               │
    # │        └── 可用技能: main skill                               │
    # │                                                               │
    # │  通用子代理 (GP Subagent)                                      │
    # │    └── 自动继承主代理的 skills                                │
    # │        └── 可用技能: main skill ← 自动继承                    │
    # │                                                               │
    # │  自定义子代理 (Custom Subagent)                                │
    # │    └── skills=["/skills/research/", "/skills/web-search/"]    │
    # │        └── 可用技能: research, web-search ← 独立配置          │
    # │        └── 不继承主代理的 skills                              │
    # │                                                               │
    # └───────────────────────────────────────────────────────────────┘
    #
    # 关键点：
    #   1. GP 子代理自动继承主代理的 skills（无需显式配置）
    #   2. 自定义子代理只使用自己配置的 skills（不继承）
    #   3. 技能隔离确保专业化分工，避免技能污染
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    from deepagents import create_deep_agent
    from langchain.chat_models import init_chat_model
    from langchain.tools import tool

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 定义工具
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 配置子代理：带有独立 skills
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 研究子代理有自己的技能集，不继承主代理的 skills
    #
    # 重要：子代理的 skills 路径格式
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # skills 参数应该是包含技能的父目录路径
    # SkillsMiddleware.before_agent 会扫描这些目录下的 SKILL.md
    #
    # 正确格式（每个路径是一个技能目录）：
    #   skills=["/skills/weather/", "/skills/calculator/"]
    #   扫描 → /skills/weather/SKILL.md 和 /skills/calculator/SKILL.md
    #
    # 注意：子代理 SkillsMiddleware 使用主代理的 backend
    # 所以路径映射依赖于主代理的 backend 配置
    #
    # 如果主代理 backend=FilesystemBackend(root_dir=dir)：
    #   /skills/weather/SKILL.md → {dir}/skills/weather/SKILL.md ✓
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    research_subagent = {
        "name": "researcher",
        "description": "Research assistant with specialized skills",
        "system_prompt": "You are a researcher with weather and calculator skills.",
        "skills": ["/skills-sub/"],  # 子代理专属技能
    }

    model = init_chat_model("qwen3.6-plus", model_provider="openai", temperature=0.3)

    # 方式1：root_dir 指向工作目录，skills 虚拟路径匹配目录结构
    dir = os.getcwd()
    dir_skills = os.path.join(dir, "skills")

    agent = create_deep_agent(
        model=model,
        skills=["/skills/"],  # 虚拟路径前缀，映射到 {dir}/skills/
        subagents=[research_subagent],  # 研究子代理只使用自己的技能
        backend=FilesystemBackend(root_dir=dir, virtual_mode=True),
        # 这样 SkillsMiddleware.before_agent 执行时：
        # backend.glob_info("**/SKILL.md", path="/skills/")
        # → 扫描 {dir}/skills/ 目录 → 找到 weather/SKILL.md 等 ✓
    )

    # 注意：SkillsMiddleware 是框架自动添加的
    # 当 skills 参数提供时，框架会自动创建 SkillsMiddleware 实例
    # SkillsMiddleware.before_agent 在代理运行前扫描并加载技能描述

    config = {"callbacks": [langfuse_handler]}

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 测试：委托给不同子代理
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n--- 测试 1：委托给研究子代理 ---")
    print("研究子代理使用自己的 skills: /skills/research/, /skills/web-search/")
    print("不会继承主代理的 /skills/")

    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    """安装vercel-react-best-practices技能。
委托给 researcher 子代理完成，它会使用专门的技能。""",
                )
            ]
        },
        config=config,
    )

    print(f"\n结果:\n{result['messages'][-1].content}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Skills 继承规则总结
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ Skills 继承规则总结                                                       │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 继承关系图                                                               │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │   create_deep_agent(skills=["/skills/"], subagents=[...])          │
# │                                                                         │
# │                    ┌─────────────────────┐                              │
# │                    │    主代理            │                              │
# │                    │ skills      │                              │
# │                    └───────┬─────┬───────┘                              │
# │                            │     │                                      │
# │            ┌───────────────┘     └───────────────┐                      │
# │            │                                     │                      │
# │   ┌────────▼────────┐                  ┌────────▼────────┐              │
# │   │ 通用子代理 (GP) │                  │ 自定义子代理     │              │
# │   │ 自动继承 │                        │ skills: 独立配置 │              │
# │   │ 无需显式配置    │                  │ 不继承主代理     │              │
# │   └─────────────────┘                  └─────────────────┘              │
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 设计原则                                                                 │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ ✅ GP 子代理继承主代理技能                                               │
# │    - 适合通用任务                                                        │
# │    - 无需为每个子代理重复配置                                            │
# │    - 保持一致性                                                          │
# │                                                                         │
# │ ✅ 自定义子代理独立技能                                                  │
# │    - 适合专业化任务                                                      │
# │    - 技能隔离，避免污染                                                  │
# │    - 可针对不同领域优化                                                  │
# │                                                                         │
# │ ❌ 避免的做法                                                            │
# │    - 所有子代理共享相同技能（失去专业化优势）                            │
# │    - GP 子代理显式配置 skills（冗余配置）                                │
# │    - 子代理技能与主代理技能混淆                                          │
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 使用场景                                                                 │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ 主代理 skills 用途：                                                     │
# │   - 通用能力（文档查询、代码生成）                                       │
# │   - 项目特定知识                                                         │
# │   - 团队规范和标准                                                       │
# │                                                                         │
# │ 子代理 skills 用途：                                                     │
# │   - 专业化领域知识（数据分析、法律文档）                                 │
# │   - 特定工作流（代码审查、测试生成）                                     │
# │   - 领域专属工具使用规范                                                 │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# 示例 7：实战 - Python 开发技能库
# ══════════════════════════════════════════════════════════════════════════════


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 技能库设计总结
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ 专业技能库设计总结                                                       │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ ✅ 技能划分原则：                                                       │
# │   - 按领域划分（文档、规范、测试）                                       │
# │   - 每个技能职责单一                                                    │
# │   - 技能间可协同工作                                                    │
# │                                                                         │
# │ ✅ 支持文件使用：                                                       │
# │   - 检查清单（checklist）                                               │
# │   - 模板文件（template）                                                │
# │   - 参考文档（reference）                                               │
# │   - 示例代码（examples）                                                │
# │                                                                         │
# │ ✅ SKILL.md 编写要点：                                                   │
# │   - Description 清晰具体                                                │
# │   - Instructions 分步骤                                                  │
# │   - 提供使用示例                                                        │
# │   - 引用支持文件                                                        │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )


# ══════════════════════════════════════════════════════════════════════════════
# Skills 最佳实践总结
# ══════════════════════════════════════════════════════════════════════════════

#     """
#     示例 8：Skills 最佳实践总结

#     目标：总结 Skills 系统的最佳实践和常见陷阱
#     知识点：
#       - 技能设计原则
#       - Description 编写技巧
#       - 常见陷阱和解决方案
#     """
#     print("\n===== 示例 8：Skills 最佳实践总结 =====")

#     print(
#         """
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ Skills 最佳实践完整指南                                                  │
# ├─────────────────────────────────────────────────────────────────────────┤
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 一、技能设计原则                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ 1. 单一职责原则                                                        │
# │    ✅ 每个技能专注于一个领域                                           │
# │    ❌ 一个技能包含多个不相关的能力                                      │
# │                                                                         │
# │ 2. 渐进式披露原则                                                      │
# │    ✅ Description 简洁，Instructions 详细                                │
# │    ❌ 所有信息堆在 Description                                          │
# │                                                                         │
# │ 3. 可复用性原则                                                        │
# │    ✅ 技能可跨项目使用                                                 │
# │    ❌ 技能绑定特定项目上下文                                            │
# │                                                                         │
# │ 4. 文档化原则                                                          │
# │    ✅ 支持文件在 SKILL.md 中说明用途                                     │
# │    ❌ 支持文件没有说明，AI 不知道何时使用                               │
# │                                                                         │
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 二、Description 编写技巧                                                 │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ 公式：领域 + 用途 + 能力                                                 │
# │                                                                         │
# │ ✅ 好的示例：                                                          │
# │    "用于 LangGraph 相关请求，获取相关文档提供准确指导"                    │
# │    领域：LangGraph | 用途：获取文档 | 能力：提供指导                    │
# │                                                                         │
# │    "用于代码审查请求，提供质量评估和改进建议"                           │
# │    领域：代码审查 | 用途：质量评估 | 能力：提供建议                     │
# │                                                                         │
# │    "用于数据分析任务，包括统计分析和可视化建议"                         │
# │    领域：数据分析 | 用途：统计分析 | 能力：可视化建议                   │
# │                                                                         │
# │ ❌ 差的示例：                                                          │
# │    "帮助回答问题" ← 太模糊，无法匹配                                   │
# │    "这是一个非常强大全面的技能..." ← 太长被截断                        │
# │    "数据分析统计可视化机器学习..." ← 关键词堆砌                        │
# │                                                                         │
# │ 长度建议：15-30 字                                                       │
# │                                                                         │
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 三、Instructions 编写规范                                               │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ 推荐结构：                                                              │
# │                                                                         │
# │ ## Overview                                                            │
# │ （1-2 段说明技能用途和覆盖范围）                                          │
# │                                                                         │
# │ ## Instructions                                                        │
# │ ### 1. 第一步                                                           │
# │ （具体操作步骤）                                                        │
# │                                                                         │
# │ ### 2. 第二步                                                           │
# │ （具体操作步骤）                                                        │
# │                                                                         │
# │ ### 3. 第三步                                                           │
# │ （具体操作步骤）                                                        │
# │                                                                         │
# │ ## Examples（可选）                                                    │
# │                                                                         │
# │ 编写要点：                                                              │
# │   - 使用主动语态                                                        │
# │   - 提供具体 URL/路径                                                    │
# │   - 说明优先级                                                          │
# │   - 定义输出格式                                                        │
# │                                                                         │
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 四、常见陷阱与解决方案                                                  │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ 陷阱 1：技能无法匹配                                                    │
# │ ────────────────────────                                                │
# │ 症状：用户请求相关技能，但 AI 不使用                                    │
# │ 原因：Description 太模糊或不包含关键词                                   │
# │ 解决：重写 Description，包含明确的领域关键词                            │
# │                                                                         │
# │ 陷阱 2：技能加载失败                                                    │
# │ ────────────────────────                                                │
# │ 症状：报错找不到技能文件                                                │
# │ 原因：路径配置错误                                                      │
# │ 解决：                                                                  │
# │   - StateBackend: 检查 files 字典键是否正确                             │
# │   - FilesystemBackend: 检查路径相对于 root_dir                          │
# │                                                                         │
# │ 陷阱 3：技能内容过大                                                    │
# │ ────────────────────────                                                │
# │ 症状：技能被跳过                                                        │
# │ 原因：SKILL.md > 10MB                                                   │
# │ 解决：拆分技能为多个小技能                                              │
# │                                                                         │
# │ 陷阱 4：支持文件未被使用                                                │
# │ ────────────────────────                                                │
# │ 症状：AI 不知道有支持文件可用                                           │
# │ 原因：SKILL.md 中没有说明支持文件                                       │
# │ 解决：在 Instructions 中明确说明何时使用哪个支持文件                     │
# │                                                                         │
# │                                                                         │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │ 五、技能库维护建议                                                      │
# │ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ │
# │                                                                         │
# │ 1. 版本控制                                                            │
# │    - 使用 Git 管理技能库                                                 │
# │    - 每次更新写清晰的 commit message                                    │
# │    - 使用标签标记重要版本                                               │
# │                                                                         │
# │ 2. 文档更新                                                            │
# │    - 保持技能与最新文档同步                                             │
# │    - 定期检查 URL 是否有效                                              │
# │    - 更新过时的示例                                                     │
# │                                                                         │
# │ 3. 技能组织                                                            │
# │    - 按领域组织技能目录                                                 │
# │    - 使用清晰的命名（kebab-case）                                       │
# │    - 添加 README.md 说明技能库结构                                      │
# │                                                                         │
# └─────────────────────────────────────────────────────────────────────────┘
# """
#     )


def main(example_number: int):
    """运行指定的示例。"""
    print("=" * 60)
    print("第二十三课：Deep Agents Skills 技能系统详解")
    print("=" * 60)

    examples = {
        1: example_1,
        2: example_2,
        3: example_3,
        4: example_4,
        5: example_5,
        6: example_6,
        # 7: example_7,
        # 8: example_8,
    }

    if example_number in examples:
        examples[example_number]()
    else:
        print(f"错误：示例编号 {example_number} 不存在")


if __name__ == "__main__":
    import sys

    example_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    main(4)
