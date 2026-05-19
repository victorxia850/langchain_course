---
name: langchain-docs
description: 用于 LangChain 相关问题，获取官方文档和代码示例
license: MIT
compatibility: 需要网络访问
metadata:
  author: langchain-team
  version: "2.0"
  allowed-tools: fetch_url
---

# langchain-docs

## Overview
此技能提供 LangChain 官方文档查询能力，帮助用户获取：
- 核心概念解释（Chain、Agent、Tool 等）
- API 使用指南和代码示例
- 最佳实践建议
- 常见问题解答

## Instructions

### 1. 获取文档索引
当用户询问 LangChain 相关问题时，首先使用 fetch_url 工具读取：
https://docs.langchain.com/llms.txt

文档索引提供了所有可用文档的结构化列表。

### 2. 选择相关文档
根据用户的具体问题，从索引中识别 2-4 个最相关的文档 URL。

优先级规则：
1. **具体 how-to 指南** - 当用户询问"如何实现 X"时
2. **核心概念页面** - 当用户询问"什么是 X"时
3. **完整教程** - 当用户需要端到端示例时
4. **API 参考** - 当用户需要详细参数说明时

### 3. 获取文档内容
使用 fetch_url 工具逐个读取选定的文档 URL。

注意：
- 如果文档过长，优先阅读与问题最相关的部分
- 记录文档来源 URL，用于引用
- 注意文档的更新日期，确保信息时效性

### 4. 提供准确指导
基于阅读的文档内容，完成用户的请求。

回答结构：
1. **直接回答** - 简洁明了地回应用户问题
2. **代码示例** - 如果适用，提供可运行的代码
3. **注意事项** - 常见陷阱或最佳实践
4. **参考链接** - 列出引用的文档 URL
