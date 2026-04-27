# 🏀 HoopsMind: 基于多智能体与 RAG 的 NBA 决策助手

**HoopsMind** 是一款专为 NBA 球队管理层设计的 AI 辅助决策系统。它不仅仅是一个聊天机器人，而是一个集成了**检索增强生成 (RAG)**、**多智能体调度 (Multi-Agent)** 与 **动态上下文注入** 的工程级系统。

## 核心技术栈 (Tech Stack)

### 智能体与模型层

- **LLM (大脑)**: 智谱 AI **GLM-4-Flash**，兼顾推理速度与逻辑严谨性。
- **Agent Framework**: **LangChain**，利用核心 `Tool Calling` 机制实现自主决策。

### RAG 检索层

- **Vector Database**: **ChromaDB**，实现高效的本地语义向量存储与相似度检索。
- **Embedding Model**: `all-MiniLM-L6-v2` (via Sentence-Transformers)，将非结构化球探报告转化为高维数学空间。
- **Data Pipeline**: 自动化入库脚本 `update_db.py`，支持球探报告 (`.txt`) 的实时分片与索引更新。

### 前端与工程化

- **UI Framework**: **Streamlit**，打造定制化的高对比度“湖人金/深空蓝”竞技主题界面。
- **Environment Manager**: `python-dotenv` 确保 API 密钥与代理配置的安全隔离。



## 功能亮点

### 1. 深度 RAG 检索：消除幻觉

系统通过 RAG 架构，强制 AI 在回答球员问题时优先调取本地 `knowledge_base/scout_reports.txt`。结合严格的 **System Prompt 约束**，若知识库无相关球员数据，AI 将触发“事实拒答”机制，从根本上杜绝事实性幻觉。

### 2. 多租户上下文隔离 (Dynamic Context)

支持动态切换执教球队。通过 **Context Injection（上下文注入）** 技术，系统能根据侧边栏选择，自动路由到对应的本地战术文件（如 `lakers.md` 或 `warriors.md`），实现不同球队背景下的差异化决策。

### 3. 智能工具链路由 (Tool Orchestration)

Agent 具备自主调度能力，能根据用户意图在以下工具间无缝切换：

- **高阶计算器**: 调用 Python 函数精确计算球员真实命中率 (TS%)。
- **战术板读取**: 模拟 MCP 协议读取本地保密战术/薪资文件。
- **语义检索器**: 从向量库检索多名球员的球探报告并进行对比分析。



## 目录结构 (Project Architecture)

```Plaintext
HoopsMind/
├── .streamlit/          # 网页主题颜色配置
├── knowledge_base/      # RAG 原始语料库 (球员报告)
├── local_context/       # 动态上下文文件 (各队财务与战术现状)
├── app.py               # Streamlit 交互前端启动器
├── super_agent.py       # 核心智能体逻辑与工具封装
├── update_db.py         # 向量数据库自动化构建脚本
├── requirements.txt     # 依赖清单
└── .env.example         # 密钥配置模板
```



## 快速安装与运行

1. **环境配置**:

   ```Bash
   pip install -r requirements.txt
   ```

2. **密钥准备**:

   将 `.env.example` 重命名为 `.env`，填入你的 `ZHIPU_API_KEY`。

3. **构建大脑**:

   运行 `python update_db.py` 初始化本地向量数据库。

4. **启动系统**:

   ```Bash
   streamlit run app.py
   ```

