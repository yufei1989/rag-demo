# 📚 RAG Demo - 智能文档问答原型系统

基于 **R**etrieval-**A**ugmented **G**eneration 的智能文档问答系统。上传文档即可向其提问，系统会从文档中找到相关内容并生成答案。

## ✨ 特性

| 特性 | 说明 |
|------|------|
| 🔍 语义检索 | 基于向量相似度，理解查询意图而非关键词匹配 |
| 🤖 AI 生成 | 支持 Claude API 生成高质量答案（也支持无 Key 回退模式） |
| 📄 多格式支持 | 支持 TXT、Markdown、PDF 格式文档 |
| 🖥️ 双模式 | 命令行 + Web UI (Streamlit)，满足不同场景 |
| 🏠 本地运行 | 嵌入模型本地运行，文档数据不离开你的电脑 |
| 🚀 快速上手 | 内置示例文档，安装即用 |

## 🧠 什么是 RAG？

```
用户提问 → 向量检索(找相关文档) → 提供上下文 → AI生成答案 → 返回结果
                ↑
        ┌───────┴───────┐
        │  文档向量索引    │
        │  (你的文档)     │
        └───────────────┘
```

RAG（检索增强生成）是目前最实用的 LLM 应用范式之一。它结合了：
- **检索的精确性**：从文档库中找到真实信息
- **生成的灵活性**：用 LLM 组织语言，生成自然回答

## 🏗️ 项目结构

```
rag-demo/
├── README.md               # ← 你现在看到的
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── app.py                  # Streamlit Web UI
├── data/                   # 示例文档存放目录
│   └── sample_intro.md
├── docs/                   # 详细文档
│   ├── architecture.md     # 架构设计
│   ├── quickstart.md       # 快速入门
│   └── api.md              # API 参考
└── src/                    # Python 源码
    ├── config.py           # 配置管理
    ├── document_loader.py  # 文档加载
    ├── text_splitter.py    # 文本分块
    ├── embeddings.py       # 向量嵌入
    ├── vector_store.py     # 向量存储 (ChromaDB)
    ├── retriever.py        # 检索器
    ├── generator.py        # 生成器 (Claude API)
    ├── rag_pipeline.py     # 核心编排
    └── cli.py              # 命令行入口
```

## 🚀 五分钟上手

### 1. 安装

```bash
cd rag-demo
pip install -r requirements.txt
```

### 2. 配置（可选）

```bash
cp .env.example .env
# 编辑 .env，填入你的 ANTHROPIC_API_KEY（可选）
# 不配置也能用，但答案会使用本地回退模式
```

### 3. 运行

**方式一：Web UI（推荐）**
```bash
streamlit run app.py
```

**方式二：命令行**
```bash
# 构建索引
python -m src.cli build ./data

# 单次问答
python -m src.cli ask "什么是 RAG？"

# 交互模式
python -m src.cli chat
```

### 4. 验证

在 Web UI 点击「📥 加载示例文档」，构建索引后提问：

> **"什么是 RAG 的核心优势？"**

## ⚙️ 核心技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| 文档处理 | pypdf + 自定义加载器 | PDF/MD/TXT 解析 |
| 文本分块 | 递归字符分割 | 段落→句子→字符，智能分块 |
| 嵌入模型 | sentence-transformers | 本地运行，无需 API |
| 向量存储 | ChromaDB (余弦距离) | 余弦距离，HNSW 索引，自动持久化 |
| 检索策略 | 密集向量检索 | Top-K + 相似度阈值过滤 |
| 答案生成 | Claude API + 本地回退 | 生产/演示双模式 |

## 📖 学习路线

建议阅读顺序：

1. **`docs/quickstart.md`** - 快速上手，跑通全流程
2. **`docs/architecture.md`** - 理解架构设计
3. **`src/` 源码** - 按依赖顺序阅读：
   - `config.py` → `document_loader.py` → `text_splitter.py`
   - `embeddings.py` → `vector_store.py`
   - `retriever.py` → `generator.py`
   - `rag_pipeline.py`（核心编排）

每个源文件头部都有详细的架构注释和设计说明。
