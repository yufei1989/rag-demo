# 🚀 RAG Demo 快速入门指南

本文档将引导你在 5 分钟内跑通 RAG 系统。

## 前置条件

- Python 3.10+
- pip

## Step 1: 安装依赖

```bash
cd rag-demo
pip install -r requirements.txt
```

首次安装可能需要 2-3 分钟（需下载 scikit-learn（TF-IDF）和 ChromaDB）。

## Step 2: 准备文档

项目已内置一个示例文档 `data/sample_intro.md`，内容涵盖：
- 向量数据库介绍
- Embedding 模型原理
- 文本分块策略
- RAG 系统评估

你也可以放入自己的文档（支持 `.txt`, `.md`, `.pdf`）。

## Step 3: 运行 Web UI

```bash
streamlit run app.py
```

浏览器将自动打开 `http://localhost:8501`。

### 在 UI 中:

1. **加载示例文档**: 点击左侧边栏的「📥 加载示例文档」
2. **构建索引**: 点击「🔨 构建索引」，等待约 10-30 秒（首次运行需下载嵌入模型）
3. **提问**: 在底部输入框输入问题

### 试试这些问题:

```
Q: 什么是向量数据库？
Q: Embedding 模型的距离度量方式有哪些？
Q: 文本分块有哪些方法？
Q: 什么是 RAG？
```

## Step 4: 命令行使用

```bash
# 构建索引
python -m src.cli build ./data

# 单次提问
python -m src.cli ask "什么是向量数据库？"

# 交互式问答
python -m src.cli chat
```

## Step 5: 配置 Claude API（可选）

让 AI 生成更智能的回答，而不是仅展示检索结果：

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 API Key
# 获取地址: https://console.anthropic.com/
```

```env
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
LLM_MODEL=claude-sonnet-4-20250514
```

配置后重启：

```bash
streamlit run app.py    # Web UI
# 或
python -m src.cli chat  # CLI
```

## Step 6: 使用自己的文档

### 方式一：放入 data 目录

```bash
cp your_document.pdf rag-demo/data/
# 然后在 UI 中重建索引
```

### 方式二：通过 Web UI 上传

1. 在侧边栏点击「上传文档」
2. 选择文件
3. 点击「构建索引」

### 方式三：命令行指定目录

```bash
python -m src.cli build /path/to/your/docs
python -m src.cli chat --source /path/to/your/docs
```

## 进阶调参

编辑 `.env` 文件调整 RAG 参数：

```env
# 文本分块大小（字符数）
CHUNK_SIZE=500

# 块间重叠（字符数）
CHUNK_OVERLAP=100

# 检索返回数量
TOP_K=4

# 嵌入模型（中文场景推荐）
EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5
```

## 故障排查

| 问题 | 解决方案 |
|------|---------|
| `ImportError: No module named ...` | 运行 `pip install -r requirements.txt` |
| 首次运行下载模型慢 | 等待下载完成（约 80MB），只需一次 |
| PDF 解析无内容 | pypdf 不支持扫描件，尝试文字版 PDF |
| Streamlit 端口冲突 | `streamlit run app.py --server.port 8502` |
