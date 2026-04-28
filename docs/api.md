# 📖 RAG Demo API 参考

本文档详细说明 RAG Demo 各模块的公共 API。

---

## 一、配置模块 `src.config`

### `class RAGConfig`

集中管理所有 RAG 配置，从 `.env` 和环境变量读取。

**属性:**

| 属性 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `anthropic_api_key` | `str\|None` | `os.getenv("ANTHROPIC_API_KEY")` | Claude API Key |
| `llm_model` | `str` | `claude-sonnet-4-20250514` | Claude 模型名 |
| `embedding_model` | `str` | `all-MiniLM-L6-v2` | 嵌入模型名 |
| `chunk_size` | `int` | `500` | 文本块大小（字符） |
| `chunk_overlap` | `int` | `100` | 块间重叠（字符） |
| `top_k` | `int` | `4` | 检索返回数量 |
| `vector_store_path` | `str` | `./vector_store` | 向量库存储路径 |
| `supported_extensions` | `tuple` | `(".txt",".md",".pdf")` | 支持的文件格式 |

---

## 二、文档加载 `src.document_loader`

### `class Document`

统一文档数据结构。

| 属性 | 类型 | 说明 |
|------|------|------|
| `content` | `str` | 文档纯文本内容 |
| `metadata` | `dict` | 元数据（文件名、路径等） |
| `source` | `str` | 来源标识 |

### `class DocumentLoader`

文档加载器工厂，根据扩展名自动选择加载器。

**`load(file_path: str) -> Document`** - 加载单个文件

**`load_directory(directory_path: str) -> List[Document]`** - 批量加载目录中所有支持的文档

支持格式: `.txt`, `.md`, `.pdf`

---

## 三、文本分块 `src.text_splitter`

### `class RecursiveCharacterTextSplitter`

递归字符文本分割器。

**`__init__(chunk_size=500, chunk_overlap=100, separators=None)`**

- `separators`: 分隔符优先级列表，默认 `["\n\n", "\n", "。", ".", "！", "？", "，", ","]`

**`split_text(text: str) -> List[str]`** - 将文本切分为块

**`split_documents(documents: List[Document]) -> List[dict]`** - 将文档列表切分

返回的 dict 格式:
```python
{
    "content": "文本内容",
    "metadata": {
        "file_name": "doc.md",
        "file_path": "/path/doc.md",
        "chunk_index": 0,
        "total_chunks": 5,
    }
}
```

---

## 四、嵌入模型 `src.embeddings`

### `class LocalEmbedding`

基于 sentence-transformers 的本地嵌入模型。

**`__init__(model_name="all-MiniLM-L6-v2")`**

**`embed(texts: List[str]) -> np.ndarray`** - 批量嵌入，返回 shape=(n, dim) 的 float32 矩阵

**`embed_query(text: str) -> np.ndarray`** - 单个查询嵌入，返回 shape=(1, dim)

---

## 五、向量存储 `src.vector_store`

### `class VectorStore`

基于 ChromaDB 的向量存储。

**`__init__(dimension=384)`** - 创建向量库

**`add(embeddings: np.ndarray, chunks: List[dict])`** - 添加向量和对应的文本块

**`search(query_vector: np.ndarray, top_k=4) -> List[Tuple[dict, float]]`** - 搜索最相似文本块

返回格式: `[(chunk_dict, similarity_score), ...]`

**`save(path: str)`** - 持久化到磁盘（自动创建 chroma.sqlite3）

**`VectorStore.load(path: str) -> VectorStore`** - 从磁盘加载

**`size -> int`** - 向量总数

---

## 六、检索器 `src.retriever`

### `class Retriever`

将查询转化为相关文档片段。

**`__init__(embedder: LocalEmbedding, vector_store: VectorStore)`**

**`retrieve(query: str, top_k=4, min_score=0.0) -> List[Tuple[dict, float]]`**

检索流程: 查询嵌入 → 向量搜索 → 分数过滤

**`format_context(results) -> str`** - 将检索结果格式化为 LLM 上下文

---

## 七、生成器 `src.generator`

### `class Generator`

生成器工厂，自动选择 Claude API 或本地回退。

**`__init__(api_key: str|None, model="claude-sonnet-4-20250514")`**

- 有 `api_key` 时使用 `ClaudeGenerator`
- 为 `None` 时使用 `LocalFallbackGenerator`（显示检索结果）

**`generate(query: str, context: str) -> str`** - 生成答案

### `class ClaudeGenerator`

Claude API 生成器。

- System Prompt 要求模型只基于提供的上下文回答
- 自动处理 API 错误
- 支持对检索内容按来源标注引用

### `class LocalFallbackGenerator`

本地回退生成器，无需 API Key。

- 提取并展示检索到的文档片段
- 提示用户配置 API Key 以获得 AI 生成答案

---

## 八、RAG 编排 `src.rag_pipeline`

### `class RAGPipeline`

完整的 RAG 流程编排。

**`__init__(config: RAGConfig)`**

**`build_index(source: str, force_rebuild=False) -> int`**

构建向量索引的完整流程:
1. 检查缓存（可跳过）
2. 加载文档（文件或目录）
3. 文本分块
4. 嵌入向量化
5. 存入 ChromaDB
6. 持久化到磁盘

返回索引的文本块数量。

**`ask(query: str, top_k=None) -> dict`**

执行 RAG 问答流程。

```python
result = pipeline.ask("什么是 RAG？")
# result = {
#     "answer": "...",          # 生成的答案
#     "source_chunks": [...],   # 检索到的文档块
#     "retrieval_time": 0.15,   # 检索耗时（秒）
#     "generation_time": 1.2,   # 生成耗时（秒）
# }
```

**`get_sources_info() -> List[dict]`** - 返回已索引文档信息

---

## 九、命令行 `src.cli`

### 命令一览

```bash
# 构建索引
python -m src.cli build [source] [--force]

# 单次问答
python -m src.cli ask <query> [--source PATH] [--top-k N]

# 交互模式
python -m src.cli chat [--source PATH]
```

### 参数说明

| 命令 | 参数 | 说明 |
|------|------|------|
| build | `source` | 文档目录或文件路径（默认 ./data） |
| build | `--force` | 强制重建索引 |
| ask | `query` | 问题内容 |
| ask | `--source` | 文档目录路径（默认 ./data） |
| ask | `--top-k` | 检索文档块数量（默认 4） |
| chat | `--source` | 文档目录路径（默认 ./data） |
