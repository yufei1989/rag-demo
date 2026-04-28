"""
RAG Demo - Streamlit Web UI

启动方式:
    cd rag-demo
    streamlit run app.py

功能:
  - 文档上传与索引构建
  - 基于 RAG 的智能问答
  - 检索结果可视化（查看命中文档块）
  - 索引管理（查看/重建）
"""

import os
import sys
import tempfile

import streamlit as st

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import RAGConfig
from src.rag_pipeline import RAGPipeline


# ── 页面配置 ──

st.set_page_config(
    page_title="RAG Demo - 智能文档问答",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── 初始化 Session State ──

def init_session():
    """初始化 Streamlit session state"""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "config" not in st.session_state:
        st.session_state.config = RAGConfig()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index_info" not in st.session_state:
        st.session_state.index_info = None
    if "api_key_configured" not in st.session_state:
        st.session_state.api_key_configured = bool(st.session_state.config.anthropic_api_key)


init_session()


# ── 常量与函数定义 ──
SAMPLE_DOC = """# RAG (Retrieval-Augmented Generation) 技术介绍

## 什么是 RAG？

Retrieval-Augmented Generation（检索增强生成）是一种将信息检索系统与大型语言模型（LLM）相结合的 AI 架构。它通过在生成回答之前，先从外部知识库中检索相关信息，然后将这些信息作为上下文提供给 LLM，从而显著提高生成内容的准确性和可靠性。

## RAG 的核心组件

### 1. 文档处理（Document Processing）
- **文档加载**: 支持多种格式（TXT、PDF、Markdown 等）
- **文本分块**: 将长文档切分为语义完整的片段（通常 256-1024 tokens）
- **分块策略**: 固定大小、递归分割、语义分割等

### 2. 嵌入模型（Embedding Model）
- 将文本转换为高维向量表示
- 常用模型: OpenAI text-embedding-3-small, sentence-transformers, BGE
- 关键指标: 维度大小、推理速度、语义理解能力

### 3. 向量数据库（Vector Database）
- 存储和管理文本向量
- 支持相似性搜索（余弦相似度、内积、欧氏距离）
- 常用方案: FAISS（本地）、ChromaDB、Pinecone（云端）

### 4. 检索器（Retriever）
- 将用户查询转为向量，在向量库中搜索最相似的文档块
- 返回 Top-K 个最相关的文本片段
- 检索策略: 稀疏检索（BM25）、密集检索（Dense）、混合检索（Hybrid）

### 5. 生成器（Generator）
- 基于检索结果构建 Prompt，调用 LLM 生成答案
- 要求 LLM 仅使用提供的上下文回答
- 可以包含引用来源

## RAG 的工作流程

```
用户问题
    │
    ▼
┌─────────────┐
│ 查询嵌入     │ ← 嵌入模型
└──────┬──────┘
       │
       ▼
┌─────────────┐    ┌─────────────────┐
│ 向量检索     │ ←─│ 向量数据库       │
│ (Top-K)     │    │ (已索引的文档块)  │
└──────┬──────┘    └─────────────────┘
       │
       ▼
┌─────────────┐
│ 构建上下文   │ ← 检索到的文档片段
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ LLM 生成    │ ← Claude API
└──────┬──────┘
       │
       ▼
   最终答案
```

## RAG 的三大优势

### 1. 解决幻觉问题
LLM 有时会生成看似合理但实际错误的内容（幻觉）。RAG 通过提供真实的检索内容作为参考，大幅降低幻觉率。

### 2. 知识实时性
传统 LLM 的知识有截止日期（如 Claude 的知识截止于 2025 年初）。RAG 可以让模型访问最新信息，无需重新训练。

### 3. 私有知识支持
企业可以用 RAG 将内部文档、技术手册、产品规格等私有知识注入 LLM，而无需微调模型。

## RAG vs 微调

| 维度 | RAG | 微调 (Fine-tuning) |
|------|-----|-------------------|
| 知识更新 | 即时更新文档即可 | 需要重新训练 |
| 成本 | 低（仅需向量存储） | 高（GPU 训练成本） |
| 适合场景 | 知识密集型问答 | 格式/风格模仿 |
| 幻觉控制 | 强（有参考来源） | 弱（依赖模型记忆） |
| 私密性 | 数据不外传 | 数据用于训练 |

## 进阶话题

### 高级检索策略
- **HyDE (Hypothetical Document Embeddings)**: 先生成假设答案，再用假设答案检索
- **Multi-Query**: 将用户问题扩展为多个子问题，分别检索后合并
- **RAG-Fusion**: 多路检索 + 结果重排序

### 分块优化
- **Small-to-Big**: 用小块检索，用大块生成
- **滑动窗口**: 保持块之间的上下文连续性
- **Metadata 过滤**: 按文档来源、日期等元数据过滤

### 评估指标
- **检索质量**: Recall@K, MRR, NDCG
- **生成质量**: 答案准确率、忠实度（Faithfulness）、完整性

## 总结

RAG 是目前最实用的 LLM 应用范式之一，它巧妙地结合了检索系统的精确性和生成模型的灵活性。无论是构建企业知识库、智能客服还是文档分析工具，RAG 都是首选的架构方案。
"""


def _create_sample_document():
    """在 data 目录创建示例文档"""
    sample_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data",
        "rag_intro.md",
    )
    os.makedirs(os.path.dirname(sample_path), exist_ok=True)
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_DOC)
    st.success("✅ 示例文档已创建: data/rag_intro.md")


# ── 构建索引逻辑 ──

def build_index(force_rebuild: bool = False):
    """构建或重建向量索引"""
    with st.spinner("正在构建索引，这可能需要一些时间..."):
        try:
            config = RAGConfig()
            pipeline = RAGPipeline(config)

            # 如果有上传的文件，保存到临时目录
            if uploaded_files:
                temp_dir = tempfile.mkdtemp()
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(temp_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                pipeline.build_index(temp_dir, force_rebuild=force_rebuild)
            else:
                # 使用 data 目录
                data_dir = config.vector_store_path if os.path.exists(config.vector_store_path + "/chroma.sqlite3") else "./data"
                pipeline.build_index(data_dir, force_rebuild=force_rebuild)

            st.session_state.pipeline = pipeline
            st.session_state.index_info = pipeline.get_sources_info()
            st.session_state.messages = []
            st.success(f"✅ 索引构建完成！共 {pipeline.vector_store.size} 个文本块")
            st.rerun()

        except Exception as e:
            st.error(f"❌ 构建失败: {e}")


# ── 侧边栏: 配置和索引管理 ──

with st.sidebar:
    st.title("📚 RAG Demo")
    st.markdown("基于检索增强生成的智能文档问答系统")

    st.divider()

    # API 状态
    st.subheader("🔑 API 状态")
    if st.session_state.api_key_configured:
        st.success("✅ Claude API 已配置")
    else:
        st.warning("⚠️ 使用本地回退模式")
        st.caption("设置 .env 中的 ANTHROPIC_API_KEY 启用 AI 生成")

    st.divider()

    # 文档上传 / 索引构建
    st.subheader("📄 文档管理")

    uploaded_files = st.file_uploader(
        "上传文档文件 (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
        help="支持 TXT、Markdown 和 PDF 格式",
    )

    col1, col2 = st.columns(2)

    with col1:
        build_clicked = st.button(
            "🔨 构建索引",
            use_container_width=True,
            type="primary",
        )

    with col2:
        rebuild_clicked = st.button(
            "🔄 重建索引",
            use_container_width=True,
        )

    # 内置示例
    st.divider()
    st.caption("💡 没有文档？使用内置示例:")
    if st.button("📥 加载示例文档", use_container_width=True):
        _create_sample_document()
        st.rerun()

    st.divider()

    # 检索参数
    st.subheader("⚙️ 检索参数")
    top_k = st.slider(
        "检索文档块数量 (Top-K)",
        min_value=1,
        max_value=10,
        value=st.session_state.config.top_k,
        help="值越大，提供给 LLM 的上下文越丰富，但可能引入噪音",
    )

    # 索引状态
    if st.session_state.index_info:
        st.divider()
        st.subheader("📊 索引状态")
        for info in st.session_state.index_info:
            st.text(f"📄 {info['file_name']}: {info['chunks']} 块")

    st.divider()
    st.caption("RAG Demo v1.0 | Built with ❤️")


# 处理按钮点击
if build_clicked:
    build_index(force_rebuild=False)

if rebuild_clicked:
    build_index(force_rebuild=True)


# ── 主界面: 对话区域 ──

st.title("💬 智能文档问答")

# 欢迎提示
if not st.session_state.index_info:
    st.info(
        "👋 欢迎使用 RAG Demo！请先在左侧侧边栏上传文档并构建索引。\n\n"
        "**快速开始:**\n"
        "1. 点击「📥 加载示例文档」使用内置示例\n"
        "2. 或上传你自己的文档 (.txt, .md, .pdf)\n"
        "3. 点击「🔨 构建索引」\n"
        "4. 在下方输入问题"
    )

# 展示已有消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📎 查看来源文档"):
                for chunk, score in msg["sources"]:
                    source = chunk["metadata"].get("file_name", "未知")
                    st.caption(f"📄 {source} | 相关性: {score:.3f}")
                    st.text(chunk["content"][:300] + ("..." if len(chunk["content"]) > 300 else ""))

# 输入框
if prompt := st.chat_input("请输入关于文档的问题..."):
    # 检查索引
    if not st.session_state.pipeline:
        # 尝试加载现有索引
        try:
            config = RAGConfig()
            pipeline = RAGPipeline(config)
            pipeline.build_index("./data")
            st.session_state.pipeline = pipeline
            st.session_state.index_info = pipeline.get_sources_info()
        except Exception as e:
            st.error(f"请先构建索引: {e}")
            st.stop()

    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 获取回答
    with st.chat_message("assistant"):
        with st.spinner("🔍 正在检索..."):
            try:
                result = st.session_state.pipeline.ask(prompt, top_k=top_k)

                answer = result["answer"]
                sources = result["source_chunks"]

                st.markdown(answer)

                # 显示来源
                if sources:
                    with st.expander("📎 查看来源文档"):
                        for chunk, score in sources:
                            source = chunk["metadata"].get("file_name", "未知")
                            st.caption(f"📄 {source} | 相关性: {score:.3f}")
                            st.text(chunk["content"][:300] + ("..." if len(chunk["content"]) > 300 else ""))

                # 性能信息
                st.caption(
                    f"⏱ 检索: {result['retrieval_time']}s | "
                    f"生成: {result['generation_time']}s | "
                    f"模式: {'Claude API' if st.session_state.api_key_configured else '本地回退'}"
                )

                # 保存到 session
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                st.error(f"❌ 生成回答失败: {e}")
