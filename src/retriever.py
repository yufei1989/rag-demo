"""
检索模块

职责: 接收查询，返回最相关的文档片段（检索是 RAG 的"R"）。
设计原则:
  - 将 Embedding + Vector Search 组合为完整检索流程
  - 支持在检索后显示分数，帮助调参
  - 提供格式化上下文输出（直接供 LLM 使用）

RAG 检索流程:
  用户问题
     ↓
  1. 嵌入查询 (embed_query)
     ↓
  2. 向量搜索 (vector_store.search)
     ↓
  3. 返回 Top-K 文本块
     ↓
  4. 格式化为 LLM 上下文
"""

from typing import List, Tuple

from src.embeddings import LocalEmbedding
from src.vector_store import VectorStore


class Retriever:
    """
    检索器: 将用户问题转化为相关文档片段

    使用方式:
        retriever = Retriever(embedder, vector_store)
        results = retriever.retrieve("什么是 RAG？")
    """

    def __init__(self, embedder: LocalEmbedding, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> List[Tuple[dict, float]]:
        """
        检索与查询最相关的文档片段

        参数:
            query:     用户问题
            top_k:     返回结果数量
            min_score: 最低相似度阈值（过滤低质量结果）

        返回:
            List[Tuple[dict, float]]: [(文本块, 相似度分数), ...]
        """
        # 1. 将查询转为向量
        query_vector = self.embedder.embed_query(query)

        # 2. 向量搜索
        results = self.vector_store.search(query_vector, top_k=top_k)

        # 3. 过滤低分结果
        results = [(chunk, score) for chunk, score in results if score >= min_score]

        return results

    def format_context(self, results: List[Tuple[dict, float]]) -> str:
        """
        将检索结果格式化为 LLM 可用的上下文文本

        LLM 看到的格式:
        ┌────────────────────────────────────────┐
        │ [来源: 文档1.pdf]                        │
        │ 文档内容...                              │
        │                                         │
        │ [来源: 文档2.md]                        │
        │ 文档内容...                              │
        └────────────────────────────────────────┘
        """
        sections = []
        for i, (chunk, score) in enumerate(results, 1):
            source = chunk["metadata"].get("file_name", "未知来源")
            sections.append(
                f"[来源 {i}: {source} (相关性: {score:.3f})]\n"
                f"{chunk['content']}\n"
            )
        return "\n---\n".join(sections)
