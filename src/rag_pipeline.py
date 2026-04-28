"""
RAG Pipeline - 核心编排模块

职责: 串联完整的 RAG 流程：加载 → 分块 → 嵌入 → 存储 → 检索 → 生成
设计原则:
  - 提供高层次接口 (build_index / ask)，隐藏内部细节
  - 支持增量构建（多次添加文档）
  - 内置缓存检查，避免重复计算

完整流程:
  用户输入文档目录
        ↓
  ┌─────────────────────────────┐
  │ 1. 加载文档 (load)           │
  │    .txt, .md, .pdf           │
  └──────────┬──────────────────┘
             ↓
  ┌─────────────────────────────┐
  │ 2. 文本分块 (split)          │
  │    500字符/块, 100重叠       │
  └──────────┬──────────────────┘
             ↓
  ┌─────────────────────────────┐
  │ 3. 嵌入向量 (embed)          │
  │    sentence-transformers     │
  └──────────┬──────────────────┘
             ↓
  ┌─────────────────────────────┐
  │ 4. 存入向量库 (store)        │
  │    ChromaDB 持久化            │
  └──────────┬──────────────────┘
             ↓
  用户提问 → 检索 (retrieve) → 生成 (generate) → 答案
"""

import os
from typing import List, Optional

from src.config import RAGConfig
from src.document_loader import DocumentLoader
from src.text_splitter import RecursiveCharacterTextSplitter
from src.embeddings import EmbeddingFactory, TfidfEmbedding
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import Generator


class RAGPipeline:
    """
    RAG 完整流程编排

    使用方式:
        config = RAGConfig()
        pipe = RAGPipeline(config)
        pipe.build_index("./data")     # 建立索引
        answer = pipe.ask("什么是RAG?") # 提问
    """

    def __init__(self, config: RAGConfig):
        self.config = config

        # 各组件初始化为 None，build_index 或 ask 时延迟初始化
        self.embedder = None
        self.vector_store: Optional[VectorStore] = None
        self.retriever: Optional[Retriever] = None
        self.generator: Optional[Generator] = None

        self._index_built = False

    def build_index(
        self,
        source: str,
        force_rebuild: bool = False,
    ) -> int:
        """
        从文档目录构建向量索引

        参数:
            source: 文档文件或目录路径
            force_rebuild: 是否强制重新构建（忽略缓存）

        返回:
            int: 索引的文本块数量
        """
        print("\n" + "=" * 60)
        print("  RAG 索引构建流程")
        print("=" * 60 + "\n")

        # 1. 检查缓存
        if not force_rebuild and self._try_load_cache():
            print("  ✓ 使用缓存的向量索引\n")
            return self.vector_store.size if self.vector_store else 0

        # 2. 加载文档
        print("[1/4] 加载文档...")
        loader = DocumentLoader()

        if os.path.isdir(source):
            docs = loader.load_directory(source)
        elif os.path.isfile(source):
            docs = [loader.load(source)]
            print(f"  ✓ 已加载: {os.path.basename(source)}")
        else:
            raise FileNotFoundError(f"路径不存在: {source}")

        if not docs:
            print("  ✗ 未找到可处理的文档")
            return 0

        print(f"\n  共加载 {len(docs)} 个文档\n")

        # 3. 文本分块
        print("[2/4] 文本分块...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunks = splitter.split_documents(docs)
        print(f"  ✓ 共生成 {len(chunks)} 个文本块\n")

        # 4. 生成嵌入向量
        print("[3/4] 生成嵌入向量...")
        self.embedder = EmbeddingFactory.create(self.config.embedding_model)
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedder.embed(texts)
        print(f"  ✓ 向量维度: {embeddings.shape[1]}\n")

        # 5. 存储到向量库
        print("[4/4] 存入向量库...")
        self.vector_store = VectorStore(
            dimension=embeddings.shape[1],
            persist_path=self.config.vector_store_path,
        )
        self.vector_store.add(embeddings, chunks)
        self.vector_store.save(self.config.vector_store_path)

        # 7. 初始化组件
        self.retriever = Retriever(self.embedder, self.vector_store)
        self._index_built = True

        print(f"\n✓ 索引构建完成! 共 {self.vector_store.size} 个文本块\n")
        return self.vector_store.size

    def ask(self, query: str, top_k: Optional[int] = None) -> dict:
        """
        回答问题: 检索 + 生成

        参数:
            query: 用户问题
            top_k: 检索数量（可选，默认使用配置值）

        返回:
            dict: {
                "answer": str,             # 生成的答案
                "source_chunks": List,     # 检索到的文档片段
                "retrieval_time": float,   # 检索耗时
                "generation_time": float,  # 生成耗时
            }
        """
        import time

        # 确保索引已构建
        if not self._index_built:
            if self.vector_store and self.vector_store.size > 0:
                # 已有索引但未初始化组件
                self.embedder = EmbeddingFactory.create(self.config.embedding_model)
                self.retriever = Retriever(self.embedder, self.vector_store)
                self._index_built = True
            else:
                raise RuntimeError("请先调用 build_index() 构建文档索引")

        # 初始化生成器（如未初始化）
        if self.generator is None:
            self.generator = Generator(
                api_key=self.config.anthropic_api_key,
                model=self.config.llm_model,
            )

        top_k = top_k or self.config.top_k

        # Step 1: 检索
        t0 = time.time()
        results = self.retriever.retrieve(query, top_k=top_k)
        retrieval_time = time.time() - t0

        if not results:
            return {
                "answer": "未找到与问题相关的文档内容。",
                "source_chunks": [],
                "retrieval_time": retrieval_time,
                "generation_time": 0,
            }

        # Step 2: 生成
        context = self.retriever.format_context(results)
        t0 = time.time()
        answer = self.generator.generate(query, context)
        generation_time = time.time() - t0

        return {
            "answer": answer,
            "source_chunks": results,
            "retrieval_time": round(retrieval_time, 3),
            "generation_time": round(generation_time, 3),
        }

    def _try_load_cache(self) -> bool:
        """尝试加载缓存的向量索引（ChromaDB 持久化文件）"""
        store_path = self.config.vector_store_path
        if os.path.exists(os.path.join(store_path, "chroma.sqlite3")):
            try:
                self.vector_store = VectorStore.load(store_path)
                self.embedder = EmbeddingFactory.create(self.config.embedding_model)
                # 如果是 TF-IDF 嵌入器，从缓存的 chunks 中恢复词表
                if isinstance(self.embedder, TfidfEmbedding) and self.vector_store.chunks:
                    texts = [c["content"] for c in self.vector_store.chunks]
                    self.embedder.embed(texts)  # 这会自动构建词表
                self.retriever = Retriever(self.embedder, self.vector_store)
                self._index_built = True
                return True
            except Exception as e:
                print(f"  ⚠ 缓存加载失败: {e}，将重新构建")
        return False

    def get_sources_info(self) -> List[dict]:
        """返回所有已索引的文档块来源信息（用于展示）"""
        if not self.vector_store:
            return []
        seen = {}
        for chunk in self.vector_store.chunks:
            name = chunk["metadata"].get("file_name", "未知")
            if name not in seen:
                seen[name] = {
                    "file_name": name,
                    "chunks": 0,
                }
            seen[name]["chunks"] += 1
        return list(seen.values())
