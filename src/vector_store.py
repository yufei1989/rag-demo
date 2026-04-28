"""
向量存储模块

职责: 存储文本块的向量表示，支持高效的相似性搜索。
设计原则:
  - 使用 ChromaDB 作为向量数据库后端
  - 自动持久化到磁盘，无需手动 save/load
  - 使用余弦距离进行语义相似度搜索
  - 封装增删查操作，隐藏底层实现细节

ChromaDB 特性:
  - 嵌入式向量数据库，零配置启动
  - 自动持久化到 SQLite + HNSW 索引
  - 内置余弦距离、欧氏距离、内积等多种距离度量
  - 支持按元数据过滤
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    raise ImportError("请先安装 chromadb: pip install chromadb")


class VectorStore:
    """
    基于 ChromaDB 的向量存储

    数据组织:
      {path}/
        chroma.sqlite3    - ChromaDB SQLite 持久化文件（包含向量 + 元数据）
    """

    def __init__(self, dimension: int = 384, persist_path: Optional[str] = None):
        self.dimension = dimension
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None
        self._chunks: List[Dict] = []  # 内存中的文本块缓存（用于快速访问）

        # 如果提供路径且已存在 chromadb 存储，自动加载
        if persist_path:
            self._init_client(persist_path)
            if self._collection_exists():
                self._load_chunks_from_db()

    # ── 内部初始化 ──

    def _init_client(self, path: str):
        """初始化 ChromaDB 持久化客户端"""
        os.makedirs(path, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=path,
            settings=Settings(allow_reset=False, anonymized_telemetry=False),
        )

    def _collection_exists(self) -> bool:
        """检查 rag_demo 集合是否已存在"""
        try:
            self._collection = self._client.get_collection("rag_demo")
            return True
        except Exception:
            self._collection = None
            return False

    def _get_or_create_collection(self):
        """获取或创建集合（使用余弦距离）"""
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name="rag_demo",
                metadata={"hnsw:space": "cosine"},
            )

    def _load_chunks_from_db(self):
        """从 ChromaDB 恢复 chunks 内存缓存"""
        try:
            all_data = self._collection.get()
            if all_data and all_data.get("documents"):
                self._chunks = [
                    {"content": doc, "metadata": meta}
                    for doc, meta in zip(all_data["documents"], all_data["metadatas"])
                ]
        except Exception:
            self._chunks = []

    # ── 公开 API ──

    def add(self, embeddings: np.ndarray, chunks: List[Dict]):
        """
        添加向量和对应的文本块

        参数:
            embeddings: 向量矩阵, shape=(n, dimension)
            chunks: 文本块列表, 每个元素包含 content 和 metadata
        """
        if not self._client:
            raise RuntimeError("请先调用 VectorStore 的 save() 或 load() 初始化持久化路径")

        self._get_or_create_collection()

        # 生成唯一 ID（基于现有数量）
        start_id = self._collection.count()
        ids = [f"chunk_{start_id + i}" for i in range(len(chunks))]

        # 提取文本和元数据
        documents = [chunk["content"] for chunk in chunks]
        metadatas = []
        for chunk in chunks:
            meta = dict(chunk.get("metadata", {}))
            # 确保 metadata 可 JSON 序列化（ChromaDB 要求）
            for k, v in meta.items():
                if not isinstance(v, (str, int, float, bool, type(None))):
                    meta[k] = str(v)
            metadatas.append(meta)

        # ChromaDB 要求向量为 Python list
        embeddings_list = np.array(embeddings, dtype=np.float32).tolist()

        self._collection.add(
            embeddings=embeddings_list,
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )
        self._chunks.extend(chunks)
        print(f"  ✓ 已添加 {len(chunks)} 个文本块 (总计: {self._collection.count()})")

    def search(self, query_vector: np.ndarray, top_k: int = 4) -> List[Tuple[Dict, float]]:
        """
        搜索最相似的文本块

        参数:
            query_vector: 查询向量, shape=(1, dimension)
            top_k: 返回 top-K 结果

        返回:
            List[Tuple[Dict, float]]: (文本块, 相似度分数) 列表
        """
        if not self._collection or self._collection.count() == 0:
            return []

        query_list = np.array(query_vector, dtype=np.float32).tolist()
        n_results = min(top_k, self._collection.count())

        results = self._collection.query(
            query_embeddings=query_list,
            n_results=n_results,
        )

        # ChromaDB 余弦距离: 0 = 完全相同, 1 = 完全不同
        # 转换为相似度: similarity = 1 - distance
        parsed = []
        for i in range(n_results):
            doc = results["documents"][0][i] if results["documents"] else ""
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 1.0
            similarity = max(0.0, 1.0 - distance)  # 余弦距离 → 相似度

            chunk = {"content": doc, "metadata": meta}
            parsed.append((chunk, round(similarity, 4)))

        return parsed

    def save(self, path: str):
        """
        持久化到磁盘（ChromaDB 自动持久化，本操作主要用于路径初始化）

        ChromaDB 的 PersistentClient 会在每次写入时自动写入磁盘。
        首次调用 save() 会建立持久化连接。
        """
        os.makedirs(path, exist_ok=True)
        if not self._client:
            self._init_client(path)
            if self._chunks:
                # 已有内存数据，同步到 DB
                self._get_or_create_collection()
                self.add_from_chunks()
        print(f"  ✓ 向量存储已保存至: {path}")

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        """
        从磁盘加载向量存储

        参数:
            path: ChromaDB 持久化目录路径

        返回:
            VectorStore: 恢复后的向量存储对象
        """
        chroma_db = os.path.join(path, "chroma.sqlite3")
        if not os.path.exists(chroma_db):
            raise FileNotFoundError(f"向量存储不存在于: {path} (未找到 {chroma_db})")

        store = cls(persist_path=path)
        print(f"  ✓ 已加载向量存储 (共 {store.size} 个文本块)")
        return store

    def reset(self):
        """重置向量库（清空所有数据）"""
        if self._client:
            try:
                self._client.delete_collection("rag_demo")
            except Exception:
                pass
            self._collection = None
            self._chunks = []

    @property
    def size(self) -> int:
        """返回文本块（向量）总数"""
        if self._collection:
            return self._collection.count()
        return len(self._chunks)

    @property
    def chunks(self) -> List[Dict]:
        """返回所有缓存的文本块"""
        return self._chunks

    @chunks.setter
    def chunks(self, value: List[Dict]):
        self._chunks = value
