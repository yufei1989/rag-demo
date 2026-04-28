"""
文本嵌入模块

职责: 将文本转换为向量表示（Embedding），使语义相似的文本在向量空间中靠近。
设计原则:
  - 默认使用 TF-IDF (无需下载，完全离线)，保证开箱即用
  - 可选升级为 sentence-transformers (语义理解更强，但需下载模型)
  - 统一的接口，切换模型只需修改配置

什么是 Embedding？
  "猫追老鼠"  →  [0.12, -0.45, 0.78, ...]  (384维向量)
  "猫抓老鼠"  →  [0.11, -0.44, 0.76, ...]  (向量距离近 ✔)
  "今天天气"  →  [-0.33, 0.21, -0.15, ...]  (向量距离远 ✗)

TF-IDF vs Sentence-Transformers:
  TF-IDF:    基于词频统计，速度快，完全离线，无下载 (适合原型)
  ST:        基于深度神经网络，语义理解强，需下载模型 (适合生产)
"""

from typing import List

import numpy as np


class TfidfEmbedding:
    """
    基于 TF-IDF 的文本嵌入（完全离线，无需下载）

    工作原理:
      TF (词频): 词在文档中出现的次数
      IDF (逆文档频率): log(总文档数 / 包含该词的文档数)
      TF-IDF = TF × IDF  → 对"重要但稀有"的词赋予更高权重

    优点: 完全离线，零下载，速度快
    缺点: 无法理解语义（"苹果好吃"和"苹果公司"的向量距离较远）
          依赖分词，对同义词不敏感
    """

    def __init__(self):
        self._vectorizer = None
        self.dimension = 0
        self._fitted = False

    def _build_vocabulary(self, texts: List[str]):
        """从文本中学习词表并构建向量器"""
        from sklearn.feature_extraction.text import TfidfVectorizer

        print(f"  ⏳ 正在构建 TF-IDF 词表 (共 {len(texts)} 条文本)...")
        self._vectorizer = TfidfVectorizer(
            max_features=5000,      # 最多 5000 个特征词
            analyzer="char_wb",     # 基于字的 n-gram (中英文混合友好)
            ngram_range=(2, 4),     # 2~4 字 n-gram，更好捕捉中文语义
            min_df=1,
            max_df=0.85,
        )
        self._vectorizer.fit(texts)
        self.dimension = len(self._vectorizer.get_feature_names_out())
        self._fitted = True
        print(f"  ✓ TF-IDF 词表构建完成 (维度: {self.dimension})")

    def embed(self, texts: List[str]) -> np.ndarray:
        """将文本列表转换为 TF-IDF 向量矩阵"""
        if not self._fitted:
            self._build_vocabulary(texts)
        embeddings = self._vectorizer.transform(texts).toarray()
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """将单个查询文本转为向量"""
        if not self._fitted:
            raise RuntimeError("请先调用 embed() 构建词表，或使用 TfidfEmbedding.with_corpus()")
        embedding = self._vectorizer.transform([text]).toarray()
        return np.array(embedding, dtype=np.float32)

    @classmethod
    def with_corpus(cls, texts: List[str]) -> "TfidfEmbedding":
        """从语料库创建并初始化"""
        inst = cls()
        inst._build_vocabulary(texts)
        return inst


class SentenceTransformerEmbedding:
    """
    基于 sentence-transformers 的深度语义嵌入（需下载模型）

    使用方式（需安装 sentence-transformers）:
        pip install sentence-transformers

    推荐模型:
      - all-MiniLM-L6-v2 (80MB, 英文佳, 384维)
      - BAAI/bge-large-zh-v1.5 (1.3GB, 中文佳)

    如果下载失败，设置环境变量:
        export HF_ENDPOINT=https://hf-mirror.com
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self.dimension = 0

    def _lazy_load_model(self):
        """延迟加载模型（首次使用时才下载）"""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "请安装 sentence-transformers: pip install sentence-transformers\n"
                    "或者你可以使用 TfidfEmbedding（无需安装，完全离线）"
                )
            print(f"⏳ 正在加载嵌入模型: {self.model_name} ...")
            self._model = SentenceTransformer(self.model_name)
            self.dimension = self._model.get_sentence_embedding_dimension()
            print(f"✓ 模型加载完成 (维度: {self.dimension})")

    def embed(self, texts: List[str]) -> np.ndarray:
        """将文本列表转换为深度语义向量矩阵"""
        self._lazy_load_model()
        embeddings = self._model.encode(texts, show_progress_bar=True)
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """将单个查询文本转为向量"""
        self._lazy_load_model()
        embedding = self._model.encode(text, show_progress_bar=False)
        return np.array([embedding], dtype=np.float32)


class EmbeddingFactory:
    """
    嵌入模型工厂

    根据配置自动选择合适的嵌入方式:
      - "tfidf" → TfidfEmbedding (默认，离线)
      - "st"    → SentenceTransformerEmbedding (需要下载)
      - model名 → SentenceTransformerEmbedding (指定模型)
    """

    @staticmethod
    def create(model_name_or_type: str = "tfidf") -> object:
        if model_name_or_type.lower() == "tfidf":
            return TfidfEmbedding()
        elif model_name_or_type.lower() == "st":
            return SentenceTransformerEmbedding("all-MiniLM-L6-v2")
        elif model_name_or_type.startswith("all-") or model_name_or_type.startswith("BAAI/"):
            return SentenceTransformerEmbedding(model_name_or_type)
        else:
            # 默认使用 TF-IDF
            return TfidfEmbedding()


# 为了方便，默认导出 TF-IDF
LocalEmbedding = TfidfEmbedding
