"""
配置管理模块

职责: 集中管理所有配置项，支持从 .env 文件和环境变量读取。
设计原则:
  - 所有配置集中在此文件，方便统一修改
  - 提供合理的默认值，开箱即用（仅需 API Key）
  - 所有配置项都有类型注解
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

# 加载 .env 文件（如果存在）
load_dotenv()


@dataclass
class RAGConfig:
    """RAG 系统全局配置"""

    # ── API 配置 ──
    anthropic_api_key: Optional[str] = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY")
    )
    """Anthropic API Key。如未设置，生成步骤将使用模拟回答（仅演示检索效果）。"""

    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
    )
    """Claude 模型名称。"""

    # ── 嵌入模型配置 ──
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "tfidf")
    )
    """
    嵌入模型选择:
      "tfidf"                    - 基于 TF-IDF (完全离线，无需下载，推荐原型)
      "all-MiniLM-L6-v2"         - sentence-transformers (80MB, 英文佳)
      "BAAI/bge-large-zh-v1.5"  - 适合中文的语义嵌入 (1.3GB)
    使用 sentence-transformers 需手动下载模型。
    """

    # ── 文本分块参数 ──
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    """每个文本块的最大字符数。"""

    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    """相邻文本块之间的重叠字符数，用于保持上下文连贯性。"""

    # ── 检索参数 ──
    top_k: int = int(os.getenv("TOP_K", "4"))
    """检索时返回的最相似文本块数量。"""

    # ── 向量存储路径 ──
    vector_store_path: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_PATH", "./chroma_db")
    )
    """ChromaDB 向量数据库的持久化目录路径。"""

    # ── 文档支持类型 ──
    supported_extensions: tuple = field(default_factory=lambda: (".txt", ".md", ".pdf"))
    """支持的文档文件扩展名。"""
