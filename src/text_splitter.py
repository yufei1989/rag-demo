"""
文本分块模块

职责: 将长文档切分成适合检索和 LLM 上下文窗口的文本块。
设计原则:
  - 递归分块: 优先在段落/句子边界处切割
  - 重叠策略: 相邻块保留重叠文本，避免信息断裂
  - 元数据传递: 每个块携带来源文档信息

核心概念:
  ┌─────────────────────────────────────────────┐
  │  原始文档                                      │
  │  [第1段][第2段][第3段][第4段][第5段][第6段]...   │
  └─────────────────────────────────────────────┘
                          ↓ 分块
  ┌────────────┐ ┌────────────┐ ┌────────────┐
  │ Chunk 1    │ │ Chunk 2    │ │ Chunk 3    │
  │ [1][2][3]  │─→[3][4][5]  │─→[5][6][7]  │
  └────────────┘ └────────────┘ └────────────┘
       ↑              ↑              ↑
    重叠部分        重叠部分        重叠部分
"""

from typing import List

from src.document_loader import Document


class RecursiveCharacterTextSplitter:
    """
    递归字符文本分割器

    按优先级尝试不同分隔符: 段落(\\n\\n) → 句号 → 逗号 → 字符
    这种方式能最大程度保持语义完整性。

    参数:
        chunk_size: 每块最大字符数
        chunk_overlap: 块间重叠字符数
        separators: 分隔符优先级列表（从高到低）
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: List[str] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", "！", "？", "，", ","]

    def split_text(self, text: str) -> List[str]:
        """将文本递归切分为块"""
        return self._split(text, self.separators)

    def _split(self, text: str, separators: List[str]) -> List[str]:
        """递归分割核心逻辑"""
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # 没有更多分隔符，按字符数强制切割
            return self._split_by_size(text)

        separator = separators[0]
        remaining_separators = separators[1:]

        # 尝试用当前分隔符切割
        chunks = self._split_with_separator(text, separator)

        # 如果切分有效（多于一块），对每块递归处理
        if len(chunks) > 1:
            result = []
            for chunk in chunks:
                if len(chunk) > self.chunk_size:
                    result.extend(self._split(chunk, remaining_separators))
                else:
                    result.append(chunk)
            return result

        # 当前分隔符无效，尝试下一个
        return self._split(text, remaining_separators)

    def _split_with_separator(self, text: str, separator: str) -> List[str]:
        """使用指定分隔符切分文本"""
        parts = text.split(separator)
        chunks = []
        current_chunk = ""

        for part in parts:
            # 尝试加入当前部分
            candidate = current_chunk + (separator if current_chunk else "") + part
            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = part

        if current_chunk:
            chunks.append(current_chunk)

        return chunks if chunks else [text]

    def _split_by_size(self, text: str) -> List[str]:
        """回退策略: 按固定字符数切割"""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
        return chunks

    def split_documents(self, documents: List[Document]) -> List[dict]:
        """
        将文档列表切分成带元数据的块

        返回:
            List[dict]: 每个元素包含:
                - content: 文本内容
                - metadata: 来源文档元数据
        """
        all_chunks = []
        for doc in documents:
            chunks = self.split_text(doc.content)
            for i, chunk in enumerate(chunks):
                all_chunks.append({
                    "content": chunk,
                    "metadata": {
                        **doc.metadata,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                    },
                })
        return all_chunks
