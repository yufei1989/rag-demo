"""
文档加载模块

职责: 从不同格式的文件中提取纯文本内容。
设计原则:
  - 每个文件格式有独立的加载器，便于扩展
  - 统一返回 Document 数据结构
  - 出错时提供清晰的错误信息
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Document:
    """统一文档数据结构"""
    content: str       # 文档纯文本内容
    metadata: dict     # 元数据: 文件名、路径、页号等
    source: str        # 来源标识（通常是文件路径）


class TextLoader:
    """加载 .txt 和 .md 文件"""

    def load(self, file_path: str) -> Document:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return Document(
            content=content,
            metadata={"file_name": Path(file_path).name, "file_path": file_path},
            source=file_path,
        )


class PDFLoader:
    """加载 PDF 文件（使用 pypdf）"""

    def load(self, file_path: str) -> Document:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("请先安装 pypdf: pip install pypdf")

        reader = PdfReader(file_path)
        pages = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                pages.append(text)

        content = "\n\n".join(pages)
        return Document(
            content=content,
            metadata={
                "file_name": Path(file_path).name,
                "file_path": file_path,
                "num_pages": len(reader.pages),
            },
            source=file_path,
        )


class DocumentLoader:
    """
    文档加载器工厂

    根据文件扩展名自动选择合适的加载器。
    添加新格式支持: 新建加载器类，在 _loaders 中注册。
    """

    def __init__(self):
        self._loaders = {
            ".txt": TextLoader(),
            ".md": TextLoader(),
            ".pdf": PDFLoader(),
        }

    def load(self, file_path: str) -> Document:
        """加载单个文件"""
        ext = Path(file_path).suffix.lower()
        loader = self._loaders.get(ext)
        if not loader:
            raise ValueError(f"不支持的文件格式: {ext}，支持的格式: {list(self._loaders.keys())}")
        return loader.load(file_path)

    def load_directory(self, directory_path: str) -> List[Document]:
        """
        批量加载目录中所有支持的文档

        参数:
            directory_path: 文档目录路径

        返回:
            List[Document]: 文档对象列表
        """
        docs = []
        dir_path = Path(directory_path)
        if not dir_path.exists():
            raise FileNotFoundError(f"目录不存在: {directory_path}")

        for file_path in sorted(dir_path.iterdir()):
            if file_path.suffix.lower() in self._loaders:
                try:
                    doc = self.load(str(file_path))
                    docs.append(doc)
                    print(f"  ✓ 已加载: {file_path.name}")
                except Exception as e:
                    print(f"  ✗ 加载失败: {file_path.name} - {e}")

        return docs
