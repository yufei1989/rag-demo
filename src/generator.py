"""
答案生成模块

职责: 基于检索到的文档片段，由 LLM 生成最终答案（这一步是 RAG 的"G"）。
设计原则:
  - 支持 Claude API（生产级）和 LocalFallback（无 Key 演示）
  - Prompt 遵循 Claude 最佳实践: 清晰、具体、限定范围
  - 结构化输出，包含引用来源

RAG 生成流程:
  用户问题 + 检索到的上下文
     ↓
  构造 Prompt (system + user)
     ↓
  调用 LLM
     ↓
  返回带有引用的答案
"""

from typing import Optional


class ClaudeGenerator:
    """
    Claude API 生成器

    使用 Anthropic Claude API 生成高质量答案。
    需要设置 ANTHROPIC_API_KEY 环境变量。
    """

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        self.api_key = api_key
        self.model = model
        self.client = None

    def _init_client(self):
        """延迟初始化 Anthropic 客户端"""
        if self.client is None:
            try:
                from anthropic import Anthropic
                self.client = Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("请先安装 anthropic SDK: pip install anthropic")

    def generate(self, query: str, context: str) -> str:
        """
        基于上下文生成答案

        参数:
            query:   用户问题
            context: 检索到的文档上下文（由 Retriever.format_context 生成）

        返回:
            str: 生成的答案（包含引用）
        """
        self._init_client()

        system_prompt = """你是一个专业的文档问答助手。你的任务是基于提供的参考文档回答问题。

核心原则:
1. 仅使用提供的参考文档内容作答，不依赖自身知识（除非文档内容不足）
2. 如果参考文档不足以回答问题，明确说明"根据现有文档无法完整回答"
3. 引用具体来源，使用格式 [来源X]
4. 答案应结构清晰、语言简洁
5. 使用与用户相同的语言回答

请记住：准确性比完整性更重要。"""

        user_prompt = f"""## 参考文档

{context}

## 用户问题

{query}

## 要求

请基于以上参考文档回答用户问题。如果文档中没有相关信息，请明确说明。引用时标注来源编号。"""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        except Exception as e:
            return f"[生成错误] {e}"


class LocalFallbackGenerator:
    """
    本地回退生成器（无需 API Key）

    当未配置 API Key 时使用。
    不依赖 LLM，而是基于检索结果做简单拼接。
    用于演示检索效果，或验证 RAG 流程的正确性。
    """

    def generate(self, query: str, context: str) -> str:
        """基于模板展示检索到的文档内容"""
        sections = context.split("\n---\n")
        source_lines = []
        seen_content = set()
        content_blocks = []

        for s in sections:
            lines = s.split("\n")
            header = ""
            body_lines = []
            for line in lines:
                if line.startswith("[来源"):
                    header = line.strip()
                elif line.strip():
                    body_lines.append(line.strip())

            if header and header not in source_lines:
                source_lines.append(header)

            # 去重：跳过内容完全相同或已包含的块
            block_text = "\n".join(body_lines[:5])
            content_key = block_text[:100]  # 用前100字符做指纹
            if block_text and content_key not in seen_content:
                seen_content.add(content_key)
                content_blocks.append((header, body_lines[:5]))

        source_summary = "\n".join(source_lines) if source_lines else "无相关文档"

        # 构建文档内容展示
        doc_parts = []
        for header, lines in content_blocks[:3]:  # 最多3块避免太长
            snippet = "\n".join(lines)
            # 截断过长的内容
            if len(snippet) > 400:
                snippet = snippet[:400] + "..."
            doc_parts.append(f"> {header}\n\n{snippet}")

        doc_content = "\n\n".join(doc_parts) if doc_parts else "（无匹配内容）"

        return f"""## 📄 检索结果

**问题:** {query}

{'=' * 40}
**📎 相关文档 ({len(source_lines)} 篇)**
{source_summary}
{'=' * 40}

**📖 文档内容**

{doc_content}

---

⚠️ **当前未配置 ANTHROPIC_API_KEY**，以上是文档中检索到的原始内容。
   配置 API Key 后可获得 AI 智能生成的精准回答。

   操作: 编辑 .env 文件，设置 ANTHROPIC_API_KEY=sk-ant-xxxxx
   获取: https://console.anthropic.com/
"""


class Generator:
    """
    生成器工厂

    根据是否有 API Key 自动选择合适的生成器。
    """

    def __init__(self, api_key: Optional[str], model: str = "claude-sonnet-4-20250514"):
        if api_key:
            self._generator = ClaudeGenerator(api_key, model)
            self.mode = "claude"
        else:
            self._generator = LocalFallbackGenerator()
            self.mode = "local_fallback"
            print("⚠️  未检测到 ANTHROPIC_API_KEY，将使用本地回退模式")
            print("   配置 .env 文件后重启即可使用 Claude API\n")

    def generate(self, query: str, context: str) -> str:
        return self._generator.generate(query, context)
