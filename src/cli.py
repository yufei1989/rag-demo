"""
命令行接口模块

职责: 提供命令行方式使用 RAG 系统。
支持命令:
  python -m src.cli build ./data  - 构建索引
  python -m src.cli ask "问题"     - 提问
  python -m src.cli chat          - 交互式问答
"""

import argparse

from src.config import RAGConfig
from src.rag_pipeline import RAGPipeline


def build_command(args):
    """执行索引构建"""
    config = RAGConfig()
    pipe = RAGPipeline(config)
    pipe.build_index(args.source, force_rebuild=args.force)


def ask_command(args):
    """执行单次问答"""
    config = RAGConfig()
    pipe = RAGPipeline(config)
    pipe.build_index(args.source or "./data")

    result = pipe.ask(args.query, top_k=args.top_k)

    print("\n" + "=" * 60)
    print("  回答")
    print("=" * 60)
    print(result["answer"])

    if result["source_chunks"]:
        print("\n" + "-" * 60)
        print("  参考来源:")
        for chunk, score in result["source_chunks"]:
            source = chunk["metadata"].get("file_name", "未知")
            print(f"  • [{source}] (相关性: {score:.3f})")

    print(f"\n⏱  检索: {result['retrieval_time']}s | 生成: {result['generation_time']}s")


def chat_command(args):
    """交互式对话模式"""
    config = RAGConfig()
    pipe = RAGPipeline(config)
    pipe.build_index(args.source or "./data")

    print("\n" + "=" * 60)
    print("  RAG 交互问答模式")
    print('  输入 "exit" 或 "quit" 退出')
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("\n📝 请输入问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n再见!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("再见!")
            break

        result = pipe.ask(query)

        print("\n" + "-" * 40)
        print(result["answer"])
        print("-" * 40)

        if result["source_chunks"]:
            print("\n来源:")
            for chunk, score in result["source_chunks"]:
                source = chunk["metadata"].get("file_name", "未知")
                print(f"  [{source}] (相关性: {score:.3f})")

        print(f"\n⏱  检索: {result['retrieval_time']}s | 生成: {result['generation_time']}s")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Demo - 智能文档问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python -m src.cli build ./data           # 构建索引
  python -m src.cli build ./data --force    # 强制重建
  python -m src.cli ask "什么是RAG?"        # 单次问答
  python -m src.cli ask "RAG原理" --top-k 6 # 指定检索数
  python -m src.cli chat                    # 交互模式
  python -m src.cli chat --source ./docs    # 指定文档目录
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # build 子命令
    build_parser = subparsers.add_parser("build", help="构建向量索引")
    build_parser.add_argument("source", nargs="?", default="./data", help="文档目录或文件路径")
    build_parser.add_argument("--force", action="store_true", help="强制重新构建")

    # ask 子命令
    ask_parser = subparsers.add_parser("ask", help="单次问答")
    ask_parser.add_argument("query", help="问题内容")
    ask_parser.add_argument("--source", default="./data", help="文档目录或文件路径")
    ask_parser.add_argument("--top-k", type=int, default=4, help="检索文档块数量")

    # chat 子命令
    chat_parser = subparsers.add_parser("chat", help="交互式问答")
    chat_parser.add_argument("--source", default="./data", help="文档目录或文件路径")

    args = parser.parse_args()

    if args.command == "build":
        build_command(args)
    elif args.command == "ask":
        ask_command(args)
    elif args.command == "chat":
        chat_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
