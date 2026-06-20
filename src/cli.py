"""CLI:  python -m src.cli ingest  |  python -m src.cli ask "your question" """
import argparse
import json

from .graph import answer_question
from .ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph RAG Starter")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Index documents from the docs directory.")
    ask_p = sub.add_parser("ask", help="Ask a question.")
    ask_p.add_argument("question", help="The question to ask.")

    args = parser.parse_args()
    if args.command == "ingest":
        n = ingest()
        print(f"Indexed {n} chunks." if n else "No documents found to index.")
    elif args.command == "ask":
        print(json.dumps(answer_question(args.question).model_dump(), indent=2))


if __name__ == "__main__":
    main()
