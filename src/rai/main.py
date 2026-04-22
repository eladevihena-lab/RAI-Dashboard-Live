from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

from dotenv import load_dotenv

from .graph import build_graph


def _print_summary(audit: dict) -> None:
    print("\n=== AUDIT RECORD ===")
    print(json.dumps(audit, indent=2, default=str))


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Responsible AI pipeline (LangGraph + OpenAI).")
    parser.add_argument("prompt", nargs="?", help="Prompt to run through the RAI graph.")
    parser.add_argument("--thread-id", default=None, help="Checkpointer thread id (default: random uuid).")
    parser.add_argument("--model", default=None, help="OpenAI model (default: $OPENAI_MODEL or gpt-4o-mini).")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.", file=sys.stderr)
        sys.exit(2)

    prompt = args.prompt or input("Prompt: ").strip()
    if not prompt:
        print("ERROR: empty prompt.", file=sys.stderr)
        sys.exit(2)

    app = build_graph(model=args.model)
    thread_id = args.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    final_state = app.invoke({"prompt": prompt, "request_id": thread_id}, config=config)
    _print_summary(final_state.get("audit", {}))


if __name__ == "__main__":
    main()
