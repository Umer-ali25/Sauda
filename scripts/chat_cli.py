"""Chat with the agent in the terminal.

uv run python scripts/chat_cli.py            # agent from .env (AGENT_*)
uv run python scripts/chat_cli.py --role teacher   # use the teacher model as the agent
uv run python scripts/chat_cli.py --debug    # also print tool calls and results
"""

import argparse
import json

from langchain_core.messages import AIMessage, ToolMessage

from sauda.agent import Agent
from sauda.config import get_settings
from sauda.llm import make_chat_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="agent", choices=["agent", "teacher"])
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    cfg = get_settings().llm(args.role)
    print(f"Model: {cfg.model} @ {cfg.base_url}\nType 'quit' to exit.\n")
    convo = Agent(llm=make_chat_model(args.role)).new_conversation()

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        start = len(convo.messages)
        reply = convo.send(text)
        if args.debug:
            for m in convo.messages[start + 1 :]:
                if isinstance(m, AIMessage):
                    for c in m.tool_calls:
                        print(f"  -> {c['name']}({json.dumps(c['args'])})")
                elif isinstance(m, ToolMessage):
                    print(f"  <- {m.content[:300]}")
        print(f"sauda> {reply}")
        print(f"      [stage: {convo.stage} | total: Rs {convo.session.order.total:,}]\n")
        if convo.session.violations:
            print(f"      [violations: {[v.kind for v in convo.session.violations]}]")


if __name__ == "__main__":
    main()
