"""Check that every configured LLM role is reachable and supports tool calling.

uv run python scripts/check_llm.py            # all roles
uv run python scripts/check_llm.py agent      # one role
uv run python scripts/check_llm.py --models   # also list models the endpoints offer
"""

import sys

from openai import OpenAI

from sauda.config import get_settings
from sauda.tools import TOOL_SCHEMAS


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    roles = args or ["agent", "customer", "teacher", "judge"]
    settings = get_settings()
    seen_urls = set()
    for role in roles:
        cfg = settings.llm(role)
        client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=120, max_retries=1)
        if "--models" in sys.argv and cfg.base_url not in seen_urls:
            seen_urls.add(cfg.base_url)
            try:
                names = sorted(m.id for m in client.models.list())
                print(f"Models at {cfg.base_url}:\n  " + "\n  ".join(names))
            except Exception as exc:
                print(f"Could not list models at {cfg.base_url}: {exc}")
        try:
            resp = client.chat.completions.create(
                model=cfg.model,
                messages=[{"role": "user", "content": "Do you sell eggs? Search the catalog."}],
                tools=TOOL_SCHEMAS,
            )
            msg = resp.choices[0].message
            calls = [f"{c.function.name}({c.function.arguments})" for c in msg.tool_calls or []]
            print(f"[ok] {role:8s} {cfg.model}: tool_calls={calls or 'none'} text={msg.content!r}")
        except Exception as exc:
            print(f"[FAIL] {role:8s} {cfg.model} @ {cfg.base_url}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
