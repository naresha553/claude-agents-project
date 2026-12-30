"""Step 2 - Task 3 — Load Project Context (agents/02_first_agent/context_shopping_assistant.py)"""
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent.parent.parent
# Let Python find the mini_claude_agent_sdk package in the project folder
sys.path.append(str(APP_DIR))
sys.path.append(str(APP_DIR / "agents"))

from mini_claude_agent_sdk import (
    query,
    ClaudeAgentOptions,
    AssistantMessage,
    ResultMessage,
    TextBlock,
)

from prompts import SHOPPING_SYSTEM_PROMPT
from token_usage import token_summary
from lab_environment import lab_env
from user_prompt import read_user_prompt

load_dotenv()


async def main():
    options = ClaudeAgentOptions(
        model="claude-haiku-4-5-20251001",
        system_prompt=SHOPPING_SYSTEM_PROMPT,
        # Use the folder that contains CLAUDE.md as the project folder
        cwd=str(APP_DIR),
        # Load CLAUDE.md from the project folder
        setting_sources=["project"],
        max_turns=3,
        max_budget_usd=0.10,
        tools=[],
        env=lab_env(),
    )

    prompt = read_user_prompt(
        "What is the name of this store, and what does it sell?"
    )
    print(f"User prompt: {prompt}\n")

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)

        elif isinstance(message, ResultMessage):
            print(f"\nStatus: {message.subtype}")
            print(f"Turns: {message.num_turns}")
            print(f"Tokens: {token_summary(message.usage)}")
            print(f"Cost: ${message.total_cost_usd or 0:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
