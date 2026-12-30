"""Step 2 - Task 1 — Create a Basic Shopping Assistant (agents/02_first_agent/basic_shopping_assistant.py)"""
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

from token_usage import token_summary
from lab_environment import lab_env
from user_prompt import read_user_prompt

load_dotenv()


async def main():
    products = (
        "Products:\n"
        "- LAP-101 Developer Lite: AUD 1,199, 16 GB RAM, 512 GB SSD, 1.3 kg, 10 hours battery\n"
        "- LAP-102 Developer Pro: AUD 1,799, 32 GB RAM, 1 TB SSD, 1.7 kg, 7 hours battery"
    )

    system_prompt = (
        "You are a helpful shopping assistant. "
        "Help customers choose products based on their needs and budget. "
        "Recommend one product in a short paragraph and explain why it fits. "
        "Recommend only from the products below, and do not invent prices or specifications. "
        "Ask one clarifying question only when the product type or the budget is missing.\n"
        + products
    )

    options = ClaudeAgentOptions(
        model="claude-haiku-4-5-20251001",
        system_prompt=system_prompt,
        max_turns=3,
        max_budget_usd=0.10,
        tools=[],
        setting_sources=[],
        env=lab_env(),
    )

    prompt = read_user_prompt("Recommend a laptop for Python development under AUD 1500.")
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
