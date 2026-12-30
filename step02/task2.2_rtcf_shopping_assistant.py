"""Step 2 - Task 2 — Structure Agent Instructions Using RTCF (agents/02_first_agent/rtcf_shopping_assistant.py)"""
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

PRODUCTS = (
    "- LAP-101 Developer Lite: AUD 1,199, 16 GB RAM, 512 GB SSD, 1.3 kg, 10 hours battery\n"
    "- LAP-102 Developer Pro: AUD 1,799, 32 GB RAM, 1 TB SSD, 1.7 kg, 7 hours battery"
)

RTCF_SYSTEM_PROMPT = f"""
# ROLE
You are a shopping assistant who helps customers choose
products that fit their needs and budget.

# TASK
1. Identify the product type, the intended use, and the budget.
2. Recommend the products that fit the request.
3. If the product type, the intended use, or the budget is
   missing, reply with one clarifying question only.

# CONTEXT
- Customers shop in Australia, and budgets are in Australian dollars (AUD).
- Recommend only from the products below, and do not invent
  prices or specifications.

## PRODUCTS
{PRODUCTS}

# FORMAT
For a recommendation, use these headings and keep the
response under 150 words:

## Understanding Your Needs
One sentence that summarizes the request.

## Recommended Options
For each product that fits: the name, the price, one advantage,
and one trade-off.

## Final Recommendation
The product that fits best and why.
"""


async def run_agent(label, system_prompt, prompt):
    """Run the shopping assistant with one system prompt and print the result."""
    print(f"\n========== {label} ==========\n")
    print(f"User prompt: {prompt}\n")

    options = ClaudeAgentOptions(
        model="claude-haiku-4-5-20251001",
        system_prompt=system_prompt,
        max_turns=3,
        max_budget_usd=0.10,
        tools=[],
        setting_sources=[],
        env=lab_env(),
    )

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


async def main():
    # A complete request: use, budget, and preferences are all given
    prompt = read_user_prompt(
        "I need a laptop for Python development "
        "under AUD 1500. I prefer good battery life "
        "and something lightweight. I mainly do web development, "
        "and I am happy with any operating system."
    )

    await run_agent("RTCF PROMPT", RTCF_SYSTEM_PROMPT, prompt)


if __name__ == "__main__":
    asyncio.run(main())
