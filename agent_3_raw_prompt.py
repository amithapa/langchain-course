import inspect
import re
from typing import Callable

import ollama
from dotenv import load_dotenv

load_dotenv()


from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:1.7b"
# MODEL = "claude-sonnet-5-6"
# Tools #


@traceable(run_type="tool")
def get_product_price(product: str) -> float:
    """
    Look up the price for a product in the catalog
    """

    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {
        "laptop": 1299.99,
        "headpohones": 149.95,
        "keyboard": 89.59,
    }
    return prices.get(product, 0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount tier to a price and return the final price
    Available tier: bronze,silver gold
    """

    print(f"    >> Executing apply_discount(price={price}, tier={discount_tier})")
    price = float(price)
    discount_percentages = {
        "bronze": 5,
        "silver": 12,
        "gold": 23,
    }
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


tools = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}


def get_tool_description(tools_dict) -> str:
    descriptions = []

    for tool_name, tool_function in tools_dict.items():
        # __wrapped__ bypasses decorator wrappers (e.g. @traceable adds *, config=None)
        original_function = getattr(tool_function, "__wrapped__", tool_function)
        signature = inspect.signature(original_function)
        doc_string = inspect.getdoc(original_function)
        descriptions.append(f"{tool_name}{signature} - {doc_string}")

    return "\n".join(descriptions)


tool_descriptions = get_tool_description(tools)
tool_names = ", ".join(tools.keys())
react_prompt = f"""
STRICT RULES — you must follow these exactly:
1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
2. Only call apply_discount AFTER you have received a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.

Answer the following questions as best you can. You have access to the following tools:

{tool_descriptions}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action, as comma separated values
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{question}}
Thought:"""


# --- Helper: traced Ollama call ---
# # Difference 3: without langchain, we must manually trace LLM calls for Langchain.


@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(model, messages, options):
    return ollama.chat(
        model=model,
        messages=messages,
        options=options,
    )


# ----- Agent Loop ------ #


@traceable(name="LangChain Agent Loop")
def run_agent(question: str):

    print(f"Question: {question}")
    print("=" * 60)

    # Change 5: One prompt string replaces the system/user message split
    prompt = react_prompt.format(question=question)
    scratchpad = ""

    # Agent loop
    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} ---")

        full_prompt = prompt + scratchpad

        response = ollama_chat_traced(
            model=MODEL,
            messages=[{"role": "user", "content": full_prompt}],
            options={"stop": ["\nObservation"], "temperature": 0},
        )

        output = response.message.content

        print(f"LLM Output: {output}")

        print(f" [Parsing] Looking for Final Answer in LLM Output")
        final_answer_match = re.search(r"Final Answer:\s*(.+)", output)
        if final_answer_match:
            final_answer = final_answer_match.group(1).strip()
            print("\n" + "=" * 60)
            print(f"Final Answer: {final_answer}")
            return final_answer

        action_match = re.search(r"Action:\s*(.+)", output)
        action_input_match = re.search(r"Action Input:\s*(.+)", output)

        if not action_match or not action_input_match:
            print(
                "    [Parsing] ERROR: Could not parse Action/Action Input from LLM output"
            )
            break

        tool_name = action_match.group(1).strip()
        tool_input_raw = action_input_match.group(1).strip()

        print(f"    [Tool Selected] {tool_name} with args: {tool_input_raw}")

        raw_args = [x.strip() for x in tool_input_raw.split(",")]
        args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]

        print(f"    [Tool Executing] {tool_name}({args})...")

        if tool_name not in tools:
            observation = f"Error: Tool '{tool_name}' not found. Available tools: {list(tools.keys())}"
        else:
            observation = str(tools[tool_name](*args))
        print(f"  [Tool Result] {observation}")

        # CHANGE 7: History is one growing string re-sent every iteration (replaces messages.append).
        scratchpad += f"{output}\nObservation: {observation}\nThought:"

        # tool_calls = ai_message.tool_calls

        # If no tool calls, this is the final answer
    #         if not tool_calls:
    #             print(f"\nFinal Answer: {ai_message.content}")
    #             return ai_message.content
    #
    #         # Process only the FIRST tool call -> force one tool per iteration
    #         tool_call = tool_calls[0]
    #         tool_name = tool_call.function.name
    #         tool_args = tool_call.function.arguments
    #
    #         print(f"  [Tool Selected] {tool_name} with args: {tool_args}")
    #
    #         tool_to_use = tools_dict.get(tool_name)
    #         if tool_to_use is None:
    #             raise ValueError(f"Tool '{tool_name}' not found")
    #         observation = tool_to_use(**tool_args)
    #
    #         print(f"    [Tool Result] {observation}")
    #         messages.append(ai_message)
    #         messages.append(
    #             {
    #                 "role": "tool",
    #                 "content": str(observation),
    #             }
    #         )
    print("ERROR: MAX iterations reached without a final answer")
    return None


if __name__ == "__main__":
    print(f"Hello Langchain Agent (.bind_tools)!")
    result = run_agent("What is the price of a laptop after applying a gold discount?")
