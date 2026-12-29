from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

load_dotenv()

# tavily = TavilyClient()


# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query: The query to search for
#     Returns:
#         The search result
#     """
#     # return "Tokyo weather is sunny"
#     print(f"Searching for {query}")
#     return tavily.search(query=query)


def main():
    # print("Hello from langchain-course!")
    llm = ChatAnthropic(
        model="claude-sonnet-5-6",
    )
    tools = [TavilySearch()]
    agent = create_agent(
        model=llm,
        tools=tools,
    )

    #     result = agent.invoke(
    #         {"messages": HumanMessage(content="What is the weather in Tokyo")}
    #     )

    result = agent.invoke(
        {
            "messages": "Search for 3 job postings for an AI engineer using langchain in bangalore on linkedin and list their details"
        }
    )
    breakpoint()

    print(result)


if __name__ == "__main__":
    main()
