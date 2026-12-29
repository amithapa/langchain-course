import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()
print("Initializing components")

embeddings = OpenAIEmbeddings()
llm = ChatAnthropic(model="claude-sonnet-5-6")
vector_store = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"], embedding=embeddings
)

retreiver = vector_store.as_retriever(search_kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    """
    Format retreived documents in a single string.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def retreival_without_rag(query: str):
    # =============================================================
    # Option 0: Raw invocation without RAG
    # =============================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 0: Raw LLM Invocation (NO RAG)")
    print("\n" + "=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content[-1]["text"])


# =============================================================
# Implementation 1: Without LCEL (Simple Function-Based Approach)
# =============================================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retreive relevant documents
    docs = retreiver.invoke(query)
    context = format_docs(docs)

    message = prompt_template.format_messages(
        context=context,
        question=query,
    )

    response = llm.invoke(message)

    return response.content[-1]["text"]


def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retreiver | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain


def main():
    # Query
    query = "What is Pinecone in machine learning?"

    # retreival_without_rag(query)

    # response = retrieval_chain_without_lcel(query)
    # print(response)
    #
    chain = create_retrieval_chain_with_lcel()
    response = chain.invoke({"question": query})

    print(response)


if __name__ == "__main__":
    main()
