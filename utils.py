import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


def build_llm(
    provider: str,
    model_name: str,
    temperature: float,
    base_url: str,
    api_key: str = "",
):
    """Instantiate the selected LangChain chat model."""
    if provider == "Ollama (Local / Remote)":
        return ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url,
        )
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url or None,
    )


def query_agent(df: pd.DataFrame, query: str, llm) -> dict:
    """Run a Pandas DataFrame ReAct agent on df and return answer + intermediate steps."""
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True,
        return_intermediate_steps=True,
        max_iterations=8,
        agent_executor_kwargs={"handle_parsing_errors": True},
    )
    return agent.invoke(query)
