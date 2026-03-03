from langchain_openai import ChatOpenAI
from financial_rag.llm.prompt_templates import RETRY_FIX_PROMPT
from financial_rag.core.config import Model, Temprature

def retry(answer : str, context : str):

    llm = ChatOpenAI(
        model= Model,
        temperature= Temprature
    )

    response = llm.invoke(
        RETRY_FIX_PROMPT.format(
            context = context,
            answer = answer
        )
    )

    answer = response.content.strip()

    return answer
