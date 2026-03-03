from langchain_openai import ChatOpenAI
from financial_rag.llm.prompt_templates import VERIFY_QUESTION_PROMPT
from financial_rag.core.config import Model, Temprature
from financial_rag.llm.llm_client import llm

def verify_question(question: str):

    response = llm.invoke(
        VERIFY_QUESTION_PROMPT.format(
            question = question
        )
    )

    verdict = response.content.strip().upper()

    return verdict




