from langchain_openai import ChatOpenAI
from financial_rag.llm.prompt_templates import ANSWER_VERIFICATION_PROMPT
from financial_rag.core.config import Model, Temprature

def verify_output(answer: str, context : str):

    llm = ChatOpenAI(
        model= Model,
        temperature= Temprature
    )

    response = llm.invoke(
        ANSWER_VERIFICATION_PROMPT.format(
            answer = answer,
            context = context
        )
    )

    verification = response.content.strip().upper()

    if verification not in ("PASS", "FAIL", "PARTIAL"):
        return "FAIL"
    
    return verification