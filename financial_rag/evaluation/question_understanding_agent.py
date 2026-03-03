from langchain_openai import ChatOpenAI
from financial_rag.llm.prompt_templates import QUESTION_UNDERSTANDING_PROMPT
from financial_rag.core.config import Model, Temprature
from financial_rag.processing.cleaner import clean_json
import os
import json
import pprint
from pydantic import BaseModel
from typing import Dict, List
from financial_rag.llm.llm_client import llm

class QuestionSpec(BaseModel):
    intent : str
    entities : List[str]
    time_scope : str|None
    retrieval_queries : List[str]
    
def understand_question(question : str):

    response = llm.invoke(
        QUESTION_UNDERSTANDING_PROMPT.format(
            question = question
        )
    )
    cleaned_response = clean_json(response.content)

    spec = QuestionSpec.model_validate_json(cleaned_response)

    return spec

if __name__ == "__main__":
    q = "compare the revenue of microsoft and google"
    result = understand_question(q)

    print(result)



