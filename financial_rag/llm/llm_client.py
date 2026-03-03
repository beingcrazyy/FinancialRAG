from langchain_openai import ChatOpenAI
from financial_rag.core.config import Model, Temprature

llm = ChatOpenAI(
        model = Model,
        temperature = Temprature,
    )