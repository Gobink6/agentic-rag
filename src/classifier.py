from typing import Literal
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


CATEGORIES = (
    "BANK_STATEMENT",
    "TAX_DOCUMENT",
    "SALARY_DOCUMENT",
    "INVESTMENT_DOCUMENT",
    "PROPERTY_DOCUMENT",
    "ID_DOCUMENT",
    "BUSINESS_DOCUMENT",
    "OTHER",
)


class DocumentCategory(BaseModel):

    category: Literal[CATEGORIES] = Field(
        description="The single best-matching document category."
    )


class DocumentClassifier:

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4.1-mini", temperature=0
        ).with_structured_output(DocumentCategory)

    def classify(self, text: str) -> str:
        prompt = f"""
Classify this document into one of the allowed categories.

Document:

{text[:8000]}
"""

        response = self.llm.invoke(prompt)

        return response.category
