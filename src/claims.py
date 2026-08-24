from typing import List, Optional

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


class Claim(BaseModel):
    field: str
    value: str
    currency: Optional[str] = None


class ClaimsResponse(BaseModel):
    claims: List[Claim] = Field(default_factory=list)


class ClaimExtractor:
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        self.structured_llm = self.llm.with_structured_output(ClaimsResponse)

    def extract(self, declaration: str):
        prompt = f"""
Extract all important claims from the
following user declaration.

Look for:

- Annual income
- Salary
- Business income
- Investment amount
- Bank balance
- Assets
- Property value
- Source of funds
- Company ownership
- Tax information
- Investment country
- Other financial claims

User declaration:

{declaration}
"""

        return self.structured_llm.invoke(prompt)
