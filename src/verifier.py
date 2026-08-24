from langchain_openai import ChatOpenAI


class Verifier:

    def __init__(self):

        self.llm = ChatOpenAI(model="gpt-4.1", temperature=0)

    def verify(self, claim, evidence):

        prompt = f"""
You are a financial document verification
assistant.

Compare the user's declaration with
the evidence found in the documents.

USER CLAIM

Field:
{claim.field}

Declared value:
{claim.value}

Currency:
{claim.currency}


DOCUMENT EVIDENCE

{evidence}


Return one of these results:

MATCH
MISMATCH
PARTIALLY_SUPPORTED
INSUFFICIENT_EVIDENCE


Rules:

1. Use ONLY the supplied evidence.

2. Never invent information.

3. If the evidence does not contain
   enough information, return
   INSUFFICIENT_EVIDENCE.

4. If the amounts are different,
   explain the difference.

5. If the evidence partially supports
   the declaration, return
   PARTIALLY_SUPPORTED.

6. Explain your reasoning clearly.
"""

        response = self.llm.invoke(prompt)

        return response.content
