# Financial Claim Verifier

A Retrieval-Augmented Generation (RAG) pipeline that automatically verifies a user's
self-declared financial claims (income, investments, source of funds, etc.) against
the supporting documents they submit — bank statements, tax returns, investment
statements, and more.

Built for use cases like investment-visa applications, KYC/AML checks, or loan
underwriting, where a written declaration needs to be cross-checked against a folder
of supporting evidence.

## How it works

![Architecture diagram](docs/architecture.png)

1. **Extract** — unzip the submitted document bundle (`src/unzipper.py`).
2. **Load & OCR** — read text from PDFs, DOCX files, and scanned images
   (`src/loaders.py`, using PyMuPDF, `docx2txt`, and Tesseract OCR).
3. **Classify** — an LLM labels each document (bank statement, tax document,
   investment document, etc.) (`src/classifier.py`).
4. **Chunk & embed** — split document text into overlapping chunks and embed them
   with OpenAI embeddings (`src/chunker.py`, `src/vectorstore.py`).
5. **Store** — persist embeddings in a local Qdrant vector database.
6. **Extract claims** — an LLM parses the free-text declaration into structured
   claims (field, value, currency) (`src/claims.py`).
7. **Retrieve** — for each claim, run a similarity search to pull the most relevant
   evidence chunks from the vector store.
8. **Verify** — an LLM compares each claim against its retrieved evidence and
   returns `MATCH`, `MISMATCH`, `PARTIALLY_SUPPORTED`, or `INSUFFICIENT_EVIDENCE`
   with reasoning (`src/verifier.py`).
9. **Report** — a final verification report is printed for every claim.

## Project structure

```
.
├── main.py               # Pipeline entry point
├── src/
│   ├── unzipper.py       # Extracts the document bundle
│   ├── loaders.py        # PDF / DOCX / image (OCR) text extraction
│   ├── classifier.py     # LLM document classification
│   ├── chunker.py        # Text chunking
│   ├── vectorstore.py    # Qdrant embedding storage + similarity search
│   ├── claims.py         # LLM claim extraction from the declaration
│   └── verifier.py       # LLM claim-vs-evidence verification
├── docs/
│   └── architecture.svg / .png
├── declaration.txt       # Example user declaration (create your own)
├── data/documents.zip     # Example document bundle (not included, see below)
└── requirements.txt
```

## Getting started

### Prerequisites

- Python 3.9+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed and on your
  `PATH` (required for scanned-image documents)
- An OpenAI API key

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and add your OPENAI_API_KEY
```

### Prepare your input

This repo does not include sample financial documents. Provide your own:

1. Create a zip file containing your documents (PDF / DOCX / JPG / PNG) at
   `data/documents.zip`.
2. Write a plain-text declaration of financial claims at `declaration.txt`
   (see the format below).

```text
User Declaration

I earn USD 120,000 per year from my business.
I have invested USD 50,000 in the United States.
The source of my investment funds is my business income.
I have sufficient funds to make this investment.
```

### Run

```bash
python main.py
```

The script extracts and classifies each document, builds a local Qdrant vector
store, extracts claims from your declaration, retrieves supporting evidence for
each claim, and prints a verification report.

## Tech stack

- [LangChain](https://python.langchain.com/) for document loading, chunking, and
  LLM orchestration
- [OpenAI](https://platform.openai.com/) (`gpt-4.1-mini`, `gpt-4.1`,
  `text-embedding-3-small`) for classification, claim extraction, and verification
- [Qdrant](https://qdrant.tech/) (local, embedded mode) as the vector store
- PyMuPDF, `python-docx`/`docx2txt`, and Tesseract OCR for document parsing

## Notes & limitations

- This is a sample/demo pipeline, not a production compliance tool — verification
  results should be reviewed by a human, not treated as a final decision.
- The vector store (`qdrant_data/`) and extracted documents (`extracted/`) are
  regenerated on every run and are git-ignored.

## License

MIT — see [LICENSE](LICENSE).
