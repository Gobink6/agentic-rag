from pathlib import Path

from dotenv import load_dotenv

from src.unzipper import extract_zip
from src.loaders import load_file
from src.classifier import DocumentClassifier
from src.chunker import chunk_documents
from src.vectorstore import VectorStore
from src.claims import ClaimExtractor
from src.verifier import Verifier


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ZIP_FILE = BASE_DIR / "data" / "documents.zip"

DECLARATION_FILE = BASE_DIR / "declaration.txt"

EXTRACT_DIR = BASE_DIR / "extracted"


# Only process these document types
SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".jpg",
    ".jpeg",
    ".png",
}


# ============================================================
# MAIN
# ============================================================


def main():

    print("\n=== Document Verification System ===\n")

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

    if not ZIP_FILE.exists():
        print(f"ERROR: ZIP file not found:\n" f"{ZIP_FILE}")
        return

    if not DECLARATION_FILE.exists():
        print(f"ERROR: Declaration file not found:\n" f"{DECLARATION_FILE}")
        return

    # --------------------------------------------------------
    # 1. Extract ZIP
    # --------------------------------------------------------

    print("1. Extracting ZIP...")
    extract_zip(str(ZIP_FILE), str(EXTRACT_DIR))

    # --------------------------------------------------------
    # 2. Initialize classifier
    # --------------------------------------------------------

    print("\n2. Initializing document classifier...")
    classifier = DocumentClassifier()
    all_documents = []

    # --------------------------------------------------------
    # 3. Read documents
    # --------------------------------------------------------

    print("\n3. Processing documents...")
    extracted_files = list(EXTRACT_DIR.rglob("*"))
    processed_count = 0

    for file in extracted_files:

        # Ignore directories
        if not file.is_file():
            continue

        # Ignore unsupported files
        if file.suffix.lower() not in SUPPORTED_EXTENSIONS:
            print(f"\nSkipping unsupported file: " f"{file.name}")
            continue
        
        print(f"\nProcessing: {file.name}")

        try:
            documents = load_file(str(file))
        except Exception as e:
            print(f"ERROR processing {file.name}: " f"{e}")
            continue

        if not documents:
            print(f"No text extracted from " f"{file.name}")
            continue

        # ----------------------------------------------------
        # Combine document text
        # ----------------------------------------------------

        full_text = "\n".join(d.page_content for d in documents if d.page_content)

        if not full_text.strip():
            print(f"No readable text found in " f"{file.name}")
            continue

        # ----------------------------------------------------
        # 4. Classify document
        # ----------------------------------------------------

        try:
            document_type = classifier.classify(full_text)
        except Exception as e:
            print(f"Classification failed for " f"{file.name}: {e}")
            document_type = "UNKNOWN"

        print(f"Document Type: " f"{document_type}")

        # ----------------------------------------------------
        # 5. Add metadata
        # ----------------------------------------------------

        for doc in documents:
            doc.metadata.update(
                {
                    "document_name": file.name,
                    "document_type": document_type,
                    "source_file": str(file),
                }
            )

        all_documents.extend(documents)
        processed_count += 1
    print(f"\nProcessed documents: " f"{processed_count}")

    # --------------------------------------------------------
    # Validate documents
    # --------------------------------------------------------

    if not all_documents:
        print("\nERROR: No documents were " "successfully processed.")
        return

    # --------------------------------------------------------
    # 6. Create chunks
    # --------------------------------------------------------

    print("\n4. Creating chunks...")
    chunks = chunk_documents(all_documents)
    print(f"Created {len(chunks)} chunks")

    if not chunks:
        print("ERROR: No chunks created.")
        return

    # --------------------------------------------------------
    # 7. Create vector database
    # --------------------------------------------------------

    print("\n5. Creating vector database...")

    try:
        vector_store = VectorStore()
        store = vector_store.create_store(chunks)
    except Exception as e:
        print("\nERROR creating vector database:")
        print(e)
        return

    print("Vector database created successfully.")

    # --------------------------------------------------------
    # 8. Read declaration
    # --------------------------------------------------------

    print("\n6. Reading user declaration...")

    with open(DECLARATION_FILE, "r", encoding="utf-8") as f:
        declaration = f.read()

    if not declaration.strip():
        print("ERROR: Declaration is empty.")
        return

    print("\nUser Declaration:")
    print("-" * 70)
    print(declaration)
    print("-" * 70)

    # --------------------------------------------------------
    # 9. Extract claims
    # --------------------------------------------------------

    print("\n7. Extracting claims...")

    try:
        claim_extractor = ClaimExtractor()
        claims = claim_extractor.extract(declaration)
    except Exception as e:
        print(f"ERROR extracting claims: {e}")
        return

    if not claims.claims:
        print("No financial claims found " "in the declaration.")
        return

    print(f"\nFound {len(claims.claims)} claims:")

    for claim in claims.claims:
        print(
            f"- {claim.field}: "
            f"{claim.value}" + (f" {claim.currency}" if claim.currency else "")
        )

    # --------------------------------------------------------
    # 10. Retrieve evidence + verify
    # --------------------------------------------------------

    print("\n8. Verifying claims against " "documents...")

    verifier = Verifier()

    results = []

    for claim in claims.claims:
        print("\n" + "=" * 70)
        print(f"Claim: {claim.field}")
        print(f"Declared value: {claim.value}")

        if claim.currency:
            print(f"Currency: {claim.currency}")

        # ----------------------------------------------------
        # Create retrieval query
        # ----------------------------------------------------

        query_parts = [claim.field, claim.value]

        if claim.currency:
            query_parts.append(claim.currency)
        query = " ".join(query_parts)
        print(f"\nSearching evidence...")
        print(f"Query: {query}")

        # ----------------------------------------------------
        # Retrieve documents
        # ----------------------------------------------------

        try:
            docs = store.similarity_search(query, k=5)
        except Exception as e:
            print(f"ERROR during retrieval: {e}")
            results.append(
                {
                    "claim": claim.field,
                    "value": claim.value,
                    "verification": "RETRIEVAL_ERROR",
                }
            )
            continue

        if not docs:
            print("No evidence found.")
            results.append(
                {
                    "claim": claim.field,
                    "value": claim.value,
                    "verification": "INSUFFICIENT_EVIDENCE",
                }
            )
            continue

        # ----------------------------------------------------
        # Build evidence
        # ----------------------------------------------------

        evidence_parts = []

        for doc in docs:
            evidence_parts.append(
                f"""
Document: {doc.metadata.get(
    "document_name",
    "Unknown"
)}

Type: {doc.metadata.get(
    "document_type",
    "Unknown"
)}

Page: {doc.metadata.get(
    "page",
    "N/A"
)}

Content:
{doc.page_content}
"""
            )

        evidence = "\n\n".join(evidence_parts)

        print(f"Retrieved {len(docs)} " f"evidence chunks.")

        # ----------------------------------------------------
        # Verify claim
        # ----------------------------------------------------

        try:
            result = verifier.verify(claim, evidence)
        except Exception as e:
            result = f"VERIFICATION_ERROR: {e}"

        results.append(
            {"claim": claim.field, "value": claim.value, "verification": result}
        )

    # --------------------------------------------------------
    # 11. Final report
    # --------------------------------------------------------

    print("\n\n")
    print("=" * 70)
    print("FINAL VERIFICATION REPORT")
    print("=" * 70)

    for result in results:

        print("\nClaim:")
        print(result["claim"])

        print("\nDeclared:")
        print(result["value"])

        print("\nVerification:")
        print(result["verification"])

        print("-" * 70)

    print("\nVerification completed.\n")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
