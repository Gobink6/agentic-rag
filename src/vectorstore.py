from langchain_openai import OpenAIEmbeddings

from qdrant_client import QdrantClient

from qdrant_client.models import Distance, VectorParams, PointStruct

from langchain_core.documents import Document


class VectorStore:

    def __init__(self):

        # --------------------------------------------------
        # OpenAI Embedding Model
        # --------------------------------------------------

        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        # --------------------------------------------------
        # Local Qdrant
        # --------------------------------------------------

        self.client = QdrantClient(path="./qdrant_data")

        self.collection_name = "document_verification"

    # ======================================================
    # CREATE VECTOR STORE
    # ======================================================

    def create_store(self, documents):

        print("Generating embeddings...")

        # --------------------------------------------------
        # Get embedding dimension
        # --------------------------------------------------

        test_vector = self.embeddings.embed_query("test")

        vector_size = len(test_vector)

        print(f"Embedding dimension: " f"{vector_size}")

        # --------------------------------------------------
        # Check collection
        # --------------------------------------------------

        collections = self.client.get_collections()

        collection_names = [collection.name for collection in collections.collections]

        # --------------------------------------------------
        # Create collection
        # --------------------------------------------------

        if self.collection_name not in collection_names:

            print(f"Creating collection: " f"{self.collection_name}")

            self.client.create_collection(
                collection_name=(self.collection_name),
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

        else:

            print(f"Collection already exists: " f"{self.collection_name}")

        # --------------------------------------------------
        # Extract text
        # --------------------------------------------------

        texts = [document.page_content for document in documents]

        # --------------------------------------------------
        # Generate embeddings
        # --------------------------------------------------

        print(f"Generating {len(texts)} " f"embeddings...")

        vectors = self.embeddings.embed_documents(texts)

        # --------------------------------------------------
        # Create Qdrant points
        # --------------------------------------------------

        points = []

        for index, (document, vector) in enumerate(zip(documents, vectors)):

            point = PointStruct(
                id=index,
                vector=vector,
                payload={"text": document.page_content, "metadata": document.metadata},
            )

            points.append(point)

        # --------------------------------------------------
        # Insert into Qdrant
        # --------------------------------------------------

        print(f"Inserting {len(points)} " f"vectors into Qdrant...")

        self.client.upsert(collection_name=(self.collection_name), points=points)

        print("Vector database created " "successfully.")

        return self

    # ======================================================
    # SIMILARITY SEARCH
    # ======================================================

    def similarity_search(self, query, k=5):

        # --------------------------------------------------
        # Convert query to embedding
        # --------------------------------------------------

        query_vector = self.embeddings.embed_query(query)

        # --------------------------------------------------
        # Search Qdrant
        # --------------------------------------------------

        results = self.client.query_points(
            collection_name=(self.collection_name), query=query_vector, limit=k
        )

        # --------------------------------------------------
        # Convert Qdrant results to
        # LangChain Documents
        # --------------------------------------------------

        documents = []

        for result in results.points:
            payload = result.payload
            metadata = payload.get("metadata", {})
            documents.append(
                Document(page_content=payload.get("text", ""), metadata=metadata)
            )

        return documents
