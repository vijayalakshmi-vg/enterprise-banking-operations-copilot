
from pathlib import Path

import chromadb
from google import genai

from config import get_gemini_api_key


# --------------------------------------------------
# Initialize Gemini client
# --------------------------------------------------

client = genai.Client(
    api_key=get_gemini_api_key()
)


# --------------------------------------------------
# Connect to existing ChromaDB
# --------------------------------------------------

DB_PATH = Path(__file__).resolve().parents[1] / "output" / "chroma_db"

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_collection(
    name="banking_policies_v4"
)


# --------------------------------------------------
# Retrieve relevant document chunks
# --------------------------------------------------

def retrieve_documents(question, selected_policy_ids, top_k=5):

    # Convert user question into an embedding
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question
    )

    query_embedding = response.embeddings[0].values

    # Retrieve similar chunks from ChromaDB
    where_filter = {
        "document_id": {
            "$in": selected_policy_ids
        }
    }

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\nUser Question:")
    print(question)

    print("\nRetrieved Documents:")

    for i in range(len(results["documents"][0])):

        print(f"\nResult {i + 1}")
        print("Content:", results["documents"][0][i])
        print("Metadata:", results["metadatas"][0][i])
        print("Cosine Distance:", results["distances"][0][i])

    return results


# --------------------------------------------------
# Manual testing
# --------------------------------------------------

if __name__ == "__main__":

    questions = [
        "What identity verification, applicant eligibility, and supporting document checks must be completed before opening a new bank account?"
    ]

    selected_policy_ids = ["POL-KYC-005"]

    for question in questions:

        print("\n" + "=" * 70)

        retrieve_documents(
            question,
            selected_policy_ids,
            top_k=5
        )
