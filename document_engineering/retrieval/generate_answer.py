
from pathlib import Path

import chromadb
from google import genai

from config import get_gemini_api_key

from document_engineering.retrieval.policy_router import (
    route_question,
    select_relevant_policies
)


# --------------------------------------------------
# Initialize Gemini client
# --------------------------------------------------

client = genai.Client(
    api_key=get_gemini_api_key()
)


# --------------------------------------------------
# Connect to ChromaDB
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DB_PATH = (
    PROJECT_ROOT
    / "document_engineering"
    / "output"
    / "chroma_db"
)

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_collection(
    name="banking_policies_v4"
)


# --------------------------------------------------
# Generate grounded banking answer
# --------------------------------------------------

def generate_answer(question, selected_policy_ids, top_k=5):

    # 1. Generate query embedding
    embedding_response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question
    )

    query_embedding = embedding_response.embeddings[0].values

    # 2. Retrieve relevant policy chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={
            "document_id": {
                "$in": selected_policy_ids
            }
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    # 3. Construct policy context
    context = "\n\n".join(results["documents"][0])

    # 4. Construct grounded prompt
    prompt = f"""
You are a banking operations assistant.

Answer the user's question using only the provided policy context.

Rules:
1. Do not invent banking procedures.
2. If the context does not contain the answer, say that the policy
   context does not provide enough information.
3. Do not ask customers for their complete PIN or password.
4. Keep the answer clear and actionable.

Policy Context:
{context}

User Question:
{question}

Answer:
"""

    # 5. Generate grounded answer
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    # 6. Display results
    print("\nUser Question:")
    print(question)

    print("\nRetrieved Context:")
    print(context)

    print("\nGenerated Answer:")
    print(response.text)

    return response.text


# --------------------------------------------------
# Manual testing
# --------------------------------------------------

if __name__ == "__main__":

    question = (
        "What is the exact list of identity documents "
        "accepted by the bank?"
    )

    # Step 1: Route question to relevant policies
    routing_results = route_question(question)

    # Step 2: Select relevant policies
    selected_policies = select_relevant_policies(
        routing_results
    )

    # Step 3: Extract policy IDs
    selected_policy_ids = [
        policy["document_id"]
        for policy in selected_policies
    ]

    print("\nSelected Policy IDs:", selected_policy_ids)

    # Step 4: Generate answer using filtered retrieval
    generate_answer(
        question,
        selected_policy_ids
    )
