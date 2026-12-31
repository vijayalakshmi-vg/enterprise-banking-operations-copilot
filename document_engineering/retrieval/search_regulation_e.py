from document_engineering.retrieval.generate_answer import client, chroma_client

regulation = chroma_client.get_collection("regulation_e_2026")


def search_regulation_e(question: str) -> dict:
    """
    Search official Regulation E text about electronic fund transfers,
    such as unauthorized transfers, error resolution and consumer liability.
    """
    embedding = client.models.embed_content(
        model="gemini-embedding-001", contents=question
    ).embeddings[0].values

    results = regulation.query(query_embeddings=[embedding], n_results=5)

    sources = []
    for meta in results["metadatas"][0]:
        if meta["section"] not in sources:
            sources.append(meta["section"])

    return {
        "passages": results["documents"][0],
        "retrieved_sections": sources,
    }