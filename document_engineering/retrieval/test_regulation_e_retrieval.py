
import chromadb
from pathlib import Path
from google import genai
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from config import get_gemini_api_key

ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "output" / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_collection(
    name="regulation_e_2026"
)

gemini_client = genai.Client(
    api_key=get_gemini_api_key()
)

MODEL_NAME = "gemini-embedding-001"


test_questions = [
    {
        "question": "What is the consumer's liability for unauthorized electronic transfers?",
        "expected_section": "1005.6"
    },
    {
        "question": "How should a consumer report an error in an electronic fund transfer?",
        "expected_section": "1005.11"
    },
    {
        "question": "What disclosures must financial institutions provide?",
        "expected_section": "1005.7"
    },
    {
        "question": "What are the requirements for overdraft services?",
        "expected_section": "1005.17"
    },
    {
        "question": "What rules apply to prepaid accounts?",
        "expected_section": "1005.18"
    }
]


def retrieve(question, top_k=5):

    response = gemini_client.models.embed_content(
        model=MODEL_NAME,
        contents=question
    )

    query_embedding = response.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


def main():

    for test in test_questions:

        question = test["question"]

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("EXPECTED SECTION:", test["expected_section"])

        results = retrieve(question)

        for i, (document, metadata, distance) in enumerate(
            zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )
        ):

            print(f"\nRank {i + 1}")
            print("Section:", metadata.get("section"))
            print("Distance:", round(distance, 4))
            print("Content:", document[:400])


if __name__ == "__main__":
    main()
