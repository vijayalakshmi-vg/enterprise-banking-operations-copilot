import chromadb
from google import genai

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from config import get_gemini_api_key

QUESTION = "What types of accounts and electronic fund transfers are covered by Regulation E?"
DB_PATH = str(ROOT / "document_engineering" / "output" / "chroma_db")# use the path from your storage script

client = genai.Client(api_key=get_gemini_api_key())  # reads your API key from the environment
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=QUESTION,
)

db = chromadb.PersistentClient(path=DB_PATH)
collection = db.get_collection("regulation_e_2026")
everything = collection.query(
    query_embeddings=[result.embeddings[0].values],
    n_results=collection.count(),
)

print("\n--- 1005.2 chunks ---")
rows = zip(everything["distances"][0], everything["metadatas"][0], everything["documents"][0])
for rank, (distance, meta, text) in enumerate(rows, 1):
    number = meta["section"].split()[1]  # e.g. "1005.2"
    if number == "1005.2":
        print(f"\nrank {rank}  distance={distance:.4f}")
        print(text)