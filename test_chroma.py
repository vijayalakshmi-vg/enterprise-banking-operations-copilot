import sys
print("Python:", sys.version, flush=True)

from sentence_transformers import SentenceTransformer
import chromadb
print("chromadb:", chromadb.__version__, flush=True)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
texts = ["How do I block my card?", "What is the daily ATM withdrawal limit?"]
emb = model.encode(texts).tolist()
print("embedding dim:", len(emb[0]), flush=True)

client = chromadb.EphemeralClient()
col = client.get_or_create_collection("stack_test")
print("Before upsert", flush=True)
col.upsert(ids=["a", "b"], documents=texts, embeddings=emb)
print("After upsert", flush=True)
print("Count:", col.count(), flush=True)

res = col.query(query_embeddings=model.encode(["lost card"]).tolist(), n_results=1)
print("Top hit:", res["documents"][0][0], flush=True)