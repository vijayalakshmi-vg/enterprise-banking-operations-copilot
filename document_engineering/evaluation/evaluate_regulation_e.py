import re
import json
from pathlib import Path

import chromadb
from google import genai

# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EVAL_FILE = ROOT / "evaluation" / "regulation_e_eval_questions.json"
DB_PATH = ROOT / "output" / "chroma_db"

COLLECTION_NAME = "regulation_e_2026"

EMBEDDING_MODEL = "gemini-embedding-001"
TOP_K = 5

# ==========================================
# 2. INITIALIZE CLIENTS
# ==========================================

from config import get_gemini_api_key

client = genai.Client(
    api_key=get_gemini_api_key()
)

chroma_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

# ==========================================
# 3. LOAD EVALUATION QUESTIONS
# ==========================================

with open(EVAL_FILE, "r", encoding="utf-8") as f:
    questions = json.load(f)

print("Total evaluation questions:", len(questions))
print("Collection records:", collection.count())

# ==========================================
# 4. QUERY EMBEDDING
# ==========================================

def generate_query_embedding(question):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=question
    )

    return response.embeddings[0].values


# ==========================================
# 5. RETRIEVE TOP-K CHUNKS
# ==========================================

def retrieve_chunks(question, top_k=TOP_K):

    query_embedding = generate_query_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    return results

# ==========================================
# 6. NORMALIZE SECTION METADATA
# ==========================================

def extract_section_number(section):

    if not section:
        return None

    match = re.search(r"1005\.\d+", str(section))

    return match.group(0) if match else None
# ==========================================
# 6. EVALUATE EACH QUESTION
# ==========================================

evaluation_results = []

top1_correct = 0
hit_at_3 = 0
hit_at_5 = 0
reciprocal_ranks = []

for question_data in questions:

    question_id = question_data["question_id"]
    question = question_data["question"]

    expected_sections = set(
        question_data["expected_sections"]
    )

    print(f"Processing {question_id}...", flush=True)
    results = retrieve_chunks(question)

    retrieved_sections = []

    for metadata in results["metadatas"][0]:

        section = extract_section_number(
            metadata.get("section")
        )

        if section:
            retrieved_sections.append(section)

    # Remove duplicate sections while preserving rank order.
    ranked_sections = list(dict.fromkeys(retrieved_sections))

    # ======================================
    # METRIC CALCULATIONS
    # ======================================

    # Top-1: at least one expected section at rank 1.
    top1_match = (
        bool(ranked_sections)
        and ranked_sections[0] in expected_sections
    )

    # Hit@K: at least one expected section in top K.
    hit3_match = bool(
        expected_sections.intersection(ranked_sections[:3])
    )

    hit5_match = bool(
        expected_sections.intersection(ranked_sections[:5])
    )

    # MRR: reciprocal rank of the first expected section.
    reciprocal_rank = 0

    for rank, section in enumerate(ranked_sections, start=1):

        if section in expected_sections:
            reciprocal_rank = 1 / rank
            break
    matching = []
    total_expected_sections=0
    total_matching_sections=0


    for section in expected_sections:
        if section in ranked_sections[:TOP_K]:
            matching.append(section)

    coverage = len(matching) / len(expected_sections)
    all_sections_retrieved = len(expected_sections) == len(matching)

    total_expected_sections += len(expected_sections)
    total_matching_sections += len(matching)

    all_sections_correct=0
    if all_sections_retrieved:
        all_sections_correct += 1
        

    top1_correct += int(top1_match)
    hit_at_3 += int(hit3_match)
    hit_at_5 += int(hit5_match)

    reciprocal_ranks.append(reciprocal_rank)

    evaluation_results.append({

        "question_id": question_id,
        "question": question,
        "expected_sections": sorted(expected_sections),
        "retrieved_sections": ranked_sections,
        "top1_correct": top1_match,
        "hit_at_3": hit3_match,
        "hit_at_5": hit5_match,
        "reciprocal_rank": reciprocal_rank,
        "matching":matching,
        "coverage":coverage,
        "all_sections_retrieved":all_sections_retrieved

    })

    # ======================================
    # DISPLAY QUESTION RESULTS
    # ======================================

    print("\n" + "=" * 70)
    print(question_id)
    print("Question:", question)
    print("Expected sections:", sorted(expected_sections))
    print("Retrieved sections:", ranked_sections)
    print("Top-1:", top1_match)
    print("Hit@3:", hit3_match)
    print("Hit@5:", hit5_match)
    print("Reciprocal Rank:", reciprocal_rank)


# ==========================================
# 7. FINAL METRICS
# ==========================================

total_questions = len(questions)

top1_accuracy = top1_correct / total_questions
hit_at_3_rate = hit_at_3 / total_questions
hit_at_5_rate = hit_at_5 / total_questions
mrr = sum(reciprocal_ranks) / total_questions
overall_section_coverage = (
    total_matching_sections / total_expected_sections
)

all_sections_accuracy = all_sections_correct / total_questions

print("\n")
print("=" * 70)
print("REGULATION E RETRIEVAL EVALUATION")
print("=" * 70)

print("Total Questions:", total_questions)

print(
    f"Top-1 Accuracy: {top1_correct}/{total_questions} "
    f"({top1_accuracy:.2%})"
)

print(
    f"Hit@3: {hit_at_3}/{total_questions} "
    f"({hit_at_3_rate:.2%})"
)

print(
    f"Hit@5: {hit_at_5}/{total_questions} "
    f"({hit_at_5_rate:.2%})"
)

print(f"MRR: {mrr:.4f}")

print(f"Overall Section Coverage: {overall_section_coverage:.2%}")

print(
    f"All-Sections Accuracy: "
    f"{all_sections_correct}/{total_questions} "
    f"({all_sections_accuracy:.2%})"
)

# ==========================================
# 8. SAVE RESULTS
# ==========================================

OUTPUT_FILE = (
    ROOT / "evaluation" / "regulation_e_retrieval_results.json"
)

summary = {
    "total_questions": total_questions,
    "top1_accuracy": top1_accuracy,
    "hit_at_3": hit_at_3_rate,
    "hit_at_5": hit_at_5_rate,
    "mrr": mrr,
    "results": evaluation_results,
    "overall_section_coverage": overall_section_coverage,
    "all_sections_accuracy": all_sections_accuracy,
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    json.dump(
        summary,
        f,
        indent=4
    )

print("\nResults saved to:", OUTPUT_FILE)
