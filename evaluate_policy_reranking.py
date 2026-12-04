
from pathlib import Path
import csv

from sentence_transformers import CrossEncoder

from document_engineering.retrieval.policy_router import (
    route_question,
    select_relevant_policies
)

from document_engineering.retrieval.retrieve_documents import (
    retrieve_documents
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

POLICY_TOP_K = 5
CHUNK_TOP_K = 20
FINAL_CHUNK_K = 5

PROJECT_ROOT = Path(__file__).resolve().parent

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluation_results"
    / "policy_reranking_comparison.csv"
)


# ==========================================
# 2. LOAD RERANKER
# ==========================================

reranker = CrossEncoder(RERANKER_MODEL)


# ==========================================
# 3. POLICY TEST DATASET
# ==========================================

test_cases = [
    {
        "question": "I moved recently. How can I make sure the bank has my new home address?",
        "expected_policy": "POL-CIM-001"
    },
    {
        "question": "My account was debited, but the recipient says the money never arrived. What can I do?",
        "expected_policy": "POL-FTO-002"
    },
    {
        "question": "I can't find my debit card. How can I prevent someone from using it?",
        "expected_policy": "POL-CARD-003"
    },
    {
        "question": "I noticed some activity in my account that I don't recognize. What should I do?",
        "expected_policy": "POL-SEC-004"
    },
    {
        "question": "I want to open a bank account. What should I prepare before visiting the bank?",
        "expected_policy": "POL-KYC-005"
    },
    {
        "question": "I have a regular income but I'm not sure whether I qualify for a bank loan. How can I check?",
        "expected_policy": "POL-LOAN-006"
    },
    {
        "question": "There is an unexpected deduction from my account. How can I find out what it is for?",
        "expected_policy": "POL-FEE-007"
    },
    {
        "question": "Someone used my card without permission. How can I get the money back?",
        "expected_policy": "POL-DIS-008"
    },
    {
        "question": "I contacted the bank about an issue, but nobody has resolved it. What can I do next?",
        "expected_policy": "POL-COM-009"
    },
    {
        "question": "I haven't used my savings account for a long time, and now I can't access it. How can I use it again?",
        "expected_policy": "POL-ACD-010"
    }
]


# ==========================================
# 4. POLICY RERANKING
# ==========================================

def rerank_policies(question, routing_results):

    policy_ids = routing_results["ids"][0]
    descriptions = routing_results["documents"][0]

    pairs = [
        (question, description)
        for description in descriptions
    ]

    scores = reranker.predict(pairs)

    ranked_policies = []

    for policy_id, description, score in zip(
        policy_ids,
        descriptions,
        scores
    ):
        ranked_policies.append({
            "document_id": policy_id,
            "description": description,
            "reranker_score": float(score)
        })

    ranked_policies.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    return ranked_policies


# ==========================================
# 5. CHUNK RERANKING
# ==========================================

def rerank_chunks(question, retrieved_chunks):

    chunk_ids = retrieved_chunks["ids"][0]
    documents = retrieved_chunks["documents"][0]
    metadatas = retrieved_chunks["metadatas"][0]
    distances = retrieved_chunks["distances"][0]

    pairs = [
        (question, document)
        for document in documents
    ]

    scores = reranker.predict(pairs)

    ranked_chunks = []

    for chunk_id, document, metadata, distance, score in zip(
        chunk_ids,
        documents,
        metadatas,
        distances,
        scores
    ):
        ranked_chunks.append({
            "chunk_id": chunk_id,
            "document_id": metadata.get("document_id"),
            "content": document,
            "vector_distance": float(distance),
            "reranker_score": float(score)
        })

    ranked_chunks.sort(
        key=lambda x: x["reranker_score"],
        reverse=True
    )

    return ranked_chunks[:FINAL_CHUNK_K]


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

def calculate_metrics(ranked_policy_ids, expected_policy):

    reciprocal_rank = 0

    if expected_policy in ranked_policy_ids:
        rank = ranked_policy_ids.index(expected_policy) + 1
        reciprocal_rank = 1 / rank

    return {
        "top1": ranked_policy_ids[0] == expected_policy,
        "hit3": expected_policy in ranked_policy_ids[:3],
        "hit5": expected_policy in ranked_policy_ids[:5],
        "rr": reciprocal_rank
    }


# ==========================================
# 7. RUN CONFIGURATIONS B AND C
# ==========================================

def evaluate():

    results_output = []

    metrics = {
        "B": [],
        "C": []
    }

    for index, case in enumerate(test_cases, start=1):

        question = case["question"]
        expected_policy = case["expected_policy"]

        print(f"\n{'=' * 70}")
        print(f"QUESTION {index}: {question}")

        # ----------------------------------
        # Retrieve policy candidates
        # ----------------------------------

        routing_results = route_question(
            question,
            top_k=POLICY_TOP_K
        )

        # Existing baseline selection determines
        # how many policies we retain.
        baseline_selection = select_relevant_policies(
            routing_results,
            threshold=0.70
        )

        selection_count = len(baseline_selection)

        # ----------------------------------
        # Configuration B and C:
        # Rerank policy candidates
        # ----------------------------------

        ranked_policies = rerank_policies(
            question,
            routing_results
        )

        ranked_policy_ids = [
            policy["document_id"]
            for policy in ranked_policies
        ]

        policy_metrics = calculate_metrics(
            ranked_policy_ids,
            expected_policy
        )

        selected_policies = ranked_policies[:selection_count]

        selected_policy_ids = [
            policy["document_id"]
            for policy in selected_policies
        ]

        metrics["B"].append(policy_metrics)
        metrics["C"].append(policy_metrics)

        print("\nReranked policies:", ranked_policy_ids)
        print("Selected policies:", selected_policy_ids)

        # ----------------------------------
        # Configuration B:
        # Vector Top-5 chunks
        # ----------------------------------

        chunks_b = retrieve_documents(
            question,
            selected_policy_ids,
            top_k=FINAL_CHUNK_K
        )

        # ----------------------------------
        # Configuration C:
        # Vector Top-20 + CrossEncoder
        # ----------------------------------

        chunks_c_candidates = retrieve_documents(
            question,
            selected_policy_ids,
            top_k=CHUNK_TOP_K
        )

        ranked_chunks_c = rerank_chunks(
            question,
            chunks_c_candidates
        )

        # ----------------------------------
        # Save comparison results
        # ----------------------------------

        for rank, chunk_id in enumerate(
            chunks_b["ids"][0],
            start=1
        ):
            metadata = chunks_b["metadatas"][0][rank - 1]

            results_output.append({
                "question": question,
                "configuration": "B",
                "chunk_rank": rank,
                "chunk_id": chunk_id,
                "document_id": metadata.get("document_id"),
                "content": chunks_b["documents"][0][rank - 1],
                "reranker_score": None
            })

        for rank, chunk in enumerate(
            ranked_chunks_c,
            start=1
        ):
            results_output.append({
                "question": question,
                "configuration": "C",
                "chunk_rank": rank,
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "content": chunk["content"],
                "reranker_score": chunk["reranker_score"]
            })

    # ======================================
    # 8. PRINT POLICY METRICS
    # ======================================

    print("\n" + "=" * 70)
    print("POLICY RERANKING RESULTS")
    print("=" * 70)

    for config in ["B", "C"]:

        config_metrics = metrics[config]
        total = len(config_metrics)

        print(f"\nConfiguration {config}")
        print(
            "Top-1:",
            sum(m["top1"] for m in config_metrics) / total
        )
        print(
            "Hit@3:",
            sum(m["hit3"] for m in config_metrics) / total
        )
        print(
            "Hit@5:",
            sum(m["hit5"] for m in config_metrics) / total
        )
        print(
            "MRR:",
            sum(m["rr"] for m in config_metrics) / total
        )

    # ======================================
    # 9. SAVE CHUNK RESULTS
    # ======================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "configuration",
                "chunk_rank",
                "chunk_id",
                "document_id",
                "content",
                "reranker_score"
            ]
        )

        writer.writeheader()
        writer.writerows(results_output)

    print("\nResults saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    evaluate()
