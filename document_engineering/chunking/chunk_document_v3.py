
import json
import re
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "output" / "cleaned_records.json"
OUTPUT_FILE = ROOT / "output" / "chunks_v3.json"

MAX_CHUNK_SIZE = 200

tokenizer = tiktoken.get_encoding("cl100k_base")


def count_tokens(text):
    return len(tokenizer.encode(text))


def split_long_sentence(sentence):
    """Fallback for a sentence that exceeds the chunk limit."""
    tokens = tokenizer.encode(sentence)
    parts = []

    for start in range(0, len(tokens), MAX_CHUNK_SIZE):
        part = tokens[start:start + MAX_CHUNK_SIZE]
        parts.append(tokenizer.decode(part))

    return parts


def split_into_sentences(text):
    """Split text at sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def create_semantic_chunks(records):

    # Group records by their actual document structure.
    groups = {}

    for record in records:

        key = (
            record.get("document_id"),
            record.get("section"),
            record.get("subsection"),
            record.get("sub_subsection")
        )

        groups.setdefault(key, []).append(record)

    chunks = []

    for key, group_records in groups.items():

        metadata = {
            k: v
            for k, v in group_records[0].items()
            if k != "content"
        }

        # Preserve all content belonging to this subsection.
        text = "\n\n".join(
            record["content"].strip()
            for record in group_records
            if record.get("content", "").strip()
        )

        sentences = split_into_sentences(text)

        current_sentences = []

        def save_chunk():
            if not current_sentences:
                return

            content = " ".join(current_sentences)

            chunks.append({
                "chunk_id": f"chunk_{len(chunks) + 1:04d}",
                **metadata,
                "content": content,
                "token_count": count_tokens(content)
            })

            current_sentences.clear()

        for sentence in sentences:

            # Handle unusually long individual sentences.
            if count_tokens(sentence) > MAX_CHUNK_SIZE:

                save_chunk()

                for part in split_long_sentence(sentence):
                    chunks.append({
                        "chunk_id": f"chunk_{len(chunks) + 1:04d}",
                        **metadata,
                        "content": part,
                        "token_count": count_tokens(part)
                    })

                continue

            candidate = " ".join(
                current_sentences + [sentence]
            )

            if (
                count_tokens(candidate) > MAX_CHUNK_SIZE
                and current_sentences
            ):
                save_chunk()

            current_sentences.append(sentence)

        save_chunk()

    return chunks


def main():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    chunks = create_semantic_chunks(records)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    token_counts = [c["token_count"] for c in chunks]

    print("Input records:", len(records))
    print("V3 chunks created:", len(chunks))
    print("Minimum tokens:", min(token_counts))
    print("Maximum tokens:", max(token_counts))
    print(
        "Average tokens:",
        round(sum(token_counts) / len(token_counts), 2)
    )
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
