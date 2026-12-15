
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EVAL_FILE = ROOT / "evaluation" / "regulation_e_eval_questions.json"
RECORDS_FILE = ROOT / "output" / "regulation_e_records.json"
OUTPUT_FILE = ROOT / "evaluation" / "inspection_11_20.txt"

with open(EVAL_FILE, encoding="utf-8") as f:
    questions = json.load(f)

with open(RECORDS_FILE, encoding="utf-8") as f:
    records = json.load(f)

with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

    for question in questions[20:30]:

        print("\n" + "=" * 70, file=output)
        print(question["question_id"], file=output)
        print("Question:", question["question"], file=output)
        print("Expected sections:", question["expected_sections"], file=output)

        for expected_section in question["expected_sections"]:

            print(f"\n--- Source: § {expected_section} ---", file=output)

            matching_records = [
                record for record in records
                if re.search(
                    rf"\b{re.escape(expected_section)}\b",
                    record["section"]
                )
            ]

            for record in matching_records:
                print(record["content"], file=output)

print("Inspection output saved:", OUTPUT_FILE)
