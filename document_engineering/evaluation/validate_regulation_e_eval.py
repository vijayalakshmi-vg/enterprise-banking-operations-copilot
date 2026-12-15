
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

EVAL_FILE = ROOT / "evaluation" / "regulation_e_eval_questions.json"
RECORDS_FILE = ROOT / "output" / "regulation_e_records.json"

with open(EVAL_FILE, "r", encoding="utf-8") as f:
    questions = json.load(f)

with open(RECORDS_FILE, "r", encoding="utf-8") as f:
    records = json.load(f)

# 1. Check total questions
print("Total questions:", len(questions))

# 2. Check duplicate question IDs
ids = [q["question_id"] for q in questions]
duplicates = [key for key, count in Counter(ids).items() if count > 1]

print("Duplicate IDs:", duplicates)

# 3. Check required fields
required_fields = {
    "question_id",
    "question",
    "expected_sections",
    "question_type"
}

invalid_records = [
    q["question_id"]
    for q in questions
    if not required_fields.issubset(q.keys())
    or not q["question"].strip()
    or not q["expected_sections"]
]

print("Records with missing/invalid fields:", invalid_records)

# 4. Extract valid section numbers from parsed Regulation E records
valid_sections = {
    match
    for record in records
    for match in re.findall(r"1005\.\d+", record["section"])
}

# 5. Check expected section labels
invalid_sections = []

for q in questions:
    for section in q["expected_sections"]:
        if section not in valid_sections:
            invalid_sections.append(
                (q["question_id"], section)
            )

print("Invalid expected sections:", invalid_sections)

print("\nValidation completed.")
