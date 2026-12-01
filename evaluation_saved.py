
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# Paths
MODEL_DIR = Path("models/distilbert_banking77")
OUTPUT_DIR = Path("evaluation_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 128
BATCH_SIZE = 16

# Load the official BANKING77 train and test datasets
BASE_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/"
    "task-specific-datasets/master/banking_data"
)

train_df = pd.read_csv(f"{BASE_URL}/train.csv")
test_df = pd.read_csv(f"{BASE_URL}/test.csv")

# Recreate the label mapping used during training
label_encoder = LabelEncoder()
label_encoder.fit(train_df["category"])

saved_classes = np.load(
    MODEL_DIR / "label_classes.npy",
    allow_pickle=True,
)

if not np.array_equal(label_encoder.classes_, saved_classes):
    raise ValueError(
        "Label mapping mismatch. Check label_classes.npy."
    )

y_true = label_encoder.transform(test_df["category"])

# Load the saved model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

# Run inference in batches; no training takes place
all_predictions = []

with torch.no_grad():
    for start in range(0, len(test_df), BATCH_SIZE):
        texts = test_df["text"].iloc[
            start : start + BATCH_SIZE
        ].tolist()

        inputs = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        outputs = model(**inputs)
        predictions = outputs.logits.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())

y_pred = np.array(all_predictions)

# Overall metrics
accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_true, y_pred, average="weighted", zero_division=0
)

print(f"Test examples: {len(test_df)}")
print(f"Number of intents: {len(saved_classes)}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

# Detailed precision, recall and F1 for every intent
report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(saved_classes)),
    target_names=saved_classes.tolist(),
    zero_division=0,
)

print("\nClassification Report:")
print(report)

(OUTPUT_DIR / "classification_report.txt").write_text(
    report, encoding="utf-8"
)

# Find intents with the lowest recall
report_dict = classification_report(
    y_true,
    y_pred,
    labels=np.arange(len(saved_classes)),
    target_names=saved_classes.tolist(),
    output_dict=True,
    zero_division=0,
)

metrics = pd.DataFrame([
    {
        "intent": intent,
        "precision": report_dict[intent]["precision"],
        "recall": report_dict[intent]["recall"],
        "f1_score": report_dict[intent]["f1-score"],
        "support": report_dict[intent]["support"],
    }
    for intent in saved_classes
]).sort_values("recall")

print("\n10 intents with the lowest recall:")
print(metrics.head(10).to_string(index=False))

metrics.to_csv(
    OUTPUT_DIR / "intent_metrics.csv", index=False
)

# Save misclassified examples for error analysis
errors = test_df[["text", "category"]].copy()
errors["predicted_intent"] = [
    saved_classes[prediction] for prediction in y_pred
]
errors = errors[errors["category"] != errors["predicted_intent"]]

errors.to_csv(
    OUTPUT_DIR / "misclassified_examples.csv", index=False
)

print(f"\nMisclassified examples: {len(errors)}")
print(f"Results saved in: {OUTPUT_DIR.resolve()}")

# Find the most frequent intent confusions
cm = confusion_matrix(
    y_true, y_pred, labels=np.arange(len(saved_classes))
)
np.fill_diagonal(cm, 0)

pairs = [
    (cm[i, j], saved_classes[i], saved_classes[j])
    for i in range(len(saved_classes))
    for j in range(len(saved_classes))
    if cm[i, j] > 0
]
pairs.sort(reverse=True)

print("\nTop 15 intent confusions:")
for count, actual, predicted in pairs[:15]:
    print(f"Actual: {actual} -> Predicted: {predicted}: {count}")
