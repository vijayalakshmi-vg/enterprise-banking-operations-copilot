from sklearn.metrics import classification_report
import pandas as pd


def analyze_errors(
    all_labels,
    all_predictions,
    label_encoder,
    test_df
):

    # =========================================================
    # 1. Generate classification report
    # =========================================================

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=label_encoder.classes_,
        output_dict=True
    )

    # Convert report to DataFrame
    report_df = pd.DataFrame(report).transpose()

    # Remove overall metrics
    class_report = report_df[
        ~report_df.index.isin(
            ["accuracy", "macro avg", "weighted avg"]
        )
    ]

    # =========================================================
    # 2. Find classes with lowest recall
    # =========================================================

    weak_classes = class_report.sort_values(
        "recall",
        ascending=True
    )

    print("\nClasses with lowest recall:\n")

    print(
        weak_classes[
            ["precision", "recall", "f1-score", "support"]
        ].head(10)
    )

    # =========================================================
    # 3. Analyze ALL misclassifications
    # =========================================================

    confusion_data = []

    for actual, predicted in zip(
        all_labels,
        all_predictions
    ):

        # Keep only incorrect predictions
        if actual != predicted:

            actual_class = label_encoder.inverse_transform(
                [actual]
            )[0]

            predicted_class = label_encoder.inverse_transform(
                [predicted]
            )[0]

            confusion_data.append(
                {
                    "actual": actual_class,
                    "predicted": predicted_class
                }
            )

    # Convert misclassifications to DataFrame
    confusion_df = pd.DataFrame(confusion_data)

    # Count how many times each actual → predicted
    # confusion happened
    confusion_counts = (
        confusion_df
        .groupby(
            ["actual", "predicted"]
        )
        .size()
        .reset_index(
            name="count"
        )
        .sort_values(
            "count",
            ascending=False
        )
    )

    print("\nMost common misclassifications:\n")

    print(
        confusion_counts.head(20)
    )