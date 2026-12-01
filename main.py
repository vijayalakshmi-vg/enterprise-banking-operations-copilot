from data_preparation import test_loader, test_df, label_encoder
from model_training import model
from evaluation import evaluate_model
from error_analysis import analyze_errors


# Step 1: Evaluate the trained model
all_labels, all_predictions = evaluate_model(
    model,
    test_loader,
    label_encoder
)


# Step 2: Analyze the evaluation results
analyze_errors(
    all_labels,
    all_predictions,
    label_encoder,
    test_df
)