import argparse
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from src.data_loader import load_data
from src.model import get_model

def evaluate_model(y_true, y_pred, output_file="evaluation/results_summary.md"):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    results = (
        f"--- Model Performance Evaluation ---\n"
        f"Accuracy : {accuracy:.4f}\n"
        f"Precision: {precision:.4f}\n"
        f"Recall   : {recall:.4f}\n"
        f"F1-Score : {f1:.4f}\n"
        f"------------------------------------\n"
    )

    print(results)
    
    report = classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"])
    print("Detailed Classification Report:")
    print(report)

    # Ensure evaluation directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        f.write("# Phishing Model Results Summary\n\n")
        f.write("## Overall Metrics\n")
        f.write("```text\n")
        f.write(results)
        f.write("```\n\n")
        f.write("## Classification Report\n")
        f.write("```text\n")
        f.write(report)
        f.write("```\n")
    print(f"Results saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate a phishing detection model.")
    parser.add_argument("--data", type=str, help="Path to a CSV dataset. If not provided, synthetic data is used.", default=None)
    args = parser.parse_args()

    # Load Data
    X, y = load_data(args.data)

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Data split into training ({len(y_train)} samples) and testing ({len(y_test)} samples) sets.")

    # Train Model
    print("Training Model...")
    model = get_model()
    model.fit(X_train, y_train)

    # Predict
    print("Predicting on test set...")
    y_pred = model.predict(X_test)

    # Evaluate Performance
    evaluate_model(y_test, y_pred)

if __name__ == "__main__":
    main()
