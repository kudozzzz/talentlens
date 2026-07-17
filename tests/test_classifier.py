import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.classifier import load_kaggle_dataset, train_rf_baseline, predict_resume
from src.parser import parse_resume

print("=== CLASSIFIER TEST ===\n")

df = load_kaggle_dataset("data/raw/Resume.csv")
print(f"Dataset loaded: {len(df)} resumes, {df['Category'].nunique()} categories")
print(f"\nCategory distribution:\n{df['Category'].value_counts()}\n")

metrics = train_rf_baseline(df, target_category="INFORMATION-TECHNOLOGY")

print(f"--- RF Baseline: target = {metrics['target_category']} ---")
print(f"Train size: {metrics['train_size']} | Test size: {metrics['test_size']} "
      f"| Positives in test: {metrics['positives_in_test']}")
print(f"Accuracy:  {metrics['accuracy']}")
print(f"Precision: {metrics['precision']}")
print(f"Recall:    {metrics['recall']}")
print(f"F1 score:  {metrics['f1']}")
print(f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")

# print("\n--- Sanity check on Aryan's resume ---")
# result = parse_resume("data/raw/Aryan_Sinha.pdf")
# prediction = predict_resume(result["raw_text"])
# print(f"RF says: {prediction['prediction']} (probability: {prediction['probability']})")