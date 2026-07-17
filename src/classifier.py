import pandas as pd
import re
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

MODEL_DIR = "data/processed"
MODEL_PATH = os.path.join(MODEL_DIR, "rf_baseline.joblib")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")


def clean_resume_text(text: str) -> str:
    text = re.sub(r"http\S+", " ", str(text))
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def load_kaggle_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[["Resume_str", "Category"]].dropna()
    df = df.rename(columns={"Resume_str": "Resume"})
    df["cleaned_resume"] = df["Resume"].apply(clean_resume_text)
    return df


def engineer_binary_labels(df: pd.DataFrame, target_category: str) -> pd.DataFrame:
    df = df.copy()
    df["label"] = (df["Category"] == target_category).astype(int)
    return df


def train_rf_baseline(
    df: pd.DataFrame,
    target_category: str,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    if target_category not in df["Category"].unique():
        raise ValueError(
            f"Category '{target_category}' not in dataset. "
            f"Available: {sorted(df['Category'].unique())}"
        )

    df = engineer_binary_labels(df, target_category)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["cleaned_resume"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(
        max_features=3000,
        stop_words="english",
        ngram_range=(1, 2)
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    metrics = {
        "target_category": target_category,
        "train_size": len(y_train),
        "test_size": len(y_test),
        "positives_in_test": int(y_test.sum()),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report": classification_report(y_test, y_pred, zero_division=0)
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    return metrics


def predict_resume(resume_text: str) -> dict:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not trained yet. Run train_rf_baseline first.")

    clf = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    cleaned = clean_resume_text(resume_text)
    features = vectorizer.transform([cleaned])

    prediction = int(clf.predict(features)[0])
    probability = float(clf.predict_proba(features)[0][1])

    return {
        "prediction": "Shortlisted" if prediction == 1 else "Rejected",
        "probability": round(probability, 4)
    }