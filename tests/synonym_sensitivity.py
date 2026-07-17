import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
from sklearn.metrics.pairwise import cosine_similarity
from src.matcher import compute_similarity
from src.classifier import VECTORIZER_PATH, clean_resume_text

# Semantically equivalent phrase pairs — same meaning, different vocabulary.
PAIRS = [
    ("machine learning engineer", "ML specialist building predictive models"),
    ("developed software applications", "engineered application solutions"),
    ("managed databases", "administered data repositories"),
    ("natural language processing", "NLP and text understanding"),
    ("built deep learning models", "designed neural network architectures"),
    ("data analysis and visualization", "analyzing datasets and creating charts"),
    ("cloud infrastructure deployment", "deploying systems on cloud platforms"),
    ("REST API development", "building RESTful web services"),
]


def tfidf_cosine(a: str, b: str) -> float:
    # How the keyword/TF-IDF model "sees" similarity: shared vocabulary only.
    vec = joblib.load(VECTORIZER_PATH)
    va = vec.transform([clean_resume_text(a)])
    vb = vec.transform([clean_resume_text(b)])
    return round(float(cosine_similarity(va, vb)[0][0]), 4)


def main():
    print("=" * 70)
    print("SYNONYM SENSITIVITY TEST")
    print("Same meaning, different words — how each system scores the pair")
    print("=" * 70)
    print(f"\n{'':<5}{'TF-IDF cosine':>16}{'Semantic cosine':>18}")
    print("-" * 70)

    tfidf_scores, sem_scores = [], []
    for a, b in PAIRS:
        t = tfidf_cosine(a, b)
        s = compute_similarity(a, b)
        tfidf_scores.append(t)
        sem_scores.append(s)
        print(f'  "{a}"')
        print(f'  "{b}"')
        print(f"{'':<5}{t:>16}{s:>18}")
        print()

    avg_t = round(sum(tfidf_scores) / len(tfidf_scores), 4)
    avg_s = round(sum(sem_scores) / len(sem_scores), 4)

    print("-" * 70)
    print(f"{'AVERAGE':<5}{avg_t:>16}{avg_s:>18}")
    print("=" * 70)
    print(f"\nTF-IDF average similarity on equivalent phrases:   {avg_t}")
    print(f"Semantic average similarity on equivalent phrases: {avg_s}")
    print(f"\nSemantic captures {round(avg_s / max(avg_t, 0.0001), 1)}x more "
          f"similarity on vocabulary-variant but meaning-equivalent text.")


if __name__ == "__main__":
    main()