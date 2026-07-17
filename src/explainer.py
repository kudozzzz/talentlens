import shap
import joblib
import numpy as np
import os

from src.classifier import MODEL_PATH, VECTORIZER_PATH, clean_resume_text


def explain_rf_prediction(resume_text: str, top_n: int = 10) -> dict:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Train the RF baseline first.")

    clf = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    cleaned = clean_resume_text(resume_text)
    features = vectorizer.transform([cleaned])
    feature_names = vectorizer.get_feature_names_out()

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(features.toarray())

    if isinstance(shap_values, list):
        values = shap_values[1][0]
    elif shap_values.ndim == 3:
        values = shap_values[0, :, 1]
    else:
        values = shap_values[0]

    contributions = [
        {"feature": feature_names[i], "shap_value": round(float(values[i]), 5)}
        for i in np.nonzero(features.toarray()[0])[0]
    ]
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    positive = [c for c in contributions if c["shap_value"] > 0][:top_n]
    negative = [c for c in contributions if c["shap_value"] < 0][:top_n]

    prediction = int(clf.predict(features)[0])
    probability = float(clf.predict_proba(features)[0][1])

    return {
        "prediction": "Shortlisted" if prediction == 1 else "Rejected",
        "probability": round(probability, 4),
        "pushed_toward_shortlist": positive,
        "pushed_toward_reject": negative
    }


def explain_semantic_decision(scored_result: dict) -> dict:
    weights = scored_result["weights_used"]
    dims = scored_result["dimension_scores"]
    threshold = scored_result["threshold_used"]
    final = scored_result["final_score"]

    name_map = {
        "skills_score": "skills",
        "experience_score": "experience",
        "education_score": "education",
        "projects_score": "projects"
    }

    contributions = []
    for weight_key, dim_key in name_map.items():
        weight = weights[weight_key]
        score = dims[dim_key]
        contribution = round(weight * score, 2)
        contributions.append({
            "dimension": dim_key,
            "calibrated_score": score,
            "weight": weight,
            "contribution_to_final": contribution
        })

    contributions.sort(key=lambda x: x["contribution_to_final"], reverse=True)

    strongest = contributions[0]
    weakest = contributions[-1]

    margin = round(final - threshold, 2)

    return {
        "final_score": final,
        "threshold": threshold,
        "margin": margin,
        "decision": scored_result["decision"],
        "contributions": contributions,
        "strongest_dimension": strongest["dimension"],
        "weakest_dimension": weakest["dimension"],
        "summary": (
            f"Final score {final}/100 vs threshold {threshold} "
            f"(margin {'+' if margin >= 0 else ''}{margin}). "
            f"Strongest driver: {strongest['dimension']} "
            f"(contributed {strongest['contribution_to_final']} points). "
            f"Weakest: {weakest['dimension']} "
            f"(contributed {weakest['contribution_to_final']} points)."
        )
    }