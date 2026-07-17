import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import parse_resume
from src.extractor import extract_candidate_info
from src.matcher import match_resume_to_job
from src.scorer import score_candidate
from src.explainer import explain_rf_prediction, explain_semantic_decision

result = parse_resume("data/raw/Aryan_Sinha.pdf")
candidate_info = extract_candidate_info(result["raw_text"])

print("=== PART 1: SHAP on RF baseline ===")
rf_explanation = explain_rf_prediction(result["raw_text"])
print(f"RF decision: {rf_explanation['prediction']} (p={rf_explanation['probability']})")
print("\nTop words pushing toward SHORTLIST:")
for c in rf_explanation["pushed_toward_shortlist"]:
    print(f"  +{c['shap_value']:<10} {c['feature']}")
print("\nTop words pushing toward REJECT:")
for c in rf_explanation["pushed_toward_reject"]:
    print(f"  {c['shap_value']:<10} {c['feature']}")

print("\n=== PART 2: Semantic system decision breakdown ===")
ml_job = {
    "required_skills": "Python, Machine Learning, NLP, TensorFlow, scikit-learn, deep learning",
    "experience_requirements": "2+ years of experience in machine learning or data science",
    "education_requirements": "Bachelor's degree in Computer Science or related field",
    "responsibilities": "Build ML models, develop NLP pipelines, deploy models to production",
    "full_text": "Machine Learning Engineer role requiring Python, TensorFlow, NLP."
}

match_scores = match_resume_to_job(candidate_info, ml_job)
scored = score_candidate(candidate_info, match_scores, role_type="ml_engineer")
explanation = explain_semantic_decision(scored)

print(explanation["summary"])
print("\nDimension contributions:")
for c in explanation["contributions"]:
    print(f"  {c['dimension']:<12} score {c['calibrated_score']:>6} x weight {c['weight']} "
          f"= {c['contribution_to_final']:>6} points")