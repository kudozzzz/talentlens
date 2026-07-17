import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import parse_resume
from src.extractor import extract_candidate_info
from src.matcher import match_resume_to_job
from src.scorer import score_candidate
from src.explainer import explain_semantic_decision
from src.feedback import generate_feedback_report, format_report_text

result = parse_resume("data/raw/Aryan_Sinha.pdf")
candidate_info = extract_candidate_info(result["raw_text"])

jobs = {
    "ML Engineer (should shortlist)": {
        "required_skills": "Python, Machine Learning, NLP, TensorFlow, scikit-learn, deep learning",
        "experience_requirements": "2+ years of experience in machine learning or data science",
        "education_requirements": "Bachelor's degree in Computer Science or related field",
        "responsibilities": "Build ML models, develop NLP pipelines, deploy models to production",
        "full_text": "Machine Learning Engineer role requiring Python, TensorFlow, NLP."
    },
    "Accountant (should reject)": {
        "required_skills": "Accounting, financial reporting, Excel, SAP, auditing, taxation",
        "experience_requirements": "3+ years in finance or accounting",
        "education_requirements": "Bachelor's degree in Commerce or Finance",
        "responsibilities": "Prepare financial statements, manage accounts, tax filing",
        "full_text": "Chartered Accountant role with SAP experience."
    }
}

for label, jd in jobs.items():
    match_scores = match_resume_to_job(candidate_info, jd)
    scored = score_candidate(candidate_info, match_scores, role_type="ml_engineer")
    explanation = explain_semantic_decision(scored)
    report = generate_feedback_report(scored, explanation, candidate_info, jd)
    print(f"\n############ {label} ############\n")
    print(format_report_text(report))