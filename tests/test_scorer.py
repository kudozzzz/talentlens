import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import parse_resume
from src.extractor import extract_candidate_info
from src.matcher import match_resume_to_job
from src.scorer import score_candidate

result = parse_resume("data/raw/Aryan_Sinha.pdf")
candidate_info = extract_candidate_info(result["raw_text"])

jobs = {
    "ML Engineer": {
        "required_skills": "Python, Machine Learning, NLP, TensorFlow, scikit-learn, deep learning",
        "experience_requirements": "2+ years of experience in machine learning or data science",
        "education_requirements": "Bachelor's degree in Computer Science or related field",
        "responsibilities": "Build ML models, develop NLP pipelines, deploy models to production",
        "full_text": """We are looking for a Machine Learning Engineer with strong Python skills.
        Requirements: Python, TensorFlow, scikit-learn, NLP, deep learning experience.
        2+ years experience in ML or data science. Bachelor's degree in CS or related field."""
    },
    "Healthcare/GAN": {
        "required_skills": "Python, deep learning, computer vision, GANs, TensorFlow, anomaly detection",
        "experience_requirements": "Experience with medical imaging, GAN-based models, MLOps",
        "education_requirements": "Bachelor's degree in Computer Science or Engineering",
        "responsibilities": "Build GAN models for medical image analysis, deploy ML pipelines, work with healthcare data",
        "full_text": """Looking for ML engineer with experience in GANs and medical imaging.
        Skills: Python, TensorFlow, deep learning, computer vision, anomaly detection."""
    },
    "Accountant": {
        "required_skills": "Accounting, financial reporting, Excel, SAP, auditing, taxation",
        "experience_requirements": "3+ years in finance or accounting",
        "education_requirements": "Bachelor's degree in Commerce or Finance",
        "responsibilities": "Prepare financial statements, manage accounts, tax filing",
        "full_text": """Looking for a Chartered Accountant with SAP experience.
        Skills: accounting, financial reporting, Excel, SAP, auditing."""
    }
}

print("=== SCORER TEST (CALIBRATED) ===\n")
for job_name, jd in jobs.items():
    match_scores = match_resume_to_job(candidate_info, jd)
    scored = score_candidate(candidate_info, match_scores, role_type="ml_engineer")
    print(f"--- {job_name} ---")
    print(f"Final score:  {scored['final_score']} / 100")
    print(f"Decision:     {scored['decision']} ({scored['confidence']} confidence)")
    print(f"Dimensions:   Skills {scored['dimension_scores']['skills']} | "
          f"Exp {scored['dimension_scores']['experience']} | "
          f"Proj {scored['dimension_scores']['projects']} | "
          f"Edu {scored['dimension_scores']['education']}")
    print()