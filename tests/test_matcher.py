import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import parse_resume
from src.extractor import extract_candidate_info
from src.matcher import match_resume_to_job

result = parse_resume("data/raw/Aryan_Sinha.pdf")
candidate_info = extract_candidate_info(result["raw_text"])

def show(label, jd):
    s = match_resume_to_job(candidate_info, jd)
    print(f"\n=== {label} ===")
    print(f"Skills score (hybrid):  {s['skills_score']}")
    print(f"  semantic component:   {s['semantic_skills_score']}")
    print(f"  keyword overlap:      {s['keyword_overlap_score']}")
    print(f"Experience score:       {s['experience_score']}")
    print(f"Education score:        {s['education_score']}")
    print(f"Projects score:         {s['projects_score']}")

ml_job = {
    "required_skills": "Python, Machine Learning, NLP, TensorFlow, scikit-learn, deep learning",
    "experience_requirements": "2+ years of experience in machine learning or data science",
    "education_requirements": "Bachelor's degree in Computer Science or related field",
    "responsibilities": "Build ML models, develop NLP pipelines, deploy models to production",
    "full_text": "Machine Learning Engineer role requiring Python, TensorFlow, NLP, deep learning."
}
healthcare_job = {
    "required_skills": "Python, deep learning, computer vision, GANs, TensorFlow, anomaly detection",
    "experience_requirements": "Experience with medical imaging, GAN-based models, MLOps",
    "education_requirements": "Bachelor's degree in Computer Science or Engineering",
    "responsibilities": "Build GAN models for medical image analysis, deploy ML pipelines, work with healthcare data",
    "full_text": "ML engineer with GANs and medical imaging. Python, TensorFlow, deep learning, computer vision."
}
accountant_job = {
    "required_skills": "Accounting, financial reporting, Excel, SAP, auditing, taxation",
    "experience_requirements": "3+ years in finance or accounting",
    "education_requirements": "Bachelor's degree in Commerce or Finance",
    "responsibilities": "Prepare financial statements, manage accounts, tax filing",
    "full_text": "Chartered Accountant with SAP experience. Accounting, financial reporting, auditing."
}

show("TEST 1: ML Engineer Job", ml_job)
show("TEST 2: Healthcare/GAN Job", healthcare_job)
show("TEST 3: Accountant Job (sanity check)", accountant_job)