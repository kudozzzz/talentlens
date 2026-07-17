import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
from src.classifier import load_kaggle_dataset
from src.matcher import match_resume_to_job
from src.scorer import score_candidate

IT_JOB = {
    "required_skills": "Python, Java, SQL, software development, cloud, networking, system administration, databases, web development, IT support",
    "experience_requirements": "Experience in information technology, software, or IT systems",
    "education_requirements": "Bachelor's degree in Computer Science, IT, or related field",
    "responsibilities": "Develop and maintain software, manage IT systems, support infrastructure, build applications",
    "full_text": "Information technology role involving software development, system administration, networking, databases, and IT infrastructure."
}

SECTION_PATTERNS = {
    "skills": r"(?:technical\s+)?skills|highlights|core\s+qualifications|competencies",
    "experience": r"experience|work\s+history|employment|professional\s+background",
    "education": r"education|academic|qualifications",
    "projects": r"projects|accomplishments|achievements",
}

def candidate_info_from_raw(raw_text: str) -> dict:
    text = re.sub(r"\s{2,}", "\n", raw_text).strip()
    low = text.lower()
    marks = []
    for name, pat in SECTION_PATTERNS.items():
        m = re.search(pat, low)
        if m:
            marks.append((m.start(), name))
    marks.sort()
    sections = {}
    for i, (pos, name) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        sections[name] = text[pos:end]
    skills_text = sections.get("skills", text)
    return {
        "name": "candidate",
        "skills_list": [s.strip() for s in re.split(r"[,\n|]", skills_text) if 1 < len(s.strip()) < 40][:30],
        "skills_text": skills_text,
        "experience_text": sections.get("experience", text),
        "education_text": sections.get("education", text),
        "projects_text": sections.get("projects", text),
    }

df = load_kaggle_dataset("data/raw/Resume.csv")
it = df[df["Category"] == "INFORMATION-TECHNOLOGY"].reset_index(drop=True)

for idx in range(5):
    raw = it.loc[idx, "Resume"]
    ci = candidate_info_from_raw(raw)
    ms = match_resume_to_job(ci, IT_JOB)
    sc = score_candidate(ci, ms, role_type="generic", threshold=60.0)
    print(f"\n===== IT resume #{idx} =====")
    print("skills_list count:", len(ci["skills_list"]), "| sample:", ci["skills_list"][:6])
    print("RAW match scores:")
    for k in ["skills_score", "experience_score", "education_score", "projects_score", "keyword_overlap_score"]:
        print(f"   {k}: {ms[k]}")
    print("CALIBRATED:", sc["dimension_scores"], "| final:", sc["final_score"], "| decision:", sc["decision"])