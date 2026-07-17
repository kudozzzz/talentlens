import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

DEGREE_LEVELS = {
    "phd": 4, "ph.d": 4, "doctorate": 4,
    "master": 3, "m.tech": 3, "mtech": 3, "m.s": 3, "m.sc": 3, "msc": 3, "mba": 3,
    "bachelor": 2, "b.tech": 2, "btech": 2, "b.e": 2, "b.sc": 2, "bsc": 2, "bca": 2,
    "diploma": 1
}

FIELD_SYNONYM_GROUPS = [
    {"computer science", "cse", "computer engineering", "b.tech", "btech",
     "information technology", "software engineering", "aiml",
     "artificial intelligence", "machine learning", "data science"},
    {"electronics", "ece", "electrical"},
    {"commerce", "finance", "accounting", "b.com", "bcom"},
    {"mechanical"},
    {"civil"},
    {"biology", "biotech"},
    {"physics"},
    {"mathematics", "statistics"}
]


def get_embedding(text: str) -> np.ndarray:
    if not text or not text.strip():
        return np.zeros(384)
    return model.encode(text, convert_to_numpy=True)


def compute_similarity(text1: str, text2: str) -> float:
    if not text1 or not text2:
        return 0.0
    emb1 = get_embedding(text1)
    emb2 = get_embedding(text2)
    score = cosine_similarity([emb1], [emb2])[0][0]
    return round(float(max(score, 0.0)), 4)


def compute_keyword_overlap(candidate_skills: list, required_skills_text: str) -> float:
    if not candidate_skills or not required_skills_text:
        return 0.0
    required = [s.strip().lower() for s in required_skills_text.split(",")]
    candidate = [s.strip().lower() for s in candidate_skills]
    matches = sum(
        1 for skill in required
        if any(skill in c or c in skill for c in candidate)
    )
    return round(matches / max(len(required), 1), 4)


def compute_hybrid_skill_score(candidate_info: dict, required_skills_text: str) -> float:
    skills_text = ", ".join(candidate_info.get("skills_list", []))
    semantic = compute_similarity(skills_text, required_skills_text)
    keyword = compute_keyword_overlap(
        candidate_info.get("skills_list", []), required_skills_text
    )
    return round(0.6 * semantic + 0.4 * keyword, 4)


def _keyword_overlap_in_text(text: str, required_skills_text: str) -> float:
    if not text or not required_skills_text:
        return 0.0
    text_lower = text.lower()
    required = [s.strip().lower() for s in required_skills_text.split(",") if s.strip()]
    matches = sum(1 for skill in required if skill in text_lower)
    return round(matches / max(len(required), 1), 4)


def compute_projects_score(candidate_info: dict, job_description: dict) -> float:
    projects_text = candidate_info.get("projects_text", "")
    target = (
        job_description.get("responsibilities", "") + " " +
        job_description.get("required_skills", "")
    ).strip()
    semantic = compute_similarity(projects_text, target)
    keyword = _keyword_overlap_in_text(
        projects_text, job_description.get("required_skills", "")
    )
    return round(min(semantic + 0.35 * keyword, 1.0), 4)


def _parse_required_years(experience_requirements: str) -> float:
    if not experience_requirements:
        return 0.0
    match = re.search(r"(\d+)\s*\+?\s*(?:years|yrs|year|yr)", experience_requirements.lower())
    return float(match.group(1)) if match else 0.0


def compute_experience_score(candidate_info: dict, job_description: dict) -> float:
    req_text = job_description.get("experience_requirements", "")
    semantic = compute_similarity(candidate_info.get("experience_text", ""), req_text)
    required_years = _parse_required_years(req_text)

    if required_years > 0:
        candidate_years = float(candidate_info.get("experience_years", 0.0))
        years_score = min(candidate_years / required_years, 1.0)
        return round(0.5 * semantic + 0.5 * years_score, 4)
    return semantic


def _detect_degree_level(text: str) -> int:
    text_lower = text.lower()
    best = 0
    for keyword, level in DEGREE_LEVELS.items():
        if keyword in text_lower:
            best = max(best, level)
    return best


def _detect_field_groups(text: str) -> set:
    text_lower = text.lower()
    groups = set()
    for i, group in enumerate(FIELD_SYNONYM_GROUPS):
        if any(term in text_lower for term in group):
            groups.add(i)
    return groups


def compute_education_score(candidate_info: dict, job_description: dict) -> float:
    edu_text = candidate_info.get("education_text", "")
    req_text = job_description.get("education_requirements", "")

    req_level = _detect_degree_level(req_text)
    cand_level = _detect_degree_level(edu_text)

    if req_level == 0 or cand_level == 0:
        return compute_similarity(edu_text, req_text)

    level_score = 1.0 if cand_level >= req_level else cand_level / req_level

    req_groups = _detect_field_groups(req_text)
    cand_groups = _detect_field_groups(edu_text)

    if not req_groups or "related field" in req_text.lower():
        field_score = 1.0
    elif req_groups & cand_groups:
        field_score = 1.0
    else:
        field_score = 0.0

    return round(0.6 * level_score + 0.4 * field_score, 4)


def match_resume_to_job(candidate_info: dict, job_description: dict) -> dict:
    skills_score = compute_hybrid_skill_score(
        candidate_info, job_description.get("required_skills", "")
    )
    experience_score = compute_experience_score(candidate_info, job_description)
    education_score = compute_education_score(candidate_info, job_description)
    projects_score = compute_projects_score(candidate_info, job_description)

    raw_overall = compute_similarity(
        " ".join([
            ", ".join(candidate_info.get("skills_list", [])),
            candidate_info.get("experience_text", ""),
            candidate_info.get("projects_text", ""),
            candidate_info.get("education_text", "")
        ]),
        job_description.get("full_text", "")
    )

    return {
        "skills_score": skills_score,
        "experience_score": experience_score,
        "education_score": education_score,
        "projects_score": projects_score,
        "raw_overall_cosine": raw_overall,
        "semantic_skills_score": compute_similarity(
            ", ".join(candidate_info.get("skills_list", [])),
            job_description.get("required_skills", "")
        ),
        "keyword_overlap_score": compute_keyword_overlap(
            candidate_info.get("skills_list", []),
            job_description.get("required_skills", "")
        )
    }