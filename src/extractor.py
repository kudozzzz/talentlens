import spacy
import re

nlp = spacy.load("en_core_web_sm")

SECTION_HEADERS = {
    "skills": [
        "skills", "technical skills", "core competencies",
        "technologies", "tools", "tech stack"
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment", "internship", "internships"
    ],
    "education": [
        "education", "academic background", "qualifications",
        "academic qualifications"
    ],
    "projects": [
        "projects", "personal projects", "academic projects",
        "key projects", "notable projects"
    ],
    "achievements": [
        "achievements", "awards", "certifications",
        "accomplishments", "honours", "honors"
    ],
    "publications": [
        "publications", "research", "papers", "publication"
    ]
}

def extract_sections(raw_text: str) -> dict:
    lines = raw_text.split("\n")
    sections = {key: "" for key in SECTION_HEADERS}
    sections["header"] = ""

    current_section = "header"

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        matched_section = _match_section_header(stripped)
        if matched_section:
            current_section = matched_section
        else:
            sections[current_section] += stripped + " "

    sections = {k: v.strip() for k, v in sections.items()}
    return sections

def _match_section_header(line: str) -> str:
    normalized = line.lower().strip().rstrip(":")
    for section, keywords in SECTION_HEADERS.items():
        if normalized in keywords:
            return section
    return None

def extract_skills_list(skills_text: str) -> list:
    if not skills_text:
        return []
    skills = re.split(r"[,\|•\n]+", skills_text)
    skills = [s.strip() for s in skills if len(s.strip()) > 1]
    return skills

def extract_years_of_experience(experience_text: str) -> float:
    if not experience_text:
        return 0.0

    doc = nlp(experience_text)
    date_patterns = re.findall(
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s,]+(\d{4})",
        experience_text.lower()
    )

    years = re.findall(r"\b(20\d{2})\b", experience_text)
    years = sorted(set([int(y) for y in years]))

    if len(years) >= 2:
        return float(years[-1] - years[0])
    elif len(years) == 1:
        return 1.0
    return 0.0

def extract_candidate_info(raw_text: str) -> dict:
    sections = extract_sections(raw_text)
    skills_list = extract_skills_list(sections.get("skills", ""))
    experience_years = extract_years_of_experience(sections.get("experience", ""))

    email_match = re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", raw_text)
    phone_match = re.search(r"(\+?\d[\d\s\-]{8,13}\d)", raw_text)
    name_line = raw_text.strip().split("\n")[0].strip()

    return {
        "name": name_line,
        "email": email_match.group() if email_match else "",
        "phone": phone_match.group() if phone_match else "",
        "sections": sections,
        "skills_list": skills_list,
        "experience_years": experience_years,
        "skills_text": sections.get("skills", ""),
        "experience_text": sections.get("experience", ""),
        "education_text": sections.get("education", ""),
        "projects_text": sections.get("projects", ""),
    }