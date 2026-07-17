import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.parser import parse_resume
from src.extractor import extract_candidate_info

result = parse_resume("data/raw/Aryan_Sinha.pdf")
info = extract_candidate_info(result["raw_text"])

print("=== EXTRACTOR TEST ===")
print(f"Name: {info['name']}")
print(f"Email: {info['email']}")
print(f"Phone: {info['phone']}")
print(f"Experience years detected: {info['experience_years']}")
print(f"\nSkills list ({len(info['skills_list'])} found):")
for skill in info['skills_list']:
    print(f"  - {skill}")
print(f"\nEducation section:\n{info['education_text'][:200]}")
print(f"\nProjects section:\n{info['projects_text'][:200]}")