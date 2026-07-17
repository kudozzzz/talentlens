def detect_missing_skills(candidate_skills: list, required_skills_text: str) -> dict:
    if not required_skills_text:
        return {"matched": [], "missing": []}

    required = [s.strip() for s in required_skills_text.split(",") if s.strip()]
    candidate_lower = [c.lower() for c in candidate_skills]

    matched, missing = [], []
    for skill in required:
        skill_lower = skill.lower()
        if any(skill_lower in c or c in skill_lower for c in candidate_lower):
            matched.append(skill)
        else:
            missing.append(skill)

    return {"matched": matched, "missing": missing}


def _dimension_remark(dim: str, score: float) -> str:
    if score >= 75:
        level = "a strong match"
    elif score >= 50:
        level = "a moderate match"
    elif score >= 25:
        level = "a weak match"
    else:
        level = "a poor match"

    remarks = {
        "skills": f"Your technical skills are {level} for this role.",
        "experience": f"Your work experience is {level} for the stated requirements.",
        "education": f"Your educational background is {level} for this position.",
        "projects": f"Your project portfolio is {level} for the role's responsibilities."
    }
    return remarks.get(dim, f"{dim}: {level}.")


def _improvement_suggestion(dim: str, missing_skills: list) -> str:
    suggestions = {
        "skills": (
            "Consider adding or gaining exposure to the missing skills listed above, "
            "and ensure all relevant skills you already have are explicitly named in your resume."
            if missing_skills else
            "Your skills coverage is good; ensure they are prominently listed."
        ),
        "experience": (
            "If you have relevant experience not clearly described, expand it with "
            "specifics (role, duration, technologies). If your experience is in a different "
            "domain, highlight transferable work."
        ),
        "education": (
            "If your degree or field differs from the requirement, highlight relevant "
            "coursework or certifications that bridge the gap."
        ),
        "projects": (
            "Add or emphasize projects that align with this role's responsibilities. "
            "Name the tools and techniques explicitly in project descriptions."
        )
    }
    return suggestions.get(dim, "")


def generate_feedback_report(
    scored_result: dict,
    explanation: dict,
    candidate_info: dict,
    job_description: dict,
    weak_threshold: float = 50.0
) -> dict:
    dims = scored_result["dimension_scores"]
    skill_gap = detect_missing_skills(
        candidate_info.get("skills_list", []),
        job_description.get("required_skills", "")
    )

    strengths = [
        {"dimension": d, "score": s, "remark": _dimension_remark(d, s)}
        for d, s in dims.items() if s >= weak_threshold
    ]
    gaps = [
        {
            "dimension": d,
            "score": s,
            "remark": _dimension_remark(d, s),
            "suggestion": _improvement_suggestion(d, skill_gap["missing"])
        }
        for d, s in dims.items() if s < weak_threshold
    ]

    strengths.sort(key=lambda x: x["score"], reverse=True)
    gaps.sort(key=lambda x: x["score"])

    margin = explanation["margin"]
    if scored_result["is_shortlisted"]:
        verdict_text = (
            f"You scored {scored_result['final_score']}/100 for this role and were "
            f"shortlisted, {abs(margin)} points above the threshold of "
            f"{scored_result['threshold_used']}."
        )
    else:
        verdict_text = (
            f"You scored {scored_result['final_score']}/100 for this role, "
            f"{abs(margin)} points below the shortlist threshold of "
            f"{scored_result['threshold_used']}."
        )

    return {
        "candidate_name": scored_result["name"],
        "decision": scored_result["decision"],
        "final_score": scored_result["final_score"],
        "verdict_text": verdict_text,
        "strengths": strengths,
        "gaps": gaps,
        "skills_matched": skill_gap["matched"],
        "skills_missing": skill_gap["missing"],
        "strongest_dimension": explanation["strongest_dimension"],
        "weakest_dimension": explanation["weakest_dimension"]
    }


def format_report_text(report: dict) -> str:
    lines = [
        "=" * 60,
        f"CANDIDATE FEEDBACK REPORT — {report['candidate_name']}",
        "=" * 60,
        "",
        f"DECISION: {report['decision']} ({report['final_score']}/100)",
        "",
        report["verdict_text"],
        "",
        "--- STRENGTHS ---"
    ]
    if report["strengths"]:
        for s in report["strengths"]:
            lines.append(f"  [{s['score']}/100] {s['remark']}")
    else:
        lines.append("  No dimension scored above the strength threshold.")

    lines += ["", "--- AREAS TO IMPROVE ---"]
    if report["gaps"]:
        for g in report["gaps"]:
            lines.append(f"  [{g['score']}/100] {g['remark']}")
            lines.append(f"           Suggestion: {g['suggestion']}")
    else:
        lines.append("  No significant gaps detected.")

    lines += ["", "--- SKILLS ANALYSIS ---"]
    lines.append(f"  Matched required skills: {', '.join(report['skills_matched']) or 'None'}")
    lines.append(f"  Missing required skills: {', '.join(report['skills_missing']) or 'None'}")
    lines.append("")
    lines.append("=" * 60)

    return "\n".join(lines)