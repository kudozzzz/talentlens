DEFAULT_WEIGHTS = {
    "skills_score": 0.40,
    "experience_score": 0.30,
    "projects_score": 0.20,
    "education_score": 0.10
}

ROLE_WEIGHTS = {
    "ml_engineer": {
        "skills_score": 0.40,
        "experience_score": 0.30,
        "projects_score": 0.20,
        "education_score": 0.10
    },
    "data_scientist": {
        "skills_score": 0.35,
        "experience_score": 0.25,
        "projects_score": 0.30,
        "education_score": 0.10
    },
    "research": {
        "skills_score": 0.30,
        "experience_score": 0.20,
        "projects_score": 0.35,
        "education_score": 0.15
    },
    "devops": {
        "skills_score": 0.45,
        "experience_score": 0.35,
        "projects_score": 0.15,
        "education_score": 0.05
    },
    "generic": DEFAULT_WEIGHTS
}

CALIBRATION_RANGES = {
    "skills_score":     {"min": 0.15, "max": 0.85},
    "experience_score": {"min": 0.05, "max": 0.75},
    "education_score":  {"min": 0.0,  "max": 1.0},
    "projects_score":   {"min": 0.05, "max": 0.65}
}

SHORTLIST_THRESHOLD = 60.0


def calibrate_score(raw_score: float, dimension: str) -> float:
    anchors = CALIBRATION_RANGES.get(dimension, {"min": 0.0, "max": 1.0})
    span = anchors["max"] - anchors["min"]
    calibrated = (raw_score - anchors["min"]) / span
    calibrated = max(0.0, min(1.0, calibrated))
    return round(calibrated * 100, 2)


def score_candidate(
    candidate_info: dict,
    match_scores: dict,
    role_type: str = "generic",
    threshold: float = SHORTLIST_THRESHOLD
) -> dict:
    weights = ROLE_WEIGHTS.get(role_type, DEFAULT_WEIGHTS)

    calibrated = {
        dim: calibrate_score(match_scores.get(dim, 0.0), dim)
        for dim in weights
    }

    final_score = round(
        sum(weights[dim] * calibrated[dim] for dim in weights), 2
    )

    is_shortlisted = final_score >= threshold
    decision = "Shortlisted" if is_shortlisted else "Rejected"
    confidence = "High" if abs(final_score - threshold) > 5 else "Low"

    return {
        "name": candidate_info.get("name", "Unknown"),
        "email": candidate_info.get("email", ""),
        "final_score": final_score,
        "decision": decision,
        "confidence": confidence,
        "is_shortlisted": is_shortlisted,
        "dimension_scores": {
            "skills": calibrated["skills_score"],
            "experience": calibrated["experience_score"],
            "education": calibrated["education_score"],
            "projects": calibrated["projects_score"]
        },
        "raw_scores": {
            dim: match_scores.get(dim, 0.0) for dim in weights
        },
        "weights_used": weights,
        "role_type": role_type,
        "threshold_used": threshold,
        "keyword_overlap": match_scores.get("keyword_overlap_score", 0.0),
        "semantic_skills": match_scores.get("semantic_skills_score", 0.0)
    }


def score_multiple_candidates(
    candidates: list,
    match_scores_list: list,
    role_type: str = "generic",
    threshold: float = SHORTLIST_THRESHOLD
) -> list:
    results = []
    for candidate_info, match_scores in zip(candidates, match_scores_list):
        results.append(
            score_candidate(candidate_info, match_scores, role_type, threshold)
        )
    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results