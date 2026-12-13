"""
Career recommendation engine for SkillMap AI 2.0.

Combines:
- Interest similarity using TF-IDF.
- Proficiency-aware skill coverage.
- Explicit career preference alignment.
- Dynamic scoring weights based on profile information.

Scores represent profile alignment, not hiring probability.
"""

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.skill_matcher import compare_skills, normalize_text
from src.validators import validate_recommendation_inputs


# Original product-design weights.
BASE_WEIGHTS = {
    "interest": 0.40,
    "skill": 0.40,
    "preference": 0.20,
}


# --------------------------------------------------
# DYNAMIC SCORING AND PROFILE COMPLETENESS
# --------------------------------------------------

def calculate_profile_scoring(
    interests: list[str],
    current_skills: list[str],
    career_goal: str | None,
) -> dict:
    """
    Calculate available scoring dimensions, normalized
    weights, and profile completeness.

    Completeness is based on the original product weights:
    interests = 40%, skills = 40%, career preference = 20%.

    Missing dimensions are excluded from scoring.
    Their weight is redistributed proportionally among
    the dimensions the student has supplied.
    """

    available = {
        "interest": bool(interests),
        "skill": bool(current_skills),
        "preference": bool(career_goal),
    }

    available_weight = sum(
        BASE_WEIGHTS[name]
        for name, is_available in available.items()
        if is_available
    )

    if available_weight == 0:
        raise ValueError(
            "At least one scoring dimension must be available."
        )

    normalized_weights = {
        name: (
            BASE_WEIGHTS[name] / available_weight
            if available[name]
            else 0.0
        )
        for name in BASE_WEIGHTS
    }

    available_dimensions = [
        name for name, is_available in available.items()
        if is_available
    ]

    return {
        "weights": normalized_weights,
        "profile_completeness": round(
            available_weight * 100, 2
        ),
        "available_dimensions": available_dimensions,
    }


# --------------------------------------------------
# TEXT PREPARATION
# --------------------------------------------------

def prepare_interest_text(interests: list[str]) -> str:
    """Convert student interests into normalized text."""

    return " ".join(
        normalize_text(item)
        for item in interests
        if normalize_text(item)
    )


def prepare_career_text(career: pd.Series) -> str:
    """Prepare a career description for text matching."""

    return " ".join([
        str(career.get("career_title", "")),
        str(career.get("description", "")),
        str(career.get("required_skills", "")),
    ])


# --------------------------------------------------
# INTEREST SIMILARITY
# --------------------------------------------------

def calculate_interest_scores(
    interests: list[str],
    careers: pd.DataFrame,
) -> list[float]:
    """
    Calculate TF-IDF cosine similarity between student
    interests and career descriptions.

    Returns values between 0 and 1.
    """

    if not interests:
        return [0.0] * len(careers)

    student_text = prepare_interest_text(interests)

    career_texts = [
        prepare_career_text(row)
        for _, row in careers.iterrows()
    ]

    corpus = [student_text] + career_texts

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
    )

    matrix = vectorizer.fit_transform(corpus)

    similarities = cosine_similarity(
        matrix[0:1],
        matrix[1:],
    )[0]

    return similarities.tolist()


# --------------------------------------------------
# CAREER PREFERENCE ALIGNMENT
# --------------------------------------------------

def calculate_preference_score(
    career_title: str,
    career_goal: str | None,
) -> float:
    """Return 1 for an exact normalized career-title match."""

    if not career_goal:
        return 0.0

    return float(
        normalize_text(career_title)
        == normalize_text(career_goal)
    )


# --------------------------------------------------
# EXPLAINABLE RECOMMENDATIONS
# --------------------------------------------------

def generate_explanation(
    interest_score: float,
    skill_result: dict,
    preference_score: float,
) -> list[str]:
    """Generate transparent, rule-based explanations."""

    reasons = []

    if interest_score > 0:
        reasons.append(
            "Some of your stated interests overlap "
            "with this career's description."
        )

    matched = skill_result["matched_skills"]

    if matched:
        reasons.append(
            "Relevant skills you already meet: "
            + ", ".join(matched)
        )

    missing = skill_result["missing_skills"]

    if missing:
        reasons.append(
            "Skills you could explore next: "
            + ", ".join(missing)
        )

    if skill_result["proficiency_gaps"]:
        names = [
            item["skill"]
            for item in skill_result["proficiency_gaps"]
        ]
        reasons.append(
            "You may want to strengthen your proficiency in: "
            + ", ".join(names)
        )

    if preference_score:
        reasons.append(
            "You explicitly selected this career as your goal."
        )

    if not reasons:
        reasons.append(
            "This career is included for exploration; "
            "your current profile has limited matching evidence."
        )

    return reasons


# --------------------------------------------------
# MAIN RECOMMENDATION FUNCTION
# --------------------------------------------------

def recommend_careers(
    student_profile: dict,
    careers: pd.DataFrame,
    skill_lookup: dict,
    top_n: int = 5,
    proficiency_levels: dict | None = None,
    required_proficiency: str = "beginner",
) -> list[dict]:
    """
    Generate ranked career recommendations.

    Dynamic scoring excludes missing profile dimensions
    and redistributes their weights across available ones.

    Profile completeness remains based on the original
    40/40/20 weights.
    """

    validate_recommendation_inputs(
        student_profile=student_profile,
        careers=careers,
        skill_lookup=skill_lookup,
        top_n=top_n,
        proficiency_levels=proficiency_levels,
    )

    if careers.empty:
        return []

    interests = student_profile.get("interests", [])
    student_skills = student_profile.get("current_skills", [])
    career_goal = student_profile.get("career_goal")

    proficiency_levels = proficiency_levels or {}

    scoring_info = calculate_profile_scoring(
        interests=interests,
        current_skills=student_skills,
        career_goal=career_goal,
    )

    weights = scoring_info["weights"]

    interest_scores = calculate_interest_scores(
        interests,
        careers,
    )

    recommendations = []

    for index, (_, career) in enumerate(careers.iterrows()):

        required_skills = career.get(
            "required_skills_list",
            [],
        )

        if not isinstance(required_skills, list):
            required_skills = []

        skill_result = compare_skills(
            student_skills=student_skills,
            required_skills=required_skills,
            skill_lookup=skill_lookup,
            proficiency_levels=proficiency_levels,
            required_proficiency=required_proficiency,
        )

        interest_score = float(interest_scores[index])

        skill_score = (
            skill_result["coverage_percentage"] / 100
        )

        preference_score = calculate_preference_score(
            career.get("career_title", ""),
            career_goal,
        )

        # Only available dimensions contribute to the score.
        final_score = (
            weights["interest"] * interest_score
            + weights["skill"] * skill_score
            + weights["preference"] * preference_score
        )

        explanation = generate_explanation(
            interest_score,
            skill_result,
            preference_score,
        )

        recommendations.append({
            "career_title": career["career_title"],
            "description": career["description"],

            "score": round(final_score * 100, 2),

            "interest_score": round(
                interest_score * 100, 2
            ),
            "skill_coverage": round(
                skill_score * 100, 2
            ),
            "preference_alignment": round(
                preference_score * 100, 2
            ),

            "profile_completeness": (
                scoring_info["profile_completeness"]
            ),
            "available_dimensions": (
                scoring_info["available_dimensions"]
            ),
            "scoring_weights": weights.copy(),

            "matched_skills": skill_result["matched_skills"],
            "missing_skills": skill_result["missing_skills"],
            "proficiency_gaps": skill_result["proficiency_gaps"],
            "unrecognized_skills": (
                skill_result["unrecognized_student_skills"]
            ),

            "explanation": explanation,

            "beginner_projects": career.get(
                "beginner_projects_list", []
            ),
            "learning_resources": career.get(
                "learning_resources_list", []
            ),
        })

    recommendations.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return recommendations[:top_n]
