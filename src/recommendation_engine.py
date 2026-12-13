"""
Career recommendation engine for SkillMap AI 2.0.

Features:
- TF-IDF interest similarity.
- Proficiency-aware skill coverage.
- Career preference alignment.
- Dynamic recommendation weighting.
- Profile completeness reporting.

Recommendation scores represent profile alignment,
not employment or hiring probability.
"""

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.validators import validate_recommendation_inputs
from src.skill_matcher import compare_skills, normalize_text


# --------------------------------------------------
# BASE SCORING WEIGHTS
# --------------------------------------------------

BASE_WEIGHTS = {
    "interest": 0.40,
    "skills": 0.40,
    "preference": 0.20,
}


# --------------------------------------------------
# DYNAMIC WEIGHTING
# --------------------------------------------------

def calculate_dynamic_weights(
    interests: list[str],
    current_skills: list[str],
    career_goal: str | None,
) -> tuple[dict, float]:
    """
    Redistribute scoring weights proportionally
    across the dimensions supplied by the student.

    Returns:
        applied_weights: normalized scoring weights.
        completeness: percentage of supplied dimensions.

    Three dimensions are measured:
        1. Interests
        2. Current skills
        3. Career preference
    """

    available = {
        "interest": bool(interests),
        "skills": bool(current_skills),
        "preference": bool(
            career_goal and career_goal.strip()
        ),
    }

    completed = sum(available.values())
    completeness = round((completed / 3) * 100, 2)

    available_weight = sum(
        BASE_WEIGHTS[name]
        for name, is_available in available.items()
        if is_available
    )

    if available_weight == 0:
        raise ValueError(
            "At least one profile dimension is required."
        )

    applied_weights = {}

    for name, base_weight in BASE_WEIGHTS.items():
        if available[name]:
            applied_weights[name] = (
                base_weight / available_weight
            )
        else:
            applied_weights[name] = 0.0

    return applied_weights, completeness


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
    """Prepare career information for text matching."""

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
    Calculate cosine similarity between student
    interests and career descriptions.

    Returns scores between 0 and 1.
    """

    if not interests:
        return [0.0] * len(careers)

    student_text = prepare_interest_text(interests)

    if not student_text.strip():
        return [0.0] * len(careers)

    career_texts = [
        prepare_career_text(row)
        for _, row in careers.iterrows()
    ]

    corpus = [student_text] + career_texts

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
    )

    try:
        matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return [0.0] * len(careers)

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
    """
    Match the student's selected career goal
    against the exact normalized career title.
    """

    if not career_goal:
        return 0.0

    return float(
        normalize_text(career_title)
        == normalize_text(career_goal)
    )


# --------------------------------------------------
# EXPLANATIONS
# --------------------------------------------------

def generate_explanation(
    interest_score: float,
    skill_result: dict,
    preference_score: float,
) -> list[str]:
    """Generate understandable recommendation reasons."""

    reasons = []

    if interest_score > 0:
        reasons.append(
            "Your stated interests overlap with "
            "this career's description."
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
            "Skills you could learn next: "
            + ", ".join(missing)
        )

    proficiency_gaps = skill_result["proficiency_gaps"]

    if proficiency_gaps:
        names = [
            item["skill"]
            for item in proficiency_gaps
        ]

        reasons.append(
            "Skills where you could improve proficiency: "
            + ", ".join(names)
        )

    if preference_score > 0:
        reasons.append(
            "This matches the career goal you selected."
        )

    if not reasons:
        reasons.append(
            "This career is suggested for exploration. "
            "Your current profile provides limited matching evidence."
        )

    return reasons


# --------------------------------------------------
# MAIN RECOMMENDATION ENGINE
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

    Dynamic weights are applied only to dimensions
    for which the student has supplied information.

    Each result includes:
        - Career alignment score
        - Profile completeness
        - Applied scoring weights
        - Available scoring dimensions
        - Skill gaps and explanations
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
    student_skills = student_profile.get(
        "current_skills", []
    )
    career_goal = student_profile.get("career_goal")

    proficiency_levels = proficiency_levels or {}

    # Step 1: Determine available dimensions and weights.
    applied_weights, profile_completeness = (
        calculate_dynamic_weights(
            interests=interests,
            current_skills=student_skills,
            career_goal=career_goal,
        )
    )

    # Step 2: Calculate interest similarity.
    interest_scores = calculate_interest_scores(
        interests,
        careers,
    )

    recommendations = []

    # Step 3: Score each career.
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

        # Step 4: Apply dynamically normalized weights.
        final_score = (
            applied_weights["interest"] * interest_score
            + applied_weights["skills"] * skill_score
            + applied_weights["preference"] * preference_score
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

            "profile_completeness": profile_completeness,

            "available_dimensions": [
                name
                for name, weight in applied_weights.items()
                if weight > 0
            ],

            "applied_weights": {
                name: round(weight * 100, 2)
                for name, weight in applied_weights.items()
            },

            "matched_skills": skill_result[
                "matched_skills"
            ],

            "missing_skills": skill_result[
                "missing_skills"
            ],

            "proficiency_gaps": skill_result[
                "proficiency_gaps"
            ],

            "unrecognized_skills": skill_result[
                "unrecognized_student_skills"
            ],

            "explanation": explanation,

            "beginner_projects": career.get(
                "beginner_projects_list", []
            ),

            "learning_resources": career.get(
                "learning_resources_list", []
            ),
        })

    # Step 5: Rank recommendations.
    recommendations.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return recommendations[:top_n]
