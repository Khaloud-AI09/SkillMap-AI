"""
Career recommendation engine for SkillMap AI 2.0.

Combines:
- Interest similarity using TF-IDF.
- Proficiency-aware skill coverage.
- Explicit career preference alignment.

Returns explainable career recommendations.
"""
from src.validators import validate_recommendation_inputs
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.skill_matcher import (
    compare_skills,
    normalize_text,
)


# --------------------------------------------------
# INITIAL RECOMMENDATION WEIGHTS
# --------------------------------------------------

INTEREST_WEIGHT = 0.40
SKILL_WEIGHT = 0.40
PREFERENCE_WEIGHT = 0.20


# --------------------------------------------------
# TEXT PREPARATION
# --------------------------------------------------

def prepare_interest_text(
    interests: list[str]
) -> str:
    """
    Convert student interests into text for
    TF-IDF similarity calculations.
    """

    return " ".join(
        normalize_text(item)
        for item in interests
        if normalize_text(item)
    )


def prepare_career_text(
    career: pd.Series
) -> str:
    """
    Prepare a career description for matching.
    """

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
    Calculate cosine similarity between
    student interests and career descriptions.

    Returns scores between 0 and 1.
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
    """
    Award a preference score only for an
    exact normalized career-title match.

    We avoid substring matching because it can
    produce accidental preference matches.
    """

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
    """
    Generate transparent, rule-based explanations.
    """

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

    Input:
        student_profile:
            Structured student profile.

        careers:
            Validated career dataset.

        skill_lookup:
            Canonical skill and alias lookup.

        top_n:
            Number of recommendations.

        proficiency_levels:
            Optional mapping of skill to student proficiency.

        required_proficiency:
            Minimum proficiency used for skill coverage.

    Output:
        Ranked list of career recommendation dictionaries.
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

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    interests = student_profile.get("interests", [])

    student_skills = student_profile.get(
        "current_skills", []
    )

    career_goal = student_profile.get("career_goal")

    proficiency_levels = proficiency_levels or {}

    # Calculate interest similarity for all careers.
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

        # Compare student skills against career requirements.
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

        # Combine the three initial scoring dimensions.
        final_score = (
            INTEREST_WEIGHT * interest_score
            + SKILL_WEIGHT * skill_score
            + PREFERENCE_WEIGHT * preference_score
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

    # Highest alignment scores appear first.
    recommendations.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return recommendations[:top_n]
