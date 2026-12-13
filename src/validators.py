"""
Validation utilities for SkillMap AI 2.0.

Checks student profiles, career datasets,
recommendation inputs, and scoring configuration.
"""

from src.profile_processor import EDUCATION_LEVELS


# --------------------------------------------------
# STUDENT PROFILE VALIDATION
# --------------------------------------------------

def validate_profile(profile: dict) -> None:
    """
    Validate the structure and contents of a
    processed student profile.
    """

    if not isinstance(profile, dict):
        raise ValueError("Student profile must be a dictionary.")

    required_fields = [
        "education",
        "career_goal",
        "interests",
        "current_skills",
    ]

    missing = [
        field for field in required_fields
        if field not in profile
    ]

    if missing:
        raise ValueError(
            f"Student profile is missing fields: {missing}"
        )

    education = profile["education"]

    if education not in EDUCATION_LEVELS:
        raise ValueError("Invalid education level.")

    if not isinstance(profile["interests"], list):
        raise ValueError("Interests must be a list.")

    if not isinstance(profile["current_skills"], list):
        raise ValueError("Current skills must be a list.")

    if not profile["interests"] and not profile["current_skills"]:
        raise ValueError(
            "Please provide at least one interest or skill."
        )

    for field in ["interests", "current_skills"]:
        for item in profile[field]:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"Invalid empty or non-text entry in {field}."
                )

    goal = profile["career_goal"]

    if goal is not None and (
        not isinstance(goal, str) or not goal.strip()
    ):
        raise ValueError("Career goal must be text or None.")


# --------------------------------------------------
# CAREER DATA VALIDATION
# --------------------------------------------------

def validate_recommendation_data(careers) -> None:
    """
    Check that career data is suitable for
    recommendation processing.
    """

    required_columns = [
        "career_title",
        "description",
        "required_skills_list",
    ]

    if careers is None or careers.empty:
        raise ValueError("No career records are available.")

    missing = [
        column for column in required_columns
        if column not in careers.columns
    ]

    if missing:
        raise ValueError(
            f"Career data is missing columns: {missing}"
        )

    if careers["career_title"].isna().any():
        raise ValueError("Career titles cannot be empty.")

    if careers["career_title"].astype(str).str.strip().eq("").any():
        raise ValueError("Career titles cannot be blank.")

    if careers["career_title"].astype(str).str.casefold().duplicated().any():
        raise ValueError("Duplicate career titles detected.")

    for index, skills in enumerate(
        careers["required_skills_list"]
    ):
        if not isinstance(skills, list):
            raise ValueError(
                f"Career record {index} has invalid required skills."
            )


# --------------------------------------------------
# RECOMMENDATION INPUT VALIDATION
# --------------------------------------------------

def validate_recommendation_inputs(
    student_profile: dict,
    careers,
    skill_lookup: dict,
    top_n: int,
    proficiency_levels: dict | None = None,
) -> None:
    """
    Validate all inputs before recommendations
    are generated.
    """

    validate_profile(student_profile)

    validate_recommendation_data(careers)

    if not isinstance(skill_lookup, dict) or not skill_lookup:
        raise ValueError("Skill lookup is missing or invalid.")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    if proficiency_levels is not None:
        if not isinstance(proficiency_levels, dict):
            raise ValueError(
                "Proficiency levels must be provided as a dictionary."
            )


# --------------------------------------------------
# SCORING CONFIGURATION VALIDATION
# --------------------------------------------------

def validate_scoring_weights(
    interest_weight: float,
    skill_weight: float,
    preference_weight: float,
) -> None:
    """
    Ensure recommendation weights are valid
    and add up to 1.
    """

    weights = [
        interest_weight,
        skill_weight,
        preference_weight,
    ]

    for weight in weights:
        if not isinstance(weight, (int, float)):
            raise ValueError("Scoring weights must be numeric.")

        if not 0 <= weight <= 1:
            raise ValueError(
                "Each scoring weight must be between 0 and 1."
            )

    if abs(sum(weights) - 1.0) > 0.000001:
        raise ValueError(
            "Scoring weights must add up to 1.0."
        )
