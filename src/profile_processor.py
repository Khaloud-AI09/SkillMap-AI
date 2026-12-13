"""
Student profile processing for SkillMap AI 2.0.

This module cleans and structures information
submitted through the student profile form.
"""


# --------------------------------------------------
# ALLOWED STUDENT EDUCATION LEVELS
# --------------------------------------------------

EDUCATION_LEVELS = [
    "High school student",
    "Undergraduate student",
    "Postgraduate student",
    "Graduate",
    "Working professional",
]


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(value: str) -> str:
    """
    Remove unnecessary whitespace from text.
    """

    if value is None:
        return ""

    return " ".join(str(value).strip().split())


# --------------------------------------------------
# LIST PROCESSING
# --------------------------------------------------

def split_user_entries(value: str) -> list[str]:
    """
    Convert comma-separated or semicolon-separated
    user input into a clean list.

    Example:
    'Python, SQL; communication'

    becomes:
    ['Python', 'SQL', 'communication']
    """

    if not value:
        return []

    # Accept both commas and semicolons.
    value = str(value).replace(";", ",")

    entries = [
        clean_text(item)
        for item in value.split(",")
    ]

    # Remove empty entries and duplicates.
    cleaned_entries = []
    seen = set()

    for entry in entries:
        normalized = entry.casefold()

        if entry and normalized not in seen:
            cleaned_entries.append(entry)
            seen.add(normalized)

    return cleaned_entries


# --------------------------------------------------
# PROFILE VALIDATION
# --------------------------------------------------

def validate_student_profile(profile: dict) -> None:
    """
    Validate the essential student profile fields.

    Raises ValueError when information is invalid.
    """

    education = profile.get("education", "")

    if education not in EDUCATION_LEVELS:
        raise ValueError(
            "Please select a valid education level."
        )

    interests = profile.get("interests", [])
    current_skills = profile.get("current_skills", [])

    if not interests and not current_skills:
        raise ValueError(
            "Please enter at least one interest "
            "or one current skill."
        )

    if not isinstance(interests, list):
        raise ValueError(
            "Interests must be provided as a list."
        )

    if not isinstance(current_skills, list):
        raise ValueError(
            "Current skills must be provided as a list."
        )


# --------------------------------------------------
# STUDENT PROFILE PROCESSOR
# --------------------------------------------------

def process_student_profile(
    education: str,
    career_goal: str,
    interests: str,
    current_skills: str,
) -> dict:
    """
    Clean, organise and validate student information.

    Returns a structured student profile.
    """

    education = clean_text(education)

    career_goal = clean_text(career_goal)

    interests_list = split_user_entries(interests)

    skills_list = split_user_entries(current_skills)

    # Treat an unspecified career goal as None.
    if career_goal.casefold() in [
        "",
        "not sure yet",
        "none",
    ]:
        career_goal = None

    profile = {
        "education": education,
        "career_goal": career_goal,
        "interests": interests_list,
        "current_skills": skills_list,
    }

    validate_student_profile(profile)

    return profile
