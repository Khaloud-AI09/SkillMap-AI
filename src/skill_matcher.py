"""
Skill matching and proficiency analysis.

This module:
1. Normalizes skill names.
2. Resolves aliases.
3. Recognizes student skills.
4. Compares student skills with career requirements.
5. Calculates proficiency-aware skill gaps.
"""

import re
import pandas as pd


VALID_PROFICIENCY_LEVELS = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
}


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(value: str) -> str:
    """
    Normalize text for consistent comparisons.
    """

    if value is None:
        return ""

    value = str(value).casefold().strip()

    value = re.sub(r"[-_/]", " ", value)

    value = re.sub(r"[^a-z0-9+#. ]", "", value)

    value = re.sub(r"\s+", " ", value)

    return value.strip()


# --------------------------------------------------
# BUILD SKILL LOOKUP
# --------------------------------------------------

def build_skill_lookup(
    skills: pd.DataFrame,
    aliases: pd.DataFrame
) -> dict:
    """
    Build a dictionary mapping canonical and
    alternative skill names to canonical names.
    """

    lookup = {}

    for skill in skills["skill_name"]:
        normalized = normalize_text(skill)
        lookup[normalized] = skill

    for _, row in aliases.iterrows():
        alias = normalize_text(row["alias"])
        canonical = row["canonical_skill"]

        canonical_normalized = normalize_text(canonical)

        if canonical_normalized not in lookup:
            raise ValueError(
                f"Unknown canonical skill: {canonical}"
            )

        lookup[alias] = lookup[canonical_normalized]

    return lookup


# --------------------------------------------------
# NORMALIZE STUDENT SKILLS
# --------------------------------------------------

def normalize_student_skills(
    student_skills: list[str],
    skill_lookup: dict
) -> dict:
    """
    Resolve student-entered skills into canonical names.

    Returns recognized and unrecognized skills.
    """

    recognized = []
    unrecognized = []

    seen = set()

    for skill in student_skills:

        normalized = normalize_text(skill)

        if not normalized:
            continue

        canonical = skill_lookup.get(normalized)

        if canonical:
            if canonical not in seen:
                recognized.append(canonical)
                seen.add(canonical)
        else:
            unrecognized.append(skill)

    return {
        "recognized": recognized,
        "unrecognized": unrecognized,
    }


# --------------------------------------------------
# NORMALIZE PROFICIENCY
# --------------------------------------------------

def normalize_proficiency(value: str) -> str:
    """
    Validate and normalize proficiency labels.
    """

    normalized = str(value).strip().casefold()

    if normalized not in VALID_PROFICIENCY_LEVELS:
        raise ValueError(
            f"Invalid proficiency level: {value}"
        )

    return normalized


# --------------------------------------------------
# COMPARE STUDENT SKILLS WITH CAREER REQUIREMENTS
# --------------------------------------------------

def compare_skills(
    student_skills: list[str],
    required_skills: list[str],
    skill_lookup: dict,
    proficiency_levels: dict | None = None,
    required_proficiency: str = "beginner",
) -> dict:
    """
    Compare recognized student skills against
    the skills required by a career.

    Proficiency levels are optional. When omitted,
    recognized skills are treated as beginner-level
    knowledge for this comparison.
    """

    proficiency_levels = proficiency_levels or {}

    required_level = normalize_proficiency(
        required_proficiency
    )

    normalized_student = normalize_student_skills(
        student_skills,
        skill_lookup
    )

    student_proficiency = {}

    for skill, level in proficiency_levels.items():

        normalized_skill = normalize_text(skill)

        canonical = skill_lookup.get(normalized_skill)

        if canonical:
            student_proficiency[canonical] = (
                normalize_proficiency(level)
            )

    recognized_skills = set(
        normalized_student["recognized"]
    )

    normalized_required = []
    seen_required = set()

    for skill in required_skills:

        canonical = skill_lookup.get(
            normalize_text(skill)
        )

        if canonical and canonical not in seen_required:
            normalized_required.append(canonical)
            seen_required.add(canonical)

    matched = []
    gaps = []
    proficiency_gaps = []

    for skill in normalized_required:

        if skill not in recognized_skills:
            gaps.append(skill)
            continue

        level = student_proficiency.get(
            skill,
            "beginner"
        )

        if (
            VALID_PROFICIENCY_LEVELS[level]
            < VALID_PROFICIENCY_LEVELS[required_level]
        ):
            proficiency_gaps.append({
                "skill": skill,
                "current_level": level,
                "required_level": required_level,
            })
        else:
            matched.append(skill)

    total_required = len(normalized_required)

    coverage = (
        round(len(matched) / total_required * 100, 2)
        if total_required
        else 0.0
    )

    return {
        "matched_skills": matched,
        "missing_skills": gaps,
        "proficiency_gaps": proficiency_gaps,
        "unrecognized_student_skills": (
            normalized_student["unrecognized"]
        ),
        "total_required_skills": total_required,
        "coverage_percentage": coverage,
    }
