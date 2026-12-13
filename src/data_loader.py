from pathlib import Path

import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

CAREERS_FILE = DATA_DIR / "careers.csv"
SKILLS_FILE = DATA_DIR / "skills.csv"
ALIASES_FILE = DATA_DIR / "skill_aliases.csv"


# --------------------------------------------------
# REQUIRED DATASET COLUMNS
# --------------------------------------------------

CAREER_COLUMNS = [
    "career_title",
    "description",
    "required_skills",
    "beginner_projects",
    "learning_resources",
]

SKILL_COLUMNS = [
    "skill_id",
    "skill_name",
    "category",
    "description",
]

ALIAS_COLUMNS = [
    "alias",
    "canonical_skill",
]


# --------------------------------------------------
# GENERAL DATA LOADING
# --------------------------------------------------

def read_dataset(file_path: Path) -> pd.DataFrame:
    """
    Read a CSV file and perform basic cleaning.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    try:
        data = pd.read_csv(
            file_path,
            encoding="utf-8",
            keep_default_na=False
        )

    except Exception as error:
        raise ValueError(
            f"Could not read {file_path.name}: {error}"
        ) from error

    # Clean column names.
    data.columns = data.columns.str.strip()

    # Clean whitespace from text values.
    for column in data.columns:
        if data[column].dtype == "object":
            data[column] = data[column].str.strip()

    return data


def check_required_columns(
    data: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str
) -> None:
    """
    Verify that all required columns exist.
    """

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )


# --------------------------------------------------
# CAREER DATA VALIDATION
# --------------------------------------------------

def validate_career_data(data: pd.DataFrame) -> None:
    """
    Validate career records.
    """

    check_required_columns(
        data,
        CAREER_COLUMNS,
        "Career dataset"
    )

    if data.empty:
        raise ValueError(
            "Career dataset contains no records."
        )

    if data["career_title"].eq("").any():
        raise ValueError(
            "Some career records have empty titles."
        )

    titles = data["career_title"].str.lower()

    if titles.duplicated().any():
        raise ValueError(
            "Duplicate career titles found."
        )


# --------------------------------------------------
# SKILL DATA VALIDATION
# --------------------------------------------------

def validate_skill_data(data: pd.DataFrame) -> None:
    """
    Validate the structured skill taxonomy.
    """

    check_required_columns(
        data,
        SKILL_COLUMNS,
        "Skill dataset"
    )

    if data.empty:
        raise ValueError(
            "Skill dataset contains no records."
        )

    for column in ["skill_id", "skill_name", "category"]:
        if data[column].eq("").any():
            raise ValueError(
                f"Skill dataset contains empty values in {column}."
            )

    if data["skill_id"].str.lower().duplicated().any():
        raise ValueError(
            "Duplicate skill IDs found."
        )

    if data["skill_name"].str.lower().duplicated().any():
        raise ValueError(
            "Duplicate skill names found."
        )


# --------------------------------------------------
# SKILL ALIAS VALIDATION
# --------------------------------------------------

def validate_alias_data(
    aliases: pd.DataFrame,
    skills: pd.DataFrame
) -> None:
    """
    Check that aliases are valid and point to
    existing canonical skills.
    """

    check_required_columns(
        aliases,
        ALIAS_COLUMNS,
        "Skill alias dataset"
    )

    if aliases.empty:
        raise ValueError(
            "Skill alias dataset contains no records."
        )

    for column in ALIAS_COLUMNS:
        if aliases[column].eq("").any():
            raise ValueError(
                f"Alias dataset contains empty values in {column}."
            )

    if aliases["alias"].str.lower().duplicated().any():
        raise ValueError(
            "Duplicate skill aliases found."
        )

    valid_skills = {
        name.strip().casefold()
        for name in skills["skill_name"]
    }

    invalid_targets = [
        name
        for name in aliases["canonical_skill"]
        if name.strip().casefold() not in valid_skills
    ]

    if invalid_targets:
        raise ValueError(
            "Aliases refer to skills that do not exist: "
            f"{invalid_targets}"
        )


# --------------------------------------------------
# CAREER DATA LOADER
# --------------------------------------------------

def split_items(value: str) -> list[str]:
    """
    Convert semicolon-separated text into a list.
    """

    if not value:
        return []

    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


def load_careers(
    file_path: Path = CAREERS_FILE
) -> pd.DataFrame:
    """
    Load and prepare career profiles.
    """

    data = read_dataset(file_path)

    validate_career_data(data)

    data["required_skills_list"] = (
        data["required_skills"].apply(split_items)
    )

    data["beginner_projects_list"] = (
        data["beginner_projects"].apply(split_items)
    )

    data["learning_resources_list"] = (
        data["learning_resources"].apply(split_items)
    )

    return data


# --------------------------------------------------
# SKILL DATA LOADER
# --------------------------------------------------

def load_skills(
    file_path: Path = SKILLS_FILE
) -> pd.DataFrame:
    """
    Load and validate the skill taxonomy.
    """

    data = read_dataset(file_path)

    validate_skill_data(data)

    return data


# --------------------------------------------------
# ALIAS DATA LOADER
# --------------------------------------------------

def load_skill_aliases(
    skills: pd.DataFrame,
    file_path: Path = ALIASES_FILE
) -> pd.DataFrame:
    """
    Load aliases and check their canonical targets.
    """

    aliases = read_dataset(file_path)

    validate_alias_data(aliases, skills)

    return aliases


# --------------------------------------------------
# LOAD ALL PROJECT DATA
# --------------------------------------------------

def load_all_data() -> dict:
    """
    Load all SkillMap datasets together.

    Returns a dictionary containing:
    careers, skills, and aliases.
    """

    careers = load_careers()

    skills = load_skills()

    aliases = load_skill_aliases(skills)

    return {
        "careers": careers,
        "skills": skills,
        "aliases": aliases,
    }
