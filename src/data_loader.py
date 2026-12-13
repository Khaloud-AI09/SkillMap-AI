from pathlib import Path

import pandas as pd


# Find the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Location of the career dataset.
CAREERS_FILE = PROJECT_ROOT / "data" / "careers.csv"


# Columns that must exist in the career dataset.
REQUIRED_COLUMNS = [
    "career_title",
    "description",
    "required_skills",
    "beginner_projects",
    "learning_resources",
]


def split_items(value: str) -> list[str]:
    """
    Convert semicolon-separated text into a clean list.

    Example:
    "Python; SQL; Statistics"
    becomes
    ["Python", "SQL", "Statistics"]
    """
    if not value:
        return []

    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


def validate_career_data(data: pd.DataFrame) -> None:
    """
    Check whether the career dataset has the expected structure.
    Raises a clear error if essential data is missing.
    """

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Career dataset is missing columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("The career dataset contains no records.")

    if data["career_title"].str.strip().eq("").any():
        raise ValueError("Some career records have an empty title.")

    duplicate_titles = data[
        data["career_title"].str.strip().str.lower().duplicated()
    ]["career_title"].tolist()

    if duplicate_titles:
        raise ValueError(
            f"Duplicate career titles found: {duplicate_titles}"
        )


def load_careers(
    file_path: Path = CAREERS_FILE
) -> pd.DataFrame:
    """
    Load, validate, and prepare career profiles.

    Returns a DataFrame containing the original career
    information and additional list-based columns.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Career dataset not found: {file_path}"
        )

    try:
        data = pd.read_csv(
            file_path,
            encoding="utf-8",
            keep_default_na=False
        )
    except Exception as error:
        raise ValueError(
            f"Could not read the career dataset: {error}"
        ) from error

    # Clean whitespace from column names and text values.
    data.columns = data.columns.str.strip()

    for column in data.columns:
        if data[column].dtype == "object":
            data[column] = data[column].str.strip()

    # Validate the original dataset.
    validate_career_data(data)

    # Prepare semicolon-separated fields as Python lists.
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
