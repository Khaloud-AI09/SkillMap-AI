import unittest

import pandas as pd

from src.validators import (
    validate_profile,
    validate_recommendation_data,
    validate_recommendation_inputs,
    validate_scoring_weights,
)


class TestValidators(unittest.TestCase):

    def setUp(self):
        self.profile = {
            "education": "Undergraduate student",
            "career_goal": "Data Analyst",
            "interests": ["Data analysis", "Research"],
            "current_skills": ["Python", "SQL"],
        }

        self.careers = pd.DataFrame([
            {
                "career_title": "Data Analyst",
                "description": "Analyze and interpret data.",
                "required_skills_list": ["Python", "SQL"],
            },
            {
                "career_title": "AI Developer",
                "description": "Build AI applications.",
                "required_skills_list": ["Python"],
            },
        ])

        self.skill_lookup = {
            "python": "Python",
            "sql": "SQL",
        }

    def test_accepts_valid_student_profile(self):
        validate_profile(self.profile)

    def test_rejects_invalid_education_level(self):
        invalid_profile = self.profile.copy()
        invalid_profile["education"] = "Unknown level"

        with self.assertRaises(ValueError):
            validate_profile(invalid_profile)

    def test_rejects_profile_without_interests_and_skills(self):
        invalid_profile = self.profile.copy()
        invalid_profile["interests"] = []
        invalid_profile["current_skills"] = []

        with self.assertRaises(ValueError):
            validate_profile(invalid_profile)

    def test_accepts_valid_career_data(self):
        validate_recommendation_data(self.careers)

    def test_rejects_empty_career_dataset(self):
        empty_careers = pd.DataFrame()

        with self.assertRaises(ValueError):
            validate_recommendation_data(empty_careers)

    def test_rejects_duplicate_career_titles(self):
        duplicate_careers = pd.concat(
            [self.careers, self.careers.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            validate_recommendation_data(duplicate_careers)

    def test_accepts_valid_recommendation_inputs(self):
        validate_recommendation_inputs(
            student_profile=self.profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
            top_n=2,
        )

    def test_rejects_invalid_top_n(self):
        with self.assertRaises(ValueError):
            validate_recommendation_inputs(
                student_profile=self.profile,
                careers=self.careers,
                skill_lookup=self.skill_lookup,
                top_n=0,
            )

    def test_accepts_valid_scoring_weights(self):
        validate_scoring_weights(
            interest_weight=0.4,
            skill_weight=0.4,
            preference_weight=0.2,
        )

    def test_rejects_weights_that_do_not_sum_to_one(self):
        with self.assertRaises(ValueError):
            validate_scoring_weights(
                interest_weight=0.5,
                skill_weight=0.4,
                preference_weight=0.4,
            )


if __name__ == "__main__":
    unittest.main()
