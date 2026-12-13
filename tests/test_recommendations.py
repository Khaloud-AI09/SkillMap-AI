import unittest

import pandas as pd

from src.recommendation_engine import recommend_careers
from src.skill_matcher import build_skill_lookup


class TestCareerRecommendations(unittest.TestCase):

    def setUp(self):
        self.skills = pd.DataFrame([
            {
                "skill_id": "SK001",
                "skill_name": "Python",
                "category": "Programming",
                "description": "Python programming",
            },
            {
                "skill_id": "SK002",
                "skill_name": "SQL",
                "category": "Database",
                "description": "Database querying",
            },
            {
                "skill_id": "SK003",
                "skill_name": "Machine Learning",
                "category": "AI",
                "description": "Machine learning concepts",
            },
        ])

        self.aliases = pd.DataFrame(
            columns=["alias", "canonical_skill"]
        )

        self.skill_lookup = build_skill_lookup(
            self.skills,
            self.aliases,
        )

        self.careers = pd.DataFrame([
            {
                "career_title": "Data Analyst",
                "description": "Analyze data and create reports using Python and SQL.",
                "required_skills_list": ["Python", "SQL"],
                "beginner_projects": ["Build a simple data dashboard"],
                "learning_resources": ["Python beginner course"],
            },
            {
                "career_title": "Machine Learning Engineer",
                "description": "Build machine learning models using Python.",
                "required_skills_list": ["Python", "Machine Learning"],
                "beginner_projects": ["Build a basic prediction model"],
                "learning_resources": ["Machine learning introduction"],
            },
        ])

        self.student_profile = {
            "education": "Undergraduate student",
            "career_goal": "Data Analyst",
            "interests": ["data analysis", "working with data"],
            "current_skills": ["Python"],
        }

    def test_returns_recommendation_list(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)

    def test_respects_top_n_limit(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
            top_n=1,
        )

        self.assertEqual(len(results), 1)

    def test_recommendations_contain_expected_fields(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        expected_fields = {
            "career_title",
            "description",
            "score",
            "interest_score",
            "skill_coverage",
            "preference_alignment",
            "matched_skills",
            "missing_skills",
            "explanation",
            "beginner_projects",
            "learning_resources",
        }

        for recommendation in results:
            self.assertTrue(
                expected_fields.issubset(recommendation.keys())
            )

    def test_career_goal_can_influence_preference_alignment(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        data_analyst = next(
            item for item in results
            if item["career_title"] == "Data Analyst"
        )

        self.assertGreater(
            data_analyst["preference_alignment"],
            0,
        )

    def test_skill_coverage_is_calculated(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        data_analyst = next(
            item for item in results
            if item["career_title"] == "Data Analyst"
        )

        self.assertIn("Python", data_analyst["matched_skills"])
        self.assertIn("SQL", data_analyst["missing_skills"])
        self.assertEqual(data_analyst["skill_coverage"], 50.0)


if __name__ == "__main__":
    unittest.main()
