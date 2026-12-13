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
            "proficiency_gaps",
            "unrecognized_skills",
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

    def test_student_without_career_goal(self):
        profile = self.student_profile.copy()
        profile["career_goal"] = None

        results = recommend_careers(
            student_profile=profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        self.assertGreater(len(results), 0)

        for recommendation in results:
            self.assertEqual(
                recommendation["preference_alignment"],
                0.0,
            )

    def test_student_without_current_skills(self):
        profile = self.student_profile.copy()
        profile["current_skills"] = []

        results = recommend_careers(
            student_profile=profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        self.assertGreater(len(results), 0)

        for recommendation in results:
            self.assertEqual(
                recommendation["skill_coverage"],
                0.0,
            )

    def test_student_without_interests(self):
        profile = self.student_profile.copy()
        profile["interests"] = []

        results = recommend_careers(
            student_profile=profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        self.assertGreater(len(results), 0)

        for recommendation in results:
            self.assertEqual(
                recommendation["interest_score"],
                0.0,
            )

    def test_reports_unrecognized_student_skills(self):
        profile = self.student_profile.copy()
        profile["current_skills"] = [
            "Python",
            "Quantum Gardening",
        ]

        results = recommend_careers(
            student_profile=profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        data_analyst = next(
            item for item in results
            if item["career_title"] == "Data Analyst"
        )

        self.assertIn(
            "Quantum Gardening",
            data_analyst["unrecognized_skills"],
        )

    def test_recommendation_scores_are_within_valid_range(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        for recommendation in results:
            self.assertGreaterEqual(recommendation["score"], 0)
            self.assertLessEqual(recommendation["score"], 100)

    def test_recommendations_are_sorted_by_score(self):
        results = recommend_careers(
            student_profile=self.student_profile,
            careers=self.careers,
            skill_lookup=self.skill_lookup,
        )

        scores = [
            item["score"]
            for item in results
        ]

        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
