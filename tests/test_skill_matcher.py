import unittest

import pandas as pd

from src.skill_matcher import (
    build_skill_lookup,
    compare_skills,
    normalize_student_skills,
    normalize_text,
)


class TestSkillMatcher(unittest.TestCase):

    def setUp(self):
        self.skills = pd.DataFrame([
            {
                "skill_id": "SK001",
                "skill_name": "Python",
                "category": "Programming",
                "description": "Python programming language",
            },
            {
                "skill_id": "SK002",
                "skill_name": "Machine Learning",
                "category": "AI",
                "description": "Machine learning concepts",
            },
            {
                "skill_id": "SK003",
                "skill_name": "SQL",
                "category": "Database",
                "description": "Querying relational databases",
            },
            {
                "skill_id": "SK004",
                "skill_name": "AI Output Evaluation",
                "category": "AI",
                "description": "Evaluating generative AI outputs",
            },
            {
                "skill_id": "SK005",
                "skill_name": "Data Visualization",
                "category": "Data Analysis",
                "description": "Presenting data visually",
            },
        ])

        self.aliases = pd.DataFrame([
            {
                "alias": "ML",
                "canonical_skill": "Machine Learning",
            },
            {
                "alias": "machine-learning",
                "canonical_skill": "Machine Learning",
            },
            {
                "alias": "evaluation",
                "canonical_skill": "AI Output Evaluation",
            },
            {
                "alias": "visualization",
                "canonical_skill": "Data Visualization",
            },
        ])

        self.skill_lookup = build_skill_lookup(
            self.skills,
            self.aliases,
        )

    def test_normalize_text(self):
        result = normalize_text("Machine-Learning")
        self.assertEqual(result, "machine learning")

    def test_recognizes_canonical_skills(self):
        result = normalize_student_skills(
            ["Python", "SQL"],
            self.skill_lookup,
        )

        self.assertIn("Python", result["recognized"])
        self.assertIn("SQL", result["recognized"])
        self.assertEqual(result["unrecognized"], [])

    def test_recognizes_skill_aliases(self):
        result = normalize_student_skills(
            ["ML"],
            self.skill_lookup,
        )

        self.assertIn(
            "Machine Learning",
            result["recognized"],
        )
        self.assertEqual(result["unrecognized"], [])

    def test_recognizes_new_career_skill_aliases(self):
        result = normalize_student_skills(
            ["evaluation", "visualization"],
            self.skill_lookup,
        )

        self.assertIn(
            "AI Output Evaluation",
            result["recognized"],
        )

        self.assertIn(
            "Data Visualization",
            result["recognized"],
        )

        self.assertEqual(result["unrecognized"], [])

    def test_reports_unrecognized_skills(self):
        result = normalize_student_skills(
            ["Python", "Quantum Gardening"],
            self.skill_lookup,
        )

        self.assertIn("Python", result["recognized"])
        self.assertIn(
            "Quantum Gardening",
            result["unrecognized"],
        )

    def test_compares_student_skills_with_career_requirements(self):
        result = compare_skills(
            student_skills=["Python", "ML"],
            required_skills=[
                "Python",
                "Machine Learning",
                "SQL",
            ],
            skill_lookup=self.skill_lookup,
        )

        self.assertIn("Python", result["matched_skills"])
        self.assertIn(
            "Machine Learning",
            result["matched_skills"],
        )
        self.assertIn("SQL", result["missing_skills"])
        self.assertEqual(result["total_required_skills"], 3)

        self.assertAlmostEqual(
            result["coverage_percentage"],
            66.67,
            places=1,
        )


if __name__ == "__main__":
    unittest.main()
