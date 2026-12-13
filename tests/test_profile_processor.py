import unittest

from src.profile_processor import (
    process_student_profile,
    split_user_entries,
)


class TestProfileProcessor(unittest.TestCase):

    def test_splits_comma_separated_entries(self):
        result = split_user_entries(
            "Python, SQL, Excel"
        )

        self.assertEqual(
            result,
            ["Python", "SQL", "Excel"],
        )

    def test_splits_semicolon_separated_entries(self):
        result = split_user_entries(
            "Python; SQL; Excel"
        )

        self.assertEqual(
            result,
            ["Python", "SQL", "Excel"],
        )

    def test_removes_duplicate_entries(self):
        result = split_user_entries(
            "Python, SQL, python, Excel, SQL"
        )

        self.assertEqual(
            result,
            ["Python", "SQL", "Excel"],
        )

    def test_removes_extra_whitespace(self):
        result = split_user_entries(
            "  Python  ,  SQL  "
        )

        self.assertEqual(
            result,
            ["Python", "SQL"],
        )

    def test_processes_complete_student_profile(self):
        result = process_student_profile(
            education="Undergraduate student",
            career_goal="Data Analyst",
            interests="Data analysis, Research, Problem solving",
            current_skills="Python, SQL, Excel",
        )

        self.assertEqual(
            result["education"],
            "Undergraduate student",
        )

        self.assertEqual(
            result["career_goal"],
            "Data Analyst",
        )

        self.assertEqual(
            result["interests"],
            ["Data analysis", "Research", "Problem solving"],
        )

        self.assertEqual(
            result["current_skills"],
            ["Python", "SQL", "Excel"],
        )

    def test_handles_optional_career_goal(self):
        result = process_student_profile(
            education="Undergraduate student",
            career_goal="Not sure yet",
            interests="Technology, Research",
            current_skills="Python",
        )

        self.assertIsNone(result["career_goal"])


if __name__ == "__main__":
    unittest.main()
