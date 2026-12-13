import unittest

from src.data_loader import load_all_data, split_items
from src.skill_matcher import (
    build_skill_lookup,
    normalize_student_skills,
)


class TestDatasetIntegrity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = load_all_data()

        cls.careers = cls.data["careers"]
        cls.skills = cls.data["skills"]
        cls.aliases = cls.data["aliases"]

        cls.skill_lookup = build_skill_lookup(
            cls.skills,
            cls.aliases,
        )

    def test_career_dataset_is_not_empty(self):
        self.assertGreater(
            len(self.careers),
            0,
            "Career dataset must contain at least one career.",
        )

    def test_all_career_titles_are_unique(self):
        titles = self.careers["career_title"].tolist()

        self.assertEqual(
            len(titles),
            len(set(titles)),
            "Duplicate career titles were found.",
        )

    def test_all_careers_have_required_skills(self):
        for _, career in self.careers.iterrows():
            required_skills = split_items(
                career["required_skills"]
            )

            self.assertGreater(
                len(required_skills),
                0,
                f"{career['career_title']} has no required skills.",
            )

    def test_all_career_skills_exist_in_taxonomy(self):
        problems = []

        for _, career in self.careers.iterrows():
            required_skills = split_items(
                career["required_skills"]
            )

            result = normalize_student_skills(
                required_skills,
                self.skill_lookup,
            )

            if result["unrecognized"]:
                problems.append(
                    f"{career['career_title']}: "
                    f"{result['unrecognized']}"
                )

        self.assertEqual(
            problems,
            [],
            "Some career requirements are missing from "
            "the skill taxonomy:\n" + "\n".join(problems),
        )

    def test_skill_taxonomy_is_not_empty(self):
        self.assertGreater(
            len(self.skills),
            0,
            "Skill taxonomy must contain at least one skill.",
        )


if __name__ == "__main__":
    unittest.main()
