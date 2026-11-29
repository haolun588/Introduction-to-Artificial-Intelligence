import unittest

from tools.package_candidate import package_plan


class PackagePlanTests(unittest.TestCase):
    def test_rehearsal_without_student_id(self):
        name, readme, purpose, student = package_plan("weighted_quarter")
        self.assertEqual(name, "HW3_rehearsal_weighted_quarter")
        self.assertEqual(readme, "docs/Package_README.md")
        self.assertEqual(purpose, "rehearsal; not final submission")
        self.assertIsNone(student)

    def test_final_with_student_id(self):
        name, readme, purpose, student = package_plan("weighted_quarter", "112511120")
        self.assertEqual(name, "HW3_112511120")
        self.assertEqual(readme, "docs/Submission_README.md")
        self.assertEqual(purpose, "final submission")
        self.assertEqual(student, "112511120")

    def test_non_digit_student_id_rejected(self):
        for bad in ("", "11251112a", "../1", "１１２", " 123", "123\n"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                package_plan("weighted_quarter", bad)


if __name__ == "__main__":
    unittest.main()
