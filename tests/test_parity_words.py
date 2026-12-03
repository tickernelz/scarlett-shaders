import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gpu"))
sys.path.insert(0, os.path.dirname(HERE))

import parity_run


class UlpDistanceTest(unittest.TestCase):
    def test_identical_and_nan_pairs(self):
        self.assertEqual(parity_run.ulp_distance(0x3F800000, 0x3F800000), 0)
        self.assertEqual(parity_run.ulp_distance(0x7FC00000, 0xFFC00001), 0)
        self.assertEqual(parity_run.ulp_distance(0x00000000, 0x80000000), 1)

    def test_one_step(self):
        self.assertEqual(parity_run.ulp_distance(0x3F800000, 0x3F800001), 1)
        self.assertEqual(parity_run.ulp_distance(0xBF800001, 0xBF800000), 1)
        self.assertEqual(parity_run.ulp_distance(0x7F7FFFFF, 0x7F800000), 1)
        self.assertEqual(parity_run.ulp_distance(0xFF800000, 0xFF7FFFFF), 1)

    def test_across_sign_and_non_finite(self):
        self.assertGreater(parity_run.ulp_distance(0x3F800000, 0xBF800000), 1)
        self.assertEqual(parity_run.ulp_distance(0x7F800000, 0xFF800000), 0xFF000001)
        self.assertEqual(parity_run.ulp_distance(0x3F800000, 0x7FC00000), 0xFFFFFFFF)


class NudgeWordTest(unittest.TestCase):
    def test_finite_moves_by_steps(self):
        self.assertEqual(parity_run.nudge_word(0x3F800000, 1), 0x3F800001)
        self.assertEqual(parity_run.nudge_word(0x3F800000, 2), 0x3F800002)
        self.assertEqual(parity_run.nudge_word(0xBF800000, 1), 0xBF800001)
        self.assertEqual(parity_run.nudge_word(0x00000000, 1), 0x00000001)

    def test_never_moves_into_a_nan(self):
        self.assertEqual(parity_run.nudge_word(0x7F7FFFFF, 1), 0x7F800000)
        self.assertEqual(parity_run.nudge_word(0x7F7FFFFF, 2), 0x7F7FFFFF)
        self.assertEqual(parity_run.nudge_word(0xFF7FFFFF, 2), 0xFF7FFFFF)

    def test_non_finite_is_kept(self):
        self.assertEqual(parity_run.nudge_word(0x7F800000, 1), 0x7F800000)
        self.assertEqual(parity_run.nudge_word(0xFF800000, 1), 0xFF800000)
        self.assertEqual(parity_run.nudge_word(0x7FC00000, 1), 0x7FC00000)


if __name__ == "__main__":
    unittest.main()
