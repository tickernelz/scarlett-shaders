import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "gpu"))

import evaluate
import parity_run


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


class DenormModeTest(unittest.TestCase):
    def setUp(self):
        evaluate.set_flush(True)

    def tearDown(self):
        evaluate.set_flush(True)

    def test_switch_changes_operand_and_result_flush(self):
        self.assertEqual(evaluate.f32bits(evaluate.fma_float(f32(0x00000001), 2.0, 0.0)), 0x00000000)
        evaluate.set_flush(False)
        self.assertEqual(evaluate.f32bits(evaluate.fma_float(f32(0x00000001), 2.0, 0.0)), 0x00000002)
        self.assertEqual(evaluate.Interp({"a": f32(0x00000001), "b": 2.0}).run("a * b"), 0x00000002)

    def test_env_inherits_the_mode(self):
        self.assertEqual(evaluate.make_env()["__ftz"], True)
        self.assertEqual(evaluate.f32bits(evaluate.make_env(False)["exp2"](-140.0)), 0x00000200)
        self.assertEqual(evaluate.f32bits(evaluate.make_env(True)["exp2"](-140.0)), 0x00000000)

    def test_saturate_abs_and_log2_flush_their_operand(self):
        env = evaluate.make_env()
        self.assertEqual(env["saturate"](f32(0x00000001)), 0x00000000)
        self.assertEqual(env["abs"](f32(0x80000001)), 0x00000000)
        self.assertEqual(evaluate.f32bits(env["log2"](f32(0x00000001))), 0xFF800000)
        self.assertEqual(env["f16_rne"](f32(0x00000001)), 0x00000000)
        self.assertEqual(env["f16tof32"](0x0001), 0x33800000)

    def test_zero_over_zero_is_nan(self):
        self.assertEqual(evaluate.Interp({"a": 0.0, "b": -0.0}).run("a / b"), 0x7FC00000)
        self.assertEqual(evaluate.Interp({"a": 1.0, "b": 0.0}).run("a / b"), 0x7F800000)
        self.assertEqual(evaluate.Interp({"a": -1.0, "b": 0.0}).run("a / b"), 0xFF800000)

    def test_float_to_integer_follows_the_rdna2_manual(self):
        nan = f32(0x7FC00000)
        self.assertEqual(evaluate.f2i(nan), 0)
        self.assertEqual(evaluate.f2u(nan), 0)
        self.assertEqual(evaluate.f2u(-1.0), 0)
        self.assertEqual(evaluate.f2i(-1.0), 0xFFFFFFFF)
        self.assertEqual(evaluate.f2u(4294967040.0), 0xFFFFFF00)
        self.assertEqual(evaluate.f2u(3.4e38), 0xFFFFFFFF)
        self.assertEqual(evaluate.f2i(3.4e38), 0x7FFFFFFF)
        self.assertEqual(evaluate.f2i(-3.4e38), 0x80000000)
        self.assertEqual(evaluate.f2u(-3.4e38), 0)

    def test_vector_section_discriminates(self):
        import vectors
        rows = vectors.denorm_ops()
        failed = [(name, status) for name, status in rows if not status.startswith("ok")]
        self.assertEqual(failed, [])
        self.assertGreaterEqual(len(rows), 20)


class RecordedModeTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="denorm-mode-")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def write_run(self, mode):
        with open(os.path.join(self.root, "run.json"), "w") as f:
            json.dump({"denorm": mode}, f)

    def test_matching_mode_is_allowed(self):
        self.write_run("flush")
        self.assertEqual(parity_run.mode_guard(self.root, "flush"), ("flush", 0))

    def test_a_different_mode_exits_non_zero(self):
        self.write_run("preserve")
        self.assertEqual(parity_run.mode_guard(self.root, "flush"), ("preserve", 2))

    def test_a_directory_without_a_recorded_mode_is_refused(self):
        self.assertEqual(parity_run.mode_guard(self.root, "preserve"), (None, 2))

    def test_an_unrecorded_directory_needs_the_explicit_flag(self):
        self.assertEqual(parity_run.mode_guard(self.root, "preserve", True), (None, 0))


if __name__ == "__main__":
    unittest.main()
