import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import evaluate


def f32(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]


class F16Round(unittest.TestCase):
    def check(self, bits, want):
        self.assertEqual(evaluate.f16_round(f32(bits)), want, "f32 bits 0x%08X" % bits)

    def test_largest_f16_is_representable(self):
        self.check(0x477FE000, 0x7BFF)

    def test_round_to_nearest_even_at_the_boundary(self):
        self.check(0x477FF000, 0x7BFF)

    def test_overflow_saturates_to_max_finite(self):
        self.check(0x7F7FFFFF, 0x7BFF)
        self.check(0xFF7FFFFF, 0xFBFF)
        self.check(0x4B000000, 0x7BFF)
        self.check(0xCB000000, 0xFBFF)


if __name__ == "__main__":
    unittest.main()
