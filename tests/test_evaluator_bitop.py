import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import evaluate
import lift


def ins(offset, fmt, name, opcode, size, fields):
    return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)


def fma_mix(vdst=5, srcs=(2, 3, 4)):
    return ins(0, "vop3p", "v_fma_mix_f32", 0x20, 8,
               {"op": 0x20, "vdst": vdst, "clamp": False, "omod": 0, "neg": (0, 0, 0), "abs": (0, 0, 0),
                "op_sel": (0, 0, 0, 0), "hi": (False, False, False),
                "src0": amdgcn.Operand("vgpr", srcs[0]), "src1": amdgcn.Operand("vgpr", srcs[1]),
                "src2": amdgcn.Operand("vgpr", srcs[2])})


def endpgm():
    return ins(8, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})


class BitOperandTest(unittest.TestCase):
    def test_float_operand_is_refused_by_every_raw_bit_operator(self):
        for op in ("&", "|", "^", "<<", ">>"):
            with self.assertRaises(lift.Unsupported) as caught:
                evaluate.Interp({"a": math.inf, "b": 1}).run("a %s b" % op)
            self.assertEqual(caught.exception.op, "hlsl_bitop_float")
            with self.assertRaises(lift.Unsupported):
                evaluate.Interp({"a": 1, "b": -math.inf}).run("a %s b" % op)

    def test_float_operand_is_refused_by_not(self):
        with self.assertRaises(lift.Unsupported) as caught:
            evaluate.Interp({"a": -math.inf}).run("~a")
        self.assertEqual(caught.exception.op, "hlsl_bitop_float")

    def test_integer_operands_keep_their_values(self):
        self.assertEqual(evaluate.Interp({"a": 0xF0F0, "b": 0x0FF0}).run("a & b"), 0x00F0)
        self.assertEqual(evaluate.Interp({"a": 0xF0F0, "b": 0x0FF0}).run("a | b"), 0xFFF0)
        self.assertEqual(evaluate.Interp({"a": 0xF0F0, "b": 0x0FF0}).run("a ^ b"), 0xFF00)
        self.assertEqual(evaluate.Interp({"a": 1}).run("~a"), 0xFFFFFFFE)
        self.assertEqual(evaluate.Interp({"a": 0x10, "b": 2}).run("a << b"), 0x40)

    def test_infinity_bits_come_from_the_bit_helper_not_a_cast(self):
        self.assertEqual(evaluate.u32(math.inf), 0x7F800000)
        self.assertEqual(evaluate.u32(-math.inf), 0xFF800000)
        self.assertEqual(evaluate.Interp({"a": 0x7F800000}).run("(float)a"), 2139095040.0)


class FmaMixStoreTest(unittest.TestCase):
    def test_fma_mix_writes_raw_bits_of_the_float_result(self):
        sig = {"in": [], "out": [], "rsrc2": 2444, "numthreads": (16, 16, 1)}
        lifter, _ = lift.lift_function(None, "cs", sig, ins=[fma_mix(), endpgm()])
        body = [line for line in lifter.body if "(mad(" in line]
        self.assertEqual(len(body), 1)
        self.assertIn("asuint(mad(", body[0])


if __name__ == "__main__":
    unittest.main()
