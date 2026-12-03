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


def store_env(infinity=True):
    return {"v2": 0, "v3": 0, "v4": 0x7F800000 if infinity else 0, "v5": 0,
            "f": evaluate.f32,
            "mad": lambda a, b, c: evaluate.fma_float(a, b, c),
            "asuint": lambda x: evaluate.bits(x) if isinstance(x, float) else evaluate.u32(x)}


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


class RegisterStoreTest(unittest.TestCase):
    def test_a_float_result_is_refused_at_the_assignment(self):
        with self.assertRaises(lift.Unsupported) as caught:
            evaluate.eval_statement(store_env(), ("v5", "mad(f(v2), f(v3), f(v4))"))
        self.assertEqual(caught.exception.op, "hlsl_float_to_uint")

    def test_an_integer_assignment_is_stored(self):
        env = store_env()
        evaluate.eval_statement(env, ("v5", "asuint(mad(f(v2), f(v3), f(v4))) >> 23u"))
        self.assertEqual(env["v5"], 0xFF)


class FmaMixStoreTest(unittest.TestCase):
    def test_fma_mix_stores_the_bits_of_its_float_result(self):
        sig = {"in": [], "out": [], "rsrc2": 2444, "numthreads": (16, 16, 1)}
        lifter, _ = lift.lift_function(None, "cs", sig, ins=[fma_mix(), endpgm()])
        stmt = [line.strip().rstrip(";") for line in lifter.body if "(mad(" in line][0]
        name, expr = stmt.split(" = ", 1)
        self.assertIn("asuint(mad(", expr)
        env = store_env()
        evaluate.eval_statement(env, (name, expr))
        self.assertIsInstance(env[name], int)
        self.assertEqual(env[name], 0x7F800000)

    def test_fma_mix_without_the_wrap_would_be_refused(self):
        sig = {"in": [], "out": [], "rsrc2": 2444, "numthreads": (16, 16, 1)}
        lifter, _ = lift.lift_function(None, "cs", sig, ins=[fma_mix(), endpgm()])
        stmt = [line.strip().rstrip(";") for line in lifter.body if "(mad(" in line][0]
        name, expr = stmt.split(" = ", 1)
        with self.assertRaises(lift.Unsupported):
            evaluate.eval_statement(store_env(), (name, expr[len("asuint("):-1]))


if __name__ == "__main__":
    unittest.main()
