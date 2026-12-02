import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import evaluate
import lift

V_ADD_V6_V2_V3 = 0x060C0702
V_MUL_V7_V4_V4 = 0x100E0904
V_CMP_NE_VCC_0_V5 = 0x7D8A0A80
V_MOV_V9_ONE = 0x7E1202F2
V_CNDMASK_V8_0_V9 = 0x02101280
EXP_MRT0_V6_V7_V8_V2 = (0xF800180F, 0x02080706)
EXP_MRT0_V5 = (0xF800180F, 0x05050505)
V_MOV_V6_V0 = 0x7E0C0300
V_MOV_V6_V4 = 0x7E0C0304
S_ENDPGM = 0xBF810000
S_BRANCH_FORWARD_4 = 0xBF820004
V_ADD_V7_V8_V2 = 0x060E0508
EXP_MRT0_V7 = (0xF800180F, 0x07070707)
V_MOV_V8_ONE = 0x7E1002F2
S_BRANCH_BACK_6 = 0xBF82FFFA

PERSP_CENTER_POS_XYZ_FRONT_FACE = 0x1702


def program(*words):
    return amdgcn.decode(struct.pack("<%dI" % len(words), *words))


def lift_ps(ins, ena):
    return lift.lift_function(None, "ps", {"in": [], "out": [], "ps_input_ena": ena}, ins=ins)


def mismatches(ins, ena, lanes=8):
    lifter, ins = lift_ps(ins, ena)
    text = lifter.render()
    bad = 0
    for lane in range(lanes):
        isa = evaluate.Isa(ins, lane, 0, ps_ena=ena).run()
        hlsl = evaluate.render_env(text, lane, ps_ena=ena)
        for want, got in zip(isa["mrt0"], hlsl["mrt0"]):
            bad += not evaluate.same_bits(want, evaluate.bits(got) if isinstance(got, float) else got)
    return bad


class LayoutTest(unittest.TestCase):
    def test_corpus_input_enables_place_position_and_front_face(self):
        self.assertEqual(lift.ps_input_vgprs(0x302), {0: "persp_center_0", 1: "persp_center_1", 2: "pos_x_float",
                                                      3: "pos_y_float"})
        self.assertEqual(lift.ps_input_vgprs(0x402)[2], "pos_z_float")
        self.assertEqual(lift.ps_input_vgprs(0x1002)[2], "front_face")
        self.assertEqual(lift.ps_input_vgprs(0x1B02), {0: "persp_center_0", 1: "persp_center_1", 2: "pos_x_float",
                                                       3: "pos_y_float", 4: "pos_w_float", 5: "front_face"})

    def test_pull_model_takes_three_vgprs(self):
        self.assertEqual(lift.ps_input_vgprs(0x10A)[5], "pos_x_float")

    def test_evaluator_layout_agrees_with_the_lifter_for_every_field(self):
        for bit in range(16):
            ena = 0x2 | (1 << bit) | 0x1F00
            vgpr = {k: 0x3F800000 + k for k in range(32)}
            got = evaluate.ps_system_values(1, ena, vgpr)
            at = {name: reg for reg, name in lift.ps_input_vgprs(ena).items()}
            want = tuple(evaluate.f32(0x3F800000 + at[n]) for n in ("pos_x_float", "pos_y_float", "pos_z_float",
                                                                    "pos_w_float"))
            self.assertEqual(got["svpos"], want, hex(ena))


class LiftTest(unittest.TestCase):
    def test_position_and_front_face_inputs_are_equivalent(self):
        ins = program(V_ADD_V6_V2_V3, V_MUL_V7_V4_V4, V_CMP_NE_VCC_0_V5, V_MOV_V9_ONE, V_CNDMASK_V8_0_V9,
                      *EXP_MRT0_V6_V7_V8_V2, S_ENDPGM)
        self.assertEqual(mismatches(ins, PERSP_CENTER_POS_XYZ_FRONT_FACE), 0)
        faces = {evaluate.ps_system_values(lane, PERSP_CENTER_POS_XYZ_FRONT_FACE,
                                           evaluate.lane_regs(lane)[1])["isfront"] for lane in range(8)}
        self.assertEqual(faces, {False, True})

    def test_front_face_value_used_beyond_zero_test_is_caught(self):
        ins = program(*EXP_MRT0_V5, S_ENDPGM)
        self.assertGreater(mismatches(ins, PERSP_CENTER_POS_XYZ_FRONT_FACE), 0)

    def test_unmodelled_inputs_are_refused(self):
        cases = ((V_MOV_V6_V0, 0x302, "ps_input_persp_center_0"), (V_MOV_V6_V4, 0x302, "ps_input_uninitialized"),
                 (V_MOV_V6_V4, 0xB02, "ps_input_pos_w_float"))
        for word, ena, op in cases:
            with self.assertRaises(lift.Unsupported) as e:
                lift_ps(program(word, *EXP_MRT0_V6_V7_V8_V2, S_ENDPGM), ena)
            self.assertEqual(e.exception.op, op)

    def test_loop_reads_a_vgpr_its_later_block_writes(self):
        ins = program(S_BRANCH_FORWARD_4, V_ADD_V7_V8_V2, *EXP_MRT0_V7, S_ENDPGM, V_MOV_V8_ONE, S_BRANCH_BACK_6)
        self.assertEqual(lift_ps(ins, 0x302)[0].mode, "blocks")
        self.assertEqual(mismatches(ins, 0x302), 0)

    def test_loop_read_of_a_vgpr_nothing_writes_is_refused(self):
        ins = program(S_BRANCH_FORWARD_4, V_ADD_V7_V8_V2, *EXP_MRT0_V7, S_ENDPGM, V_MOV_V9_ONE, S_BRANCH_BACK_6)
        lifter, _ = lift_ps(ins, 0x302)
        with self.assertRaises(lift.Unsupported) as e:
            lifter.render()
        self.assertEqual(e.exception.op, "ps_input_uninitialized")

    def test_missing_input_enable_is_refused(self):
        with self.assertRaises(lift.Unsupported) as e:
            lift.lift_function(None, "ps", {}, ins=program(V_ADD_V6_V2_V3, S_ENDPGM))
        self.assertEqual(e.exception.op, "ps_input_ena_missing")


if __name__ == "__main__":
    unittest.main()
