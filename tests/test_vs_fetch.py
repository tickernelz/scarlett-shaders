import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import evaluate
import lift

S_SWAPPC_S4_S4 = 0xBE842104
V_ADD_V6_V4_V8 = 0x060C1104
V_MOV_V7_V3 = 0x7E0E0303
EXP_POS0_V6_V5_V9_V7 = (0xF80008CF, 0x07090506)
S_ENDPGM = 0xBF810000
V_MOV_V6_S4 = 0x7E0C0204
V_MOV_V6_V1 = 0x7E0C0301
V_MOV_V6_V12 = 0x7E0C030C
S_MOV_S4_0 = 0xBE840380


def element(semantic, register, mask, rw, system=0, kind="float4"):
    return {"semantic": semantic, "index": 0, "system": system, "type": kind, "register": register, "mask": mask, "rw": rw}


SIG = {"in": [element("POSITION", 0, 7, 3), element("NORMAL", 1, 7, 0), element("TEXCOORD", 2, 3, 3),
              element("SV_InstanceID", 3, 1, 1, system=8, kind="uint")],
       "out": [element("SV_Position", 0, 15, 0, system=1)]}


def program(*words):
    return amdgcn.decode(struct.pack("<%dI" % len(words), *words))


def run(ins, sig, lanes=8):
    lifter, ins = lift.lift_function(None, "vs", sig, ins=ins)
    text = lifter.render()
    fetch = evaluate.vs_fetch_writes(sig["in"])
    rows = []
    for lane in range(lanes):
        isa = evaluate.Isa(ins, lane, ps_ena=None, vs_fetch=fetch).run()
        hlsl = evaluate.render_env(text, lane)
        rows.append((isa["pos0"], [evaluate.bits(x) if isinstance(x, float) else x for x in hlsl["pos0"]]))
    return rows


def refusal(words, sig, stage):
    try:
        lifter, _ = lift.lift_function(None, stage, sig, ins=program(*words))
        lifter.render()
    except lift.Unsupported as e:
        return e.op
    return None


BODY = (V_ADD_V6_V4_V8, V_MOV_V7_V3, *EXP_POS0_V6_V5_V9_V7, S_ENDPGM)


class FetchCallTest(unittest.TestCase):
    def test_fetched_attributes_skip_registers_the_shader_never_reads(self):
        for lane, (isa, hlsl) in enumerate(run(program(S_SWAPPC_S4_S4, *BODY), SIG)):
            for want, got in zip(isa, hlsl):
                self.assertTrue(evaluate.same_bits(want, got), lane)
            self.assertEqual(isa[1], evaluate.interp_value(lane, 0, 1))
            self.assertEqual(isa[2], evaluate.interp_value(lane, 2, 1))
            self.assertEqual(isa[3], evaluate.lane_regs(lane)[1][3])

    def test_return_address_overwritten_before_use_lifts(self):
        words = (S_SWAPPC_S4_S4, S_MOV_S4_0, V_MOV_V6_S4) + BODY[1:]
        self.assertTrue(all(evaluate.same_bits(w, g) for isa, hlsl in run(program(*words), SIG) for w, g in zip(isa, hlsl)))

    def test_refusals(self):
        cases = (((S_SWAPPC_S4_S4, V_MOV_V6_S4) + BODY[1:], SIG, "vs", "s_swappc_b64_return_address"),
                 ((S_SWAPPC_S4_S4, S_SWAPPC_S4_S4) + BODY, SIG, "vs", "s_swappc_b64_twice"),
                 ((S_SWAPPC_S4_S4,) + BODY, {"in": [], "out": [], "ps_input_ena": 2}, "ps", "s_swappc_b64_in_ps"),
                 ((S_SWAPPC_S4_S4, V_MOV_V6_V1) + BODY[1:], SIG, "vs", "vs_input_v1"),
                 ((S_SWAPPC_S4_S4, V_MOV_V6_V12) + BODY[1:], SIG, "vs", "vs_input_uninitialized"),
                 ((S_SWAPPC_S4_S4,) + BODY, dict(SIG, **{"in": SIG["in"][:3]}), "vs", "vs_input_v3"),
                 (BODY, SIG, "vs", "vs_input_uninitialized"))
        for words, sig, stage, op in cases:
            self.assertEqual(refusal(words, sig, stage), op)

    def test_isa_reference_refuses_a_call_without_a_fetch_model(self):
        _, ins = lift.lift_function(None, "vs", SIG, ins=program(S_SWAPPC_S4_S4, *BODY))
        with self.assertRaises(lift.Unsupported):
            evaluate.Isa(ins, 0).run()


if __name__ == "__main__":
    unittest.main()
