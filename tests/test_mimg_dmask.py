import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import evaluate
import lift

V_MOV_V2_S4 = 0x7E040204
V_MOV_V3_S5 = 0x7E060205
IMAGE_LOAD_V4_V5_DMASK_5 = (0xF0001508, 0x00020402)
IMAGE_STORE_V4_V5_DMASK_A = (0xF0201A08, 0x00020402)
EXP_MRT0_V4_V5_V4_V5 = (0xF800180F, 0x05040504)
S_ENDPGM = 0xBF810000


def program(*words):
    return amdgcn.decode(struct.pack("<%dI" % len(words), *words))


def descriptor(s):
    desc = s[10]
    return s[8], (desc & 0x3FFF) + 1, ((desc >> 16) & 0x3FFF) + 1


class DmaskPackingTest(unittest.TestCase):
    """llvm-mc gfx1030 sizes the data VGPRs of a MIMG op as popcount(dmask): enabled channels fill consecutive VGPRs."""

    def test_load_writes_the_enabled_channels_to_consecutive_vgprs(self):
        ins = program(V_MOV_V2_S4, V_MOV_V3_S5, *IMAGE_LOAD_V4_V5_DMASK_5, *EXP_MRT0_V4_V5_V4_V5, S_ENDPGM)
        lifter, ins = lift.lift_function(None, "ps", {}, ins=ins)
        text = lifter.render()
        for lane in range(4):
            _, _, s, _ = evaluate.lane_regs(lane, 0)
            base, w, h = descriptor(s)
            red, blue = (evaluate.img_load2(base, w, h, evaluate.f32(s[4]), evaluate.f32(s[5]), c) for c in (0, 2))
            isa = evaluate.Isa(ins, lane, 0).run()["mrt0"]
            hlsl = [evaluate.bits(x) if isinstance(x, float) else x for x in evaluate.render_env(text, lane)["mrt0"]]
            self.assertEqual(isa, [red, blue, red, blue])
            self.assertEqual(hlsl, [red, blue, red, blue])

    def test_store_reads_the_enabled_channels_from_consecutive_vgprs(self):
        ins = program(V_MOV_V2_S4, V_MOV_V3_S5, *IMAGE_STORE_V4_V5_DMASK_A, S_ENDPGM)
        _, v, s, _ = evaluate.lane_regs(0, 0)
        base, w, h = descriptor(s)
        mem = evaluate.Mem()
        evaluate.Isa(ins, 0, 0, mem=mem).run()
        self.assertEqual(mem.w, {evaluate.img_addr2(base, w, h, s[4], s[5], 1): v[4],
                                 evaluate.img_addr2(base, w, h, s[4], s[5], 3): v[5]})


if __name__ == "__main__":
    unittest.main()
