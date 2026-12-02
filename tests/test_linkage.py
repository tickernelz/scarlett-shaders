import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import lift
import rpf9_shaders

V_MOV = lambda dst: 0x7E000280 | (dst << 17)
EXP_PARAM = lambda n, src: (0xF800000F | ((32 + n) << 4), (src << 24) | (src << 16) | (src << 8) | src)
EXP_MRT0_V6 = (0xF800180F, 0x06060606)
EXP_POS0_V5 = (0xF80008CF, 0x05050505)
V_INTERP_P2_CH1 = 0xC8190106
V_INTERP_P2_CH3 = 0xC8250307
S_ENDPGM = 0xBF810000


def element(semantic, index, register, mask, system=0, kind="float4", precision=0):
    return {"semantic": semantic, "index": index, "system": system, "type": kind, "register": register,
            "mask": mask, "rw": 0, "min_precision": precision}


def psv(semantic, indexes, row, cols, col=0, kind=0, interp=2):
    return {"semantic": semantic, "indexes": indexes, "rows": len(indexes), "row": row, "cols": cols, "col": col,
            "kind": kind, "interp": interp}


def program(*words):
    return amdgcn.decode(struct.pack("<%dI" % len(words), *words))


def dxbc(psv_chunk):
    chunk = b"PSV0" + struct.pack("<I", len(psv_chunk)) + psv_chunk
    return b"DXBC" + b"\0" * 16 + struct.pack("<III", 1, 36 + len(chunk), 1) + struct.pack("<I", 36) + chunk


class PsvSignatureTest(unittest.TestCase):
    def test_parses_declarations_in_order(self):
        strings = b"COLOR\0TEXCOORD\0"
        rows = [(0, 2, 1, 0, 4, 0, 0, 0), (6, 0, 2, 1, 2, 0, 0, 2), (5, 0, 1, 0, 4, 3, 0, 2)]
        elements = b"".join(struct.pack("<IIBBBBBBBB", a, b, c, d, e, f, g, h, 0, 0) for a, b, c, d, e, f, g, h in rows)
        info = bytearray(52)
        info[28], info[29] = 2, 1
        psv = struct.pack("<I", 52) + bytes(info) + struct.pack("<I", 0) + struct.pack("<I", len(strings)) + strings
        psv += struct.pack("<IIII", 3, 0, 1, 0) + struct.pack("<I", 16) + elements
        sig = rpf9_shaders.psv_signature(dxbc(psv))
        self.assertEqual([e["semantic"] for e in sig["in"]], ["COLOR", "TEXCOORD"])
        self.assertEqual(sig["in"][1]["indexes"], [0, 1])
        self.assertEqual(sig["out"][0]["semantic"], "SV_Position")
        self.assertEqual(sig["out"][0]["kind"], 3)

    def test_no_chunk_is_none(self):
        self.assertIsNone(rpf9_shaders.psv_signature(dxbc(struct.pack("<I", 24) + b"\0" * 24)))


class LinkedTest(unittest.TestCase):
    def test_vs_wrapper_writes_elements_from_params(self):
        sig = {"in": [], "out": [element("SV_Position", 0, 0, 15, system=1), element("COLOR", 0, 1, 15),
                                 element("TEXCOORD", 0, 2, 3), element("TEXCOORD", 1, 2, 12, kind="uint4")],
               "psv": {"in": [], "out": [psv("SV_Position", [0], 0, 4, kind=3), psv("COLOR", [0], 1, 4),
                                         psv("TEXCOORD", [0], 2, 2), psv("TEXCOORD", [1], 2, 2, col=2)]}}
        words = (V_MOV(5), V_MOV(6), V_MOV(7)) + EXP_POS0_V5 + EXP_PARAM(0, 6) + EXP_PARAM(1, 7) + (S_ENDPGM,)
        text = lift.lift_function(None, "vs", sig, ins=program(*words))[0].render_linked()
        self.assertIn("VSSig main(uint vid : SV_VertexID)", text)
        self.assertIn("struct VSSig { float4 sig0 : SV_Position; float4 sig1 : COLOR0; float2 sig2 : TEXCOORD0; uint2 sig3 : TEXCOORD1; };", text)
        self.assertIn("s.sig1 = float4((float)(o.param0.x), (float)(o.param0.y), (float)(o.param0.z), (float)(o.param0.w));", text)
        self.assertIn("s.sig3 = uint2((uint)asuint(o.param1.z), (uint)asuint(o.param1.w));", text)

    def test_vs_export_beyond_the_signature_is_skipped(self):
        sig = {"in": [], "out": [element("SV_Position", 0, 0, 15, system=1)],
               "psv": {"in": [], "out": [psv("SV_Position", [0], 0, 4, kind=3)]}}
        words = (V_MOV(5),) + EXP_POS0_V5 + EXP_PARAM(0, 5) + (S_ENDPGM,)
        text = lift.lift_function(None, "vs", sig, ins=program(*words))[0].render_linked()
        self.assertNotIn("o.param0", text.split("VSSig main")[1])

    def test_ps_wrapper_builds_params_from_elements(self):
        sig = {"in": [element("SV_Position", 0, 0, 15, system=1), element("TEXCOORD", 1, 1, 3),
                      element("TEXCOORD", 5, 1, 12)],
               "out": [element("SV_Target", 0, 0, 15, system=64)], "ps_input_ena": 0x1702,
               "psv": {"in": [psv("SV_Position", [0], 0, 4, kind=3), psv("TEXCOORD", [1], 1, 2),
                              psv("TEXCOORD", [5], 1, 2, col=2)], "out": []}}
        text = lift.lift_function(None, "ps", sig, ins=program(0x7E0C0302, V_INTERP_P2_CH1, V_INTERP_P2_CH3, *EXP_MRT0_V6, S_ENDPGM))[0].render_linked()
        self.assertIn("float4 in0 = float4((float)(sig1.x), (float)(sig1.y), (float)(sig2.x), (float)(sig2.y));", text)
        self.assertIn("float4 svpos = sig0;", text)

    def test_missing_psv_does_not_link(self):
        sig = {"in": [], "out": [element("SV_Position", 0, 0, 15, system=1)]}
        lifter = lift.lift_function(None, "vs", sig, ins=program(V_MOV(5), *EXP_POS0_V5, S_ENDPGM))[0]
        with self.assertRaises(lift.Unsupported):
            lifter.render_linked()


if __name__ == "__main__":
    unittest.main()
