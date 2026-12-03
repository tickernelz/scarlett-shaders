import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import gpu_bindings
import lift


def bindings():
    return {"slots": {0: {"slot": 0, "kind": "srv", "index": 0, "register": "t0", "space": 0}},
            "order": [0], "table_sgpr": 4, "constant_sgpr": None, "constants": 0}


def cs_sig():
    return {"rsrc2": int(gpu_bindings.load()["shaders"][0]["rsrc2"], 0)}


def mimg(name, opcode, a16=False, vaddr=0, vaddr_hi=None, array=False):
    return amdgcn.Decoded(0, "mimg", opcode, name, [0] * 4,
                          {"dim": 5 if array else 1, "nsa": 1 if vaddr_hi else 0, "a16": a16,
                           "tfe": False, "lwe": False, "unorm": False, "vaddr_hi": vaddr_hi or [],
                           "vdst": 4, "vaddr": vaddr, "srsrc": 8, "ssamp": 12, "dmask": 0xF})


def lifter_with_slot_0():
    lifter = lift.Lifter("cs", cs_sig(), bindings())
    lifter.table[8] = 0
    return lifter


def coord_registers(lifter):
    return [int(line.split(" = v")[1].rstrip(";")) for line in lifter.body
            if line.lstrip().startswith("uint k") and " = v" in line]


class GpuImageCoordinatesTest(unittest.TestCase):
    """The GPU path reads the coordinate VGPRs after the opcode's leading VADDR components, not from vaddr."""

    def test_lz_reads_the_two_coordinates(self):
        lifter = lifter_with_slot_0()
        ins = mimg("image_sample_lz", 39)
        self.assertEqual(lifter.gpu_coords(ins.fields, False, ins)[:2], ("f(k1)", "f(k2)"))
        self.assertEqual(coord_registers(lifter), [0, 1])

    def test_b_skips_the_bias(self):
        lifter = lifter_with_slot_0()
        ins = mimg("image_sample_b", 0x25)
        self.assertEqual(lifter.gpu_coords(ins.fields, False, ins)[:2], ("f(k1)", "f(k2)"))
        self.assertEqual(coord_registers(lifter), [1, 2])

    def test_d_skips_the_four_derivatives(self):
        lifter = lifter_with_slot_0()
        ins = mimg("image_sample_d", 0x22)
        self.assertEqual(lifter.gpu_coords(ins.fields, False, ins)[:2], ("f(k1)", "f(k2)"))
        self.assertEqual(coord_registers(lifter), [4, 5])

    def test_d_skips_the_derivatives_under_nsa(self):
        lifter = lifter_with_slot_0()
        ins = mimg("image_sample_d", 0x22, vaddr_hi=[9, 10, 11, 12, 13, 14])
        self.assertEqual(lifter.gpu_coords(ins.fields, False, ins)[:2], ("f(k1)", "f(k2)"))
        self.assertEqual(coord_registers(lifter), [12, 13])

    def test_b_refuses_a16(self):
        lifter = lifter_with_slot_0()
        ins = mimg("image_sample_b", 0x25, a16=True)
        with self.assertRaises(lift.Unsupported) as caught:
            lifter.gpu_coords(ins.fields, False, ins)
        self.assertEqual(caught.exception.op, "image_a16_lead")

    def test_gather_reads_the_coordinates_after_the_lead(self):
        lifter = lifter_with_slot_0()
        ins = mimg("image_gather4_lz", 71)
        self.assertEqual(lifter.gpu_coords(ins.fields, False, ins)[:2], ("f(k1)", "f(k2)"))
        self.assertEqual(coord_registers(lifter), [0, 1])

    def test_sampling_emits_a_lookup_without_a_missing_name(self):
        lifter = lifter_with_slot_0()
        lifter.gpu_image(mimg("image_sample_b", 0x25))
        text = lifter.render()
        self.assertIn("float gu1 = f(k2) * f(gw1) - 0.5;", text)
        self.assertIn("float gv1 = f(k3) * f(gh1) - 0.5;", text)


if __name__ == "__main__":
    unittest.main()
