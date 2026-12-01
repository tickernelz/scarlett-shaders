import json
import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import binding_plan


def signature(params):
    body = bytearray(struct.pack("<6I", 2, len(params), 24, 0, 0, 0))
    headers = len(body)
    body += bytes(12 * len(params))
    for index, (kind, fields) in enumerate(params):
        at = len(body)
        struct.pack_into("<3I", body, headers + 12 * index, kind, 0, at)
        if kind == 0:
            body += struct.pack("<2I", len(fields), at + 8)
            for rng in fields:
                body += struct.pack("<6I", *rng)
        else:
            body += struct.pack("<3I", *fields)
    chunk = b"RTS0" + struct.pack("<I", len(body)) + bytes(body)
    return b"DXBC" + bytes(16) + struct.pack("<IIII", 1, 36 + len(chunk), 1, 36) + chunk


UAV_TABLE_AND_ONE_CONSTANT = [(0, [(1, 1, 55, 1, 1, 0xFFFFFFFF)]), (1, (502, 0, 1))]


class RootSignatureLayoutTest(unittest.TestCase):
    def test_table_takes_s4_and_constants_follow_in_parameter_order(self):
        rs = binding_plan.root_signature(signature(UAV_TABLE_AND_ONE_CONSTANT))
        got = binding_plan.layout(rs, 0x98C)
        self.assertEqual([(e["sgpr"], e.get("kind")) for e in got["sgprs"]],
                         [([0, 3], None), ([4, 4], "descriptor_table"), ([5, 5], "constants")])
        self.assertEqual(rs["params"][0]["ranges"][0]["register"], "u55")
        self.assertEqual((rs["params"][1]["register"], rs["params"][1]["space"]), ("b502", 0))
        self.assertEqual(got["group_id_sgpr"], [6, 7])

    def test_rsrc2_with_one_user_sgpr_too_few_is_refused(self):
        rs = binding_plan.root_signature(signature(UAV_TABLE_AND_ONE_CONSTANT))
        with self.assertRaises(binding_plan.PlanError) as caught:
            binding_plan.layout(rs, 0x98A)
        self.assertIn("has 5 user SGPRs; the root signature needs 6", str(caught.exception))

    def test_root_descriptor_width_is_refused_until_proven(self):
        rs = binding_plan.root_signature(signature([(2, (3, 0, 0))]))
        with self.assertRaises(binding_plan.PlanError) as caught:
            binding_plan.layout(rs, 0x98A)
        self.assertIn("root_cbv", str(caught.exception))


class CommittedPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = binding_plan.load()

    def test_every_game_init_compute_shader_has_a_plan_matching_its_rsrc2(self):
        self.assertEqual(len(self.plan["shaders"]), 42)
        for row in self.plan["shaders"]:
            with self.subTest(shader=row["rpf_name"]):
                rsrc2 = int(row["rsrc2"], 16)
                self.assertEqual(binding_plan.check(self.plan, row["sha256"], rsrc2)["user_sgpr"], (rsrc2 >> 1) & 0x1F)

    def test_shader_whose_user_sgpr_count_differs_from_its_plan_fails_the_check(self):
        for row in self.plan["shaders"]:
            rsrc2 = int(row["rsrc2"], 16)
            for user in ((rsrc2 >> 1) & 0x1F) - 1, ((rsrc2 >> 1) & 0x1F) + 1:
                with self.subTest(shader=row["rpf_name"], user=user):
                    with self.assertRaises(binding_plan.PlanError):
                        binding_plan.check(self.plan, row["sha256"], (rsrc2 & ~0x3E) | (user << 1))

    def test_unknown_shader_has_no_plan(self):
        with self.assertRaises(binding_plan.PlanError):
            binding_plan.check(self.plan, "0" * 64, 0x98A)

    @unittest.skipUnless(os.environ.get("SCARLETT_CS_DUMP"), "needs the ZHA-8624 compute dump")
    def test_committed_plan_is_what_the_generator_writes_for_the_dump(self):
        names = {r["sha256"]: r["rpf_name"] for r in self.plan["shaders"]}
        built = binding_plan.build(os.environ["SCARLETT_CS_DUMP"], names)
        self.assertEqual(json.loads(json.dumps(built)), self.plan)


if __name__ == "__main__":
    unittest.main()
