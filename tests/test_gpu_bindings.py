import copy
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import binding_plan
import gpu_bindings
import lift


def load_plan():
    return gpu_bindings.load()


class LayoutTest(unittest.TestCase):
    def test_every_shader_maps_its_slots_to_the_game_registers(self):
        plan = load_plan()
        self.assertEqual(len(plan["shaders"]), 42)
        for rec in plan["shaders"]:
            lay = gpu_bindings.layout(plan, rec)
            self.assertEqual(len(lay["order"]), len(set(lay["order"])))
            kinds = [lay["slots"][s]["kind"] for s in lay["order"]]
            self.assertNotIn("image_read", kinds)
            for kind in gpu_bindings.KINDS:
                self.assertEqual(lay["counts"][kind], kinds.count(kind))
            for entry in lay["slots"].values():
                self.assertEqual(entry["register"][0], {"srv": "t", "uav": "u", "cbv": "b"}[entry["kind"]])
                self.assertEqual(entry["space"], 1)

    def test_the_root_constant_shader_keeps_b502(self):
        plan = load_plan()
        rec = [r for r in plan["shaders"] if r["rs_sha256"].startswith("16a31657")]
        self.assertEqual(len(rec), 1)
        lay = gpu_bindings.layout(plan, rec[0])
        self.assertEqual(lay["constants"], 1)
        self.assertEqual(lay["constant_sgpr"], 5)
        self.assertEqual([lay["slots"][s]["register"] for s in lay["order"]], ["u55"])

    def test_signature_round_trips_through_the_shared_parser(self):
        plan = load_plan()
        for rec in plan["shaders"]:
            lay = gpu_bindings.layout(plan, rec)
            parsed = binding_plan.root_signature(gpu_bindings.signature(lay))
            self.assertEqual([p["kind"] for p in parsed["params"]],
                             ["descriptor_table"] + (["constants"] if lay["constants"] else []))
            ranges = parsed["params"][0]["ranges"]
            self.assertEqual([(r["kind"], r["register"], r["space"], r["count"]) for r in ranges],
                             [(k, lay["bases"][k][0] + str(lay["bases"][k][1]), lay["bases"][k][2], lay["counts"][k])
                              for k in gpu_bindings.KINDS if lay["counts"][k]])
            if lay["constants"]:
                self.assertEqual((parsed["params"][1]["register"], parsed["params"][1]["space"], parsed["params"][1]["count"]),
                                 ("b502", 0, 1))

    def test_game_root_signature_keeps_every_register_the_layout_uses(self):
        plan = load_plan()
        for rec in plan["shaders"]:
            lay = gpu_bindings.layout(plan, rec)
            self.assertEqual(gpu_bindings.problems(plan["root_signatures"][rec["rs_sha256"]], lay), [],
                             rec["rpf_name"])

    def test_an_unknown_slot_kind_is_refused(self):
        plan = load_plan()
        rec = copy.deepcopy(plan["shaders"][0])
        rec["isa"]["table_slots"][0]["kind"] = "sampler"
        with self.assertRaises(ValueError):
            gpu_bindings.layout(plan, rec)

    def test_two_kinds_on_one_slot_are_refused(self):
        plan = load_plan()
        rec = copy.deepcopy(plan["shaders"][0])
        first = rec["isa"]["table_slots"][0]
        rec["isa"]["table_slots"].append({"param": first["param"], "slot": first["slot"],
                                          "op": "image_store", "dwords": 8, "uses": ["image_store"], "kind": "uav"})
        with self.assertRaises(ValueError):
            gpu_bindings.layout(plan, rec)

    def test_a_root_signature_without_the_uav_range_is_reported(self):
        plan = load_plan()
        rec = plan["shaders"][0]
        lay = gpu_bindings.layout(plan, rec)
        game = copy.deepcopy(plan["root_signatures"][rec["rs_sha256"]])
        game["params"][0]["ranges"] = [r for r in game["params"][0]["ranges"] if r["register"] != "u23"]
        self.assertTrue(gpu_bindings.problems(game, lay))

    def test_widening_names_the_slots_the_game_range_does_not_hold(self):
        plan = load_plan()
        widened = 0
        for rec in plan["shaders"]:
            lay = gpu_bindings.layout(plan, rec)
            notes = gpu_bindings.widening(plan["root_signatures"][rec["rs_sha256"]], lay)
            if max(lay["counts"].values()) > 1:
                self.assertTrue(notes, rec["rpf_name"])
                widened += 1
        self.assertGreater(widened, 0)


class DeclarationsTest(unittest.TestCase):
    def test_declarations_cover_the_slots_and_never_name_cpu_memory(self):
        plan = load_plan()
        for rec in plan["shaders"]:
            lay = gpu_bindings.layout(plan, rec)
            text = "\n".join(gpu_bindings.declarations(lay, {}, {}))
            self.assertNotIn("g_mem", text)
            self.assertNotIn("g_out", text)
            for entry in lay["slots"].values():
                self.assertIn(gpu_bindings.resource_register(entry), text)

    def test_the_gpu_prelude_carries_no_cpu_memory_model(self):
        self.assertNotIn("g_mem", lift.PRELUDE_GPU)
        self.assertNotIn("_ld(", lift.PRELUDE_GPU)
        self.assertNotIn("g_out", lift.PRELUDE_CS_SHARED)
        self.assertIn("g_out", lift.PRELUDE_CS)

    def test_the_gpu_prelude_shares_the_reference_math(self):
        def function_body(text, name):
            marker = " %s(" % name
            start = text.index(marker)
            start = text.rfind("\n", 0, start) + 1
            return text[start:text.index("\n", start)].strip()

        for name in ("_mix", "mulhi", "f16_rtz", "img_clamp", "img_lerp", "img_floor"):
            self.assertEqual(function_body(lift.PRELUDE, name), function_body(lift.PRELUDE_GPU, name), name)


class GateRefusalTest(unittest.TestCase):
    class Ins(object):
        offset = 0

    def test_a_table_load_outside_the_plan_is_refused(self):
        plan = load_plan()
        rec = plan["shaders"][0]
        lay = gpu_bindings.layout(plan, rec)
        lifter = lift.Lifter("cs", {"rsrc2": int(rec["rsrc2"], 16)}, lay)
        fields = {"sbase": lay["table_sgpr"], "sdst": 8, "soffset": 0xFA, "offset": gpu_bindings.SLOT_BYTES * 9}
        with self.assertRaises(lift.Unsupported):
            lifter.gpu_smem("s_load_dwordx8", fields, 8, "0u", self.Ins())

    def test_a_descriptor_load_from_the_plan_is_remembered(self):
        plan = load_plan()
        rec = plan["shaders"][0]
        lay = gpu_bindings.layout(plan, rec)
        lifter = lift.Lifter("cs", {"rsrc2": int(rec["rsrc2"], 16)}, lay)
        fields = {"sbase": lay["table_sgpr"], "sdst": 8, "soffset": 0xFA, "offset": gpu_bindings.SLOT_BYTES}
        lifter.gpu_smem("s_load_dwordx8", fields, 8, "0u", self.Ins())
        self.assertEqual(lifter.table.get(8), 1)


if __name__ == "__main__":
    unittest.main()
