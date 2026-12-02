import json
import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import blocker_census
import census_report
import lift

S_NOP = 0xBF800000
S_ENDPGM = 0xBF810000
UNKNOWN_SOPP_A = 0xBFF00000
UNKNOWN_SOPP_B = 0xBFFE0000


def decode(*words):
    return amdgcn.decode(struct.pack("<%dI" % len(words), *words))


def row(stage, blockers=(), status="unsupported", detail="", equivalent=None):
    return {"stage": stage, "hw_stages": 1, "blockers": list(blockers), "status": status, "detail": detail,
            "equivalent": equivalent}


class BlockerCollectionTest(unittest.TestCase):
    def test_lists_every_refusal_where_the_lifter_stops_at_the_first(self):
        ins = decode(UNKNOWN_SOPP_A, S_NOP, UNKNOWN_SOPP_B, S_ENDPGM)
        with self.assertRaises(lift.Unsupported) as first:
            lift.lift_function(b"", "vs", None, ins=ins)
        found, hlsl = blocker_census.blockers(ins, "vs", None)
        self.assertEqual(found, [first.exception.op, "sopp_op_0xfe"])
        self.assertIsNone(hlsl)

    def test_repeated_refusal_is_listed_once(self):
        found, _ = blocker_census.blockers(decode(UNKNOWN_SOPP_A, UNKNOWN_SOPP_A, S_ENDPGM), "vs", None)
        self.assertEqual(found, ["sopp_op_0xf0"])

    def test_read_of_a_refused_instruction_result_is_not_an_input_read(self):
        v_pack_v6_s0_s1 = (0xD7110006, 0x00000200)
        v_mov_v7_v6 = 0x7E0E0306
        exp_mrt0_v7 = (0xF800180F, 0x07070707)
        ins = decode(*v_pack_v6_s0_s1, v_mov_v7_v6, *exp_mrt0_v7, S_ENDPGM)
        found, _ = blocker_census.blockers(ins, "ps", {"in": [], "out": [], "ps_input_ena": 0x2})
        self.assertEqual(found, ["v_pack_b32_f16"])

    def test_clean_program_renders_hlsl(self):
        found, hlsl = blocker_census.blockers(decode(S_ENDPGM), "vs", None)
        self.assertEqual(found, [])
        self.assertIn("main", hlsl)


class ClassTest(unittest.TestCase):
    def test_family_drops_condition_width_and_register_but_keeps_kind(self):
        self.assertEqual(census_report.family("v_cmpx_gt_f32"), "v_cmpx_*_f32")
        self.assertEqual(census_report.family("v_cmp_lt_u32"), "v_cmp_*_u32")
        self.assertEqual(census_report.family("v_cmp_class_f32"), "v_cmp_class_f32")
        self.assertEqual(census_report.family("s_buffer_load_dwordx8"), "s_buffer_load_dwordx*")
        self.assertEqual(census_report.family("mtbuf_tbuffer_load_format_xyzw"), "mtbuf_tbuffer_load_format_*")
        self.assertEqual(census_report.family("gpu_slot_7_mixed_dim"), "gpu_slot_*_mixed_dim")
        self.assertEqual(census_report.family("exp_target_20"), "exp_target_20")
        self.assertEqual(census_report.family("image_dim_2"), "image_dim_2")

    def test_tool_failure_masks_paths_numbers_and_names(self):
        a = census_report.tool_class("dxc_error", "/w/r12.hlsl:3:5: error: use of undeclared identifier 'r12'", "PS")
        b = census_report.tool_class("dxc_error", "/w/r99.hlsl:40:1: error: use of undeclared identifier 'x'", "VS")
        self.assertEqual(a, "dxc: use of undeclared identifier '*'")
        self.assertEqual(a, b)
        self.assertEqual(census_report.tool_class("no_profile", "", "HS"), "no_dxc_profile_HS")


class BurndownTest(unittest.TestCase):
    def test_greedy_order_and_zero_gain_step(self):
        sets = [frozenset("A")] * 3 + [frozenset("B")] + [frozenset("AB")] * 2 + [frozenset("CD")] * 2 + [frozenset()]
        steps = census_report.burndown(sets)
        self.assertEqual([(s["class"], s["gain"], s["reached"]) for s in steps],
                         [("A", 3, 4), ("B", 3, 7), ("C", 0, 7), ("D", 2, 9)])

    def test_bundle_takes_a_shared_set_whole(self):
        sets = [frozenset("ABC")] * 6 + [frozenset("D")] + [frozenset("AE")] * 2
        steps = census_report.bundle_burndown(sets)
        self.assertEqual([(s["classes"], s["gain"], s["reached"]) for s in steps],
                         [(["A", "B", "C"], 6, 6), (["E"], 2, 8), (["D"], 1, 9)])
        single = census_report.burndown(sets)
        self.assertEqual(single[0]["class"], "D")

    def test_limit(self):
        self.assertEqual(len(census_report.burndown([frozenset("A"), frozenset("B")], 1)), 1)


class BuildTest(unittest.TestCase):
    def setUp(self):
        rows = [row("PS", ["v_cmp_lt_f32", "v_cmp_gt_f32"]),
                row("PS", ["v_cmp_lt_f32", "s_wqm_b64"]),
                row("VS", status="dxc_error", detail="/w/a.hlsl:1:1: error: bad 'q'"),
                row("VS", status="valid", equivalent=True)]
        for i, r in enumerate(rows):
            r.update(index=i, name="r%d" % i)
        meta = {"measured_on": "2026-01-01", "git_head": "0" * 40, "lifter_digest": "d", "corpus_records": 4,
                "stride": 1, "lanes": 8, "seconds": 1.0, "command": "x"}
        self.report = census_report.build(rows, meta)

    def test_counts(self):
        r = self.report
        self.assertEqual((r["summary"]["compiles"], r["summary"]["equivalent"], r["summary"]["lift_clean"]), (1, 1, 2))
        self.assertEqual(r["stages"]["PS"]["compiles"], 0)
        self.assertEqual(r["stages"]["VS"]["lift_clean"], 2)
        by = {c["class"]: c for c in r["classes"]}
        self.assertEqual((by["v_cmp_*_f32"]["unlocks"], by["v_cmp_*_f32"]["blocked"]), (1, 2))
        self.assertEqual(by["v_cmp_*_f32"]["ops"], {"v_cmp_lt_f32": 2, "v_cmp_gt_f32": 1})
        self.assertEqual(by["dxc: bad '*'"]["unlocks_by_stage"], {"VS": 1})
        self.assertEqual(r["classes"][0]["unlocks"], 1)
        self.assertEqual(r["burndown"][-1]["reached"], 4)

    def test_dump_round_trips_with_one_list_item_per_line(self):
        text = census_report.dump(self.report)
        self.assertEqual(json.loads(text), self.report)
        lines = [line.strip().rstrip(",") for line in text.splitlines()]
        for c in self.report["classes"]:
            self.assertIn(json.dumps(c, sort_keys=True), lines)

    def test_render_states_the_headline(self):
        text = census_report.render(self.report, [census_report.history_entry(self.report)])
        self.assertIn("**1 / 4 records compile (25.0%), 1 / 1 of those equivalent", text)
        self.assertIn("| `v_cmp_*_f32` | 1 | 2 |", text)
        self.assertIn("## History", text)


if __name__ == "__main__":
    unittest.main()
