import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import evaluate
import lift


EXCHANGE = """[numthreads(2, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint v2 = 0u;
    uint s1 = 20u;
    uint pc = 0u;
    while (true) {
        if (pc == 0u) {
            uint k1 = tid.x;
            _sput(k1, k1 + s1);
            _bar();
            v2 = _sget((k1 & 0xFFFFFFFEu) | ((k1 + 1u) & 1u));
            _bar();
            pc = 64u;
            continue;
        } else if (pc == 64u) {
            uint k2 = tid.x;
            _st(k2 * 4u, v2);
            pc = 0xFFFFFFFFu;
            continue;
        } else {
            break;
        }
    }
}
"""

FLAT = """[numthreads(2, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint v2 = 0u;
    uint s1 = 20u;
    uint k1 = tid.x;
    _sput(k1, k1 + s1);
    _bar();
    v2 = _sget((k1 & 0xFFFFFFFEu) | ((k1 + 1u) & 1u));
    _st(k1 * 4u, v2);
}
"""

DIVERGENT = """[numthreads(2, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint v2 = 0u;
    uint pc = 0u;
    while (true) {
        if (pc == 0u) {
            if (tid.x == 0u) {
            pc = 64u; continue;
            }
            pc = 96u; continue;
        } else if (pc == 64u) {
            _bar();
            pc = 128u; continue;
        } else if (pc == 96u) {
            _bar();
            pc = 128u; continue;
        } else if (pc == 128u) {
            _st(tid.x * 4u, v2);
            pc = 0xFFFFFFFFu; continue;
        } else {
            break;
        }
    }
}
"""

NESTED = """[numthreads(2, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint v2 = 0u;
    uint pc = 0u;
    while (true) {
        if (pc == 0u) {
            _sput(tid.x, tid.x);
            if (tid.x == 1u) {
            _bar();
            }
            pc = 0xFFFFFFFFu; continue;
        } else {
            break;
        }
    }
}
"""


class DispatcherBarrier(unittest.TestCase):
    def run_cs(self, text):
        mem = evaluate.Mem()
        lds = evaluate.Lds()
        evaluate.run_hlsl_cs(text, (2, 1, 1), (0, 0, 0), 0, mem, lds, layout=lift.cs_layout(2))
        return mem

    def refused(self, text):
        with self.assertRaises(lift.Unsupported) as ctx:
            self.run_cs(text)
        return ctx.exception.op

    def test_barrier_groups_the_exchange(self):
        self.assertEqual(self.run_cs(EXCHANGE).w, {0: 21, 4: 20})

    def test_top_level_barrier_still_groups(self):
        self.assertEqual(self.run_cs(FLAT).w, {0: 21, 4: 20})

    def test_lanes_at_different_barriers_are_refused(self):
        self.assertEqual(self.refused(DIVERGENT), "cs_barrier_divergent")

    def test_barrier_under_control_flow_is_refused(self):
        self.assertEqual(self.refused(NESTED), "cs_barrier_in_control_flow")


FLAT_ELSE = """[numthreads(2, 1, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint v2 = 0u;
    uint s1 = 20u;
    uint k1 = tid.x;
    if (tid.x == 0u) {
        s1 = 21u;
    } else {
        s1 = 22u;
    }
    _sput(k1, k1 + s1);
    _bar();
    v2 = _sget((k1 & 0xFFFFFFFEu) | ((k1 + 1u) & 1u));
    _st(k1 * 4u, v2);
}
"""

ONCE = """        if (pc == 0u) {
            v2 = 1u;
            pc = 0xFFFFFFFFu;
            continue;
        } else {
            break;
        }
"""

NON_DECIMAL = """        if (pc == 0u) {
            v2 = 1u;
            pc = 0xFFFFFFFFu;
            continue;
        } else if (pc == 0x40u) {
            v2 = 2u;
            pc = 0xFFFFFFFFu;
            continue;
        } else {
            break;
        }
"""

BAD_TAIL = """        if (pc == 0u) {
            v2 = 1u;
            pc = 0xFFFFFFFFu;
            continue;
        } else {
            v2 = 3u;
        }
"""

DUPLICATE = """        if (pc == 0u) {
            v2 = 1u;
            pc = 0xFFFFFFFFu;
            continue;
        } else if (pc == 0u) {
            v2 = 2u;
            pc = 0xFFFFFFFFu;
            continue;
        } else {
            break;
        }
"""


def dispatcher(body, tail=""):
    return ("[numthreads(2, 1, 1)]\n"
            "void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {\n"
            "    uint v2 = 0u;\n"
            "    uint pc = 0u;\n"
            "    while (true) {\n" + body + "    }\n" + tail + "}\n")


class FlatElseBarrier(unittest.TestCase):
    def test_else_keeps_the_barrier_at_top_level(self):
        mem = evaluate.Mem()
        lds = evaluate.Lds()
        evaluate.run_hlsl_cs(FLAT_ELSE, (2, 1, 1), (0, 0, 0), 0, mem, lds, layout=lift.cs_layout(2))
        self.assertEqual(mem.w, {0: 23, 4: 21})


class DispatcherShape(unittest.TestCase):
    def run_cs(self, text):
        mem = evaluate.Mem()
        lds = evaluate.Lds()
        evaluate.run_hlsl_cs(text, (2, 1, 1), (0, 0, 0), 0, mem, lds, layout=lift.cs_layout(2))
        return mem

    def refused(self, text):
        with self.assertRaises(lift.Unsupported) as ctx:
            self.run_cs(text)
        return ctx.exception.op

    def test_the_built_dispatcher_runs(self):
        self.assertEqual(self.run_cs(dispatcher(ONCE)).w, {})

    def test_statement_after_the_dispatcher_is_refused(self):
        self.assertEqual(self.refused(dispatcher(ONCE, "    v2 = 2u;\n")), "cs_dispatch_trailer")

    def test_second_statement_in_the_loop_body_is_refused(self):
        self.assertEqual(self.refused(dispatcher(ONCE + "        v2 = 4u;\n")), "cs_dispatch_body")

    def test_non_decimal_pc_is_refused(self):
        self.assertEqual(self.refused(dispatcher(NON_DECIMAL)), "cs_dispatch_condition")

    def test_else_body_that_is_not_break_is_refused(self):
        self.assertEqual(self.refused(dispatcher(BAD_TAIL)), "cs_dispatch_tail")

    def test_repeated_pc_is_refused(self):
        self.assertEqual(self.refused(dispatcher(DUPLICATE)), "cs_dispatch_duplicate")


if __name__ == "__main__":
    unittest.main()
