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


if __name__ == "__main__":
    unittest.main()
