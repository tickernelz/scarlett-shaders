import json
import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gpu"))
sys.path.insert(0, os.path.dirname(HERE))

import parity_run


class TypedCompareExitTest(unittest.TestCase):
    def build(self, root, tamper):
        widths = [8, 8, 8, 8]
        count = 4
        os.makedirs(os.path.join(root, "in"), exist_ok=True)
        os.makedirs(os.path.join(root, "out"), exist_ok=True)
        rows = []
        import evaluate

        raw = bytes(range(16))
        with open(os.path.join(root, "in", "8_8_8_8_UNORM.bin"), "wb") as f:
            f.write(raw)
        words = []
        for i in range(count):
            for b in raw[i * 4:(i + 1) * 4]:
                words.append(evaluate.mtb_conv("UNORM", b, 8))
        with open(os.path.join(root, "out", "8_8_8_8_UNORM.bin"), "wb") as f:
            f.write(b"".join(struct.pack("<I", w) for w in words))
        out = bytearray(b"".join(struct.pack("<I", w) for w in words))
        if tamper:
            out[0] ^= 0xFF
        with open(os.path.join(root, "out", "8_8_8_8_UNORM_lift.bin"), "wb") as f:
            f.write(bytes(out))
        rows.append({"name": "8_8_8_8_UNORM", "status": "ok", "dxgi": "R8G8B8A8_UNORM", "format": 28,
                     "element_bytes": 4, "count": count, "widths": widths})
        rows.append({"name": "8_8_8_8_UNORM_lift", "status": "ok", "dxgi": None, "element_bytes": 4,
                     "count": count, "widths": widths, "lifted": True})
        with open(os.path.join(root, "typed_prepare.json"), "w") as f:
            json.dump(rows, f)

    def compare(self, root):
        import argparse
        return parity_run.typed_compare(argparse.Namespace(dir=root))

    def test_a_matching_device_output_exits_zero(self):
        root = os.path.join(os.environ["WARDMOTE_RUN_SCRATCH_DIR"], "typed-ok")
        os.makedirs(root, exist_ok=True)
        self.build(root, False)
        self.assertEqual(self.compare(root), 0)

    def test_a_mismatching_device_output_exits_non_zero(self):
        root = os.path.join(os.environ["WARDMOTE_RUN_SCRATCH_DIR"], "typed-bad")
        os.makedirs(root, exist_ok=True)
        self.build(root, True)
        self.assertEqual(self.compare(root), 1)


if __name__ == "__main__":
    unittest.main()
