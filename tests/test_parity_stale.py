import argparse
import contextlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "gpu"))
sys.path.insert(0, os.path.dirname(HERE))

import parity_run


class FakeLifter(object):
    def __init__(self, text):
        self.text = text

    def render(self):
        return self.text

    def targets(self):
        return [("o0", "TEXCOORD0")]


class StaleReadbackTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="parity-stale-")
        self.saved = {}
        for owner, name, value in (
            (parity_run.rpf9_shaders, "scan", lambda mm: [(0, 0, 0, 0, 0, 0)]),
            (parity_run.rpf9_shaders, "inflate_record", lambda *a: b""),
            (parity_run, "stage_of", lambda dxbc: ("VS", [{"code": b"", "fssm": 0}])),
            (parity_run.lift, "lift_function", None),
            (parity_run.lift, "record_signature", lambda *a: None),
            (parity_run, "oracle", lambda text, ins, vid, stage, cost: ({"o0": [0x3F800000] * 4}, {})),
        ):
            self.saved[(id(owner), name)] = (owner, name, getattr(owner, name))
            if value is not None:
                setattr(owner, name, value)
        self.compare_text = "uint v0 = 0u;\n"

    def tearDown(self):
        for owner, name, old in self.saved.values():
            setattr(owner, name, old)
        shutil.rmtree(self.root, ignore_errors=True)

    def build(self, saved_text):
        os.makedirs(os.path.join(self.root, "hlsl"), exist_ok=True)
        os.makedirs(os.path.join(self.root, "so"), exist_ok=True)
        with open(os.path.join(self.root, "hlsl", "0000.hlsl"), "w") as f:
            f.write(saved_text)
        for tag in ("plain", "Gis"):
            with open(os.path.join(self.root, "so", "0000_%s.bin" % tag), "wb") as f:
                f.write(struct.pack("<4I", *[0x3F800000] * 4))
        row = {"index": 0, "name": "record", "status": "lifted", "hlsl": "0000.hlsl",
               "dxil": {"plain": {"status": "ok", "sha256": "deadbeefdeadbeef"},
                        "Gis": {"status": "ok", "sha256": "deadbeefdeadbeef"}}}
        with open(os.path.join(self.root, "run.json"), "w") as f:
            json.dump({"denorm": "flush"}, f)
        with open(os.path.join(self.root, "prepare.json"), "w") as f:
            json.dump([row], f)
        with open(os.path.join(self.root, "rpf.bin"), "wb") as f:
            f.write(b"\0" * 16)

    def compare(self):
        parity_run.lift.lift_function = lambda code, stage, sig: (FakeLifter(self.compare_text), [])
        args = argparse.Namespace(rpf=os.path.join(self.root, "rpf.bin"), dir=self.root,
                                  vid_offset=0, mem_offset=0, nudge=0, force_budget=0, denorm="flush")
        with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("always", ResourceWarning)
            rc = parity_run.compare(args)
        self.assertEqual([str(w.message) for w in caught if issubclass(w.category, ResourceWarning)], [])
        return rc

    def parity_files(self):
        return [n for n in os.listdir(self.root) if n.startswith("parity")]

    def test_the_saved_text_matches_and_the_compare_runs(self):
        self.build(self.compare_text)
        self.assertEqual(self.compare(), 0)
        self.assertEqual(self.parity_files(), ["parity_denorm_flush.json"])

    def test_a_changed_lift_text_refuses_the_readback(self):
        self.build("uint v0 = 1u;\n")
        self.assertEqual(self.compare(), 2)
        self.assertEqual(self.parity_files(), [])

    def test_a_second_compare_still_refuses_the_gate(self):
        self.build("uint v0 = 1u;\n")
        self.assertEqual(self.compare(), 2)
        self.assertEqual(self.compare(), 2)
        self.assertEqual(self.parity_files(), [])


if __name__ == "__main__":
    unittest.main()
