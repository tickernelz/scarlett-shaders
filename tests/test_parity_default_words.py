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


class DefaultWordsTest(unittest.TestCase):
    TEXT = "uint v0 = 0u;\n"

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="parity-default-")
        self.saved = {}
        for owner, name, value in (
            (parity_run.rpf9_shaders, "scan", lambda mm: [(0, 0, 0, 0, 0, 0)]),
            (parity_run.rpf9_shaders, "inflate_record", lambda *a: b""),
            (parity_run, "stage_of", lambda dxbc: ("VS", [{"code": b"", "fssm": 0}])),
            (parity_run.lift, "lift_function", None),
            (parity_run.lift, "record_signature", lambda *a: None),
            (parity_run, "oracle", self.one_exported_word),
        ):
            self.saved[(id(owner), name)] = (owner, name, getattr(owner, name))
            if value is not None:
                setattr(owner, name, value)

    def tearDown(self):
        for owner, name, old in self.saved.values():
            setattr(owner, name, old)
        shutil.rmtree(self.root, ignore_errors=True)

    def one_exported_word(self, text, ins, vid, stage, cost):
        return {"o0": [0x3F800000, None, None, None]}, {}

    def build(self, words):
        os.makedirs(os.path.join(self.root, "hlsl"), exist_ok=True)
        os.makedirs(os.path.join(self.root, "so"), exist_ok=True)
        with open(os.path.join(self.root, "hlsl", "0000.hlsl"), "w") as f:
            f.write(self.TEXT)
        for tag in ("plain", "Gis"):
            with open(os.path.join(self.root, "so", "0000_%s.bin" % tag), "wb") as f:
                f.write(struct.pack("<4I", *words))
        row = {"index": 0, "name": "record", "status": "lifted", "hlsl": "0000.hlsl",
               "dxil": {"plain": {"status": "ok", "sha256": "deadbeefdeadbeef"},
                        "Gis": {"status": "ok", "sha256": "deadbeefdeadbeef"}}}
        with open(os.path.join(self.root, "prepare.json"), "w") as f:
            json.dump([row], f)
        with open(os.path.join(self.root, "run.json"), "w") as f:
            json.dump({"denorm": "flush"}, f)
        with open(os.path.join(self.root, "rpf.bin"), "wb") as f:
            f.write(b"\0" * 16)

    def compare(self, mode):
        parity_run.lift.lift_function = lambda code, stage, sig: (FakeLifter(self.TEXT), [])
        args = argparse.Namespace(rpf=os.path.join(self.root, "rpf.bin"), dir=self.root,
                                  vid_offset=0, mem_offset=0, nudge=0, force_budget=0,
                                  denorm="flush", default_words=mode)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = parity_run.compare(args)
        return rc, out.getvalue()

    def parity_doc(self, mode):
        name = "parity_denorm_flush.json" if mode == "expect" else "parity_denorm_flush_defaultskip.json"
        with open(os.path.join(self.root, name)) as f:
            return json.load(f)

    def row(self, mode, variant="plain"):
        return [r for r in self.parity_doc(mode)["results"] if r.get("variant") == variant][0]

    def test_expect_mode_fails_on_a_nonzero_default_word(self):
        self.build([0x3F800000, 0xDEADBEEF, 0x00000000, 0x00000000])
        rc, out = self.compare("expect")
        self.assertEqual(rc, 1)
        self.assertEqual(self.row("expect")["default_mismatch"], 1)
        self.assertEqual(self.row("expect")["mismatch"], 0)
        self.assertEqual(self.parity_doc("expect")["default_words_mode"], "expect")
        self.assertIn('"default_mismatch": 1', out)

    def test_skip_mode_passes_the_same_readback(self):
        self.build([0x3F800000, 0xDEADBEEF, 0x00000000, 0x00000000])
        rc, out = self.compare("skip")
        self.assertEqual(rc, 0)
        self.assertEqual(self.row("skip")["default_words"], 0)
        self.assertEqual(self.row("skip")["default_mismatch"], 0)
        self.assertEqual(self.parity_doc("skip")["default_words_mode"], "skip")
        self.assertIn('"default_words_mode": "skip"', out)
        self.assertEqual(sorted(n for n in os.listdir(self.root) if n.startswith("parity")),
                         ["parity_denorm_flush_defaultskip.json"])

    def test_expect_mode_passes_when_the_default_words_are_zero(self):
        self.build([0x3F800000, 0x00000000, 0x00000000, 0x00000000])
        rc, _ = self.compare("expect")
        self.assertEqual(rc, 0)
        self.assertEqual(self.row("expect")["default_words"], 3)
        self.assertEqual(self.row("expect")["default_mismatch"], 0)

    def test_an_exported_word_mismatch_exits_non_zero(self):
        parity_run.oracle = lambda text, ins, vid, stage, cost: ({"o0": [0x3F800001, None, None, None]}, {})
        self.build([0x3F800000, 0x00000000, 0x00000000, 0x00000000])
        rc, _ = self.compare("expect")
        self.assertEqual(rc, 1)
        self.assertEqual(self.row("expect")["mismatch"], 1)
        self.assertEqual(self.row("expect")["default_mismatch"], 0)


if __name__ == "__main__":
    unittest.main()
