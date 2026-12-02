import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import amdgcn
import lift


def stream(*words):
    prefix = [0] * (amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS)
    return struct.pack("<%dI" % (len(prefix) + len(words) + 1), *(prefix + list(words) + [0xBF810000]))


def fmt_id(name):
    return next(k for k, v in amdgcn.MTBUF_FORMATS.items() if v == name)


def typed_word(fmt, op=0, offen=True):
    w0 = 0xE8081000 + (fmt - 1) * 0x80000 + (op << 16)
    return w0 if offen else w0 & ~0x1000


def refusal(hlsl_code):
    try:
        lift.lift_function(hlsl_code, "ms", None)
    except lift.Unsupported as e:
        return e
    return None


class MtbufFieldsTest(unittest.TestCase):
    def test_fields_match_llvm_mc_on_the_record_encodings(self):
        cases = [
            ((0xE9C31000, 0x80000404), "tbuffer_load_format_xyzw", 4, 4, 0, 0, "8_8_8_8_UNORM"),
            ((0xE8081000, 0x80000D04), "tbuffer_load_format_x", 13, 4, 0, 0, "8_UNORM"),
            ((0xE8101000, 0x80000D04), "tbuffer_load_format_x", 13, 4, 0, 0, "8_SNORM"),
            ((0xE9C01000, 0x80000D04), "tbuffer_load_format_x", 13, 4, 0, 0, "8_8_8_8_UNORM"),
            ((0xE9901000, 0x80000D04), "tbuffer_load_format_x", 13, 4, 0, 0, "2_10_10_10_UNORM"),
            ((0xE8081010, 0x80000D04), "tbuffer_load_format_x", 13, 4, 0, 16, "8_UNORM"),
            ((0xE8082000, 0x80000D04), "tbuffer_load_format_x", 13, 4, 0, 0, "8_UNORM"),
        ]
        for (w0, w1), name, vdst, vaddr, srsrc, offset, fmt in cases:
            ins = amdgcn.decode_at([w0, w1], 0)
            self.assertEqual(ins.name, name, hex(w0))
            self.assertEqual(ins.fields["vdst"], vdst, hex(w0))
            self.assertEqual(ins.fields["vaddr"], vaddr, hex(w0))
            self.assertEqual(ins.fields["srsrc"], srsrc, hex(w0))
            self.assertEqual(ins.fields["offset"], offset, hex(w0))
            self.assertEqual(amdgcn.MTBUF_FORMATS[ins.fields["fmt"]], fmt, hex(w0))

    def test_idxen_and_offen_are_the_two_low_modifier_bits(self):
        self.assertTrue(amdgcn.decode_at([0xE8083000, 0x80000D04], 0).fields["idxen"])
        self.assertTrue(amdgcn.decode_at([0xE8083000, 0x80000D04], 0).fields["offen"])
        self.assertTrue(amdgcn.decode_at([0xE8082000, 0x80000D04], 0).fields["idxen"])
        self.assertFalse(amdgcn.decode_at([0xE8082000, 0x80000D04], 0).fields["offen"])

    def test_format_zero_is_invalid_and_never_guessed(self):
        self.assertNotIn(0, amdgcn.MTBUF_FORMATS)
        e = refusal(stream(0xE8001000, 0x80000D04))
        self.assertIsNotNone(e)
        self.assertEqual(e.op, "mtbuf_format_0")


class TypedFetchRefusalTest(unittest.TestCase):
    def test_mbuf_format_load_needs_the_descriptor(self):
        e = refusal(stream(0xE0002000, 0x80000101))
        self.assertIsNotNone(e)
        self.assertEqual(e.op, "needs_descriptor")
        self.assertIn("buffer_load_format_x", e.detail)

    def test_mtbuf_channel_layouts_outside_the_table_stay_refused(self):
        for name in ("10_11_11_UNORM", "11_11_10_UNORM", "32_32_32_FLOAT"):
            e = refusal(stream(typed_word(fmt_id(name)), 0x80000404))
            self.assertIsNotNone(e, name)
            self.assertEqual(e.op, "mtbuf_layout_" + name)

    def test_mtbuf_stores_and_missing_offset_enable_stay_refused(self):
        self.assertEqual(refusal(stream(typed_word(fmt_id("8_8_8_8_UNORM"), 4), 0x80000404)).op,
                         "tbuffer_store_format_x")
        self.assertEqual(refusal(stream(typed_word(fmt_id("8_8_8_8_UNORM"), 0, offen=False), 0x80000404)).op,
                         "mtbuf_no_offen")

    def test_d16_reads_are_refused_instead_of_lifted_as_32_bit(self):
        e = refusal(stream(typed_word(fmt_id("8_8_8_8_UNORM"), 8), 0x80000404 | (1 << 21)))
        self.assertEqual(e.op, "tbuffer_load_format_d16_x")
        self.assertIn("d16", e.detail)


class TypedFetchModelTest(unittest.TestCase):
    def hlsl(self, fmt, op=0):
        lifter, ins = lift.lift_function(stream(typed_word(fmt, op), 0x80000404), "ms", None)
        return lifter.render()

    def test_each_number_format_emits_its_conversion(self):
        self.assertIn("v4 = mtb_unorm((_ldb(a1 + 0u) & 0xFFu), 255u, 16843009u, 1u);", self.hlsl(fmt_id("8_8_8_8_UNORM")))
        self.assertIn("v4 = mtb_snorm(mtb_sx(", self.hlsl(fmt_id("16_SNORM")))
        self.assertIn("v4 = mtb_uscale(", self.hlsl(fmt_id("8_USCALED")))
        self.assertIn("v4 = mtb_sscale(mtb_sx(", self.hlsl(fmt_id("8_SSCALED")))
        self.assertIn("v4 = (_ldb(a1 + 0u) & 0xFFu);", self.hlsl(fmt_id("8_8_8_8_UINT")))
        self.assertIn("v4 = mtb_sx(", self.hlsl(fmt_id("16_16_16_16_SINT")))
        self.assertIn("v4 = asuint(f16tof32(", self.hlsl(fmt_id("16_FLOAT")))
        self.assertIn("v4 = (((_ldb(a1 + 0u) | (_ldb(a1 + 1u) << 8u)) | (_ldb(a1 + 2u) << 16u)) | (_ldb(a1 + 3u) << 24u));",
                      self.hlsl(fmt_id("32_FLOAT")))

    def test_the_packed_layouts_take_their_channels_from_the_low_bits(self):
        self.assertIn("mtb_unorm(((_ldb(a1 + 0u) | (_ldb(a1 + 1u) << 8u)) & 0x3FFu), 1023u, ",
                      self.hlsl(fmt_id("2_10_10_10_UNORM")))
        self.assertIn("(_ldb(a1 + 0u) & 0x3u), 3u, ", self.hlsl(fmt_id("10_10_10_2_UNORM")))

    def test_missing_components_read_as_zero_and_alpha_as_one(self):
        self.assertIn("v7 = 0x3F800000u;", self.hlsl(fmt_id("8_8_UNORM"), 3))
        self.assertIn("v7 = 1u;", self.hlsl(fmt_id("8_8_UINT"), 3))
        self.assertIn("v6 = 0u;", self.hlsl(fmt_id("8_8_UNORM"), 3))


MTBUF_GOLDEN_FORMATS = (
    "8_UNORM", "8_SNORM", "8_USCALED", "8_SSCALED", "8_UINT", "8_SINT", "16_UNORM", "16_SNORM", "16_USCALED",
    "16_SSCALED", "16_UINT", "16_SINT", "16_FLOAT", "8_8_UNORM", "8_8_SNORM", "8_8_USCALED", "8_8_SSCALED",
    "8_8_UINT", "8_8_SINT", "32_UINT", "32_SINT", "32_FLOAT", "16_16_UNORM", "16_16_SNORM", "16_16_USCALED",
    "16_16_SSCALED", "16_16_UINT", "16_16_SINT", "16_16_FLOAT", "10_11_11_UNORM", "10_11_11_SNORM",
    "10_11_11_USCALED", "10_11_11_SSCALED", "10_11_11_UINT", "10_11_11_SINT", "10_11_11_FLOAT", "11_11_10_UNORM",
    "11_11_10_SNORM", "11_11_10_USCALED", "11_11_10_SSCALED", "11_11_10_UINT", "11_11_10_SINT", "11_11_10_FLOAT",
    "10_10_10_2_UNORM", "10_10_10_2_SNORM", "10_10_10_2_USCALED", "10_10_10_2_SSCALED", "10_10_10_2_UINT",
    "10_10_10_2_SINT", "2_10_10_10_UNORM", "2_10_10_10_SNORM", "2_10_10_10_USCALED", "2_10_10_10_SSCALED",
    "2_10_10_10_UINT", "2_10_10_10_SINT", "8_8_8_8_UNORM", "8_8_8_8_SNORM", "8_8_8_8_USCALED", "8_8_8_8_SSCALED",
    "8_8_8_8_UINT", "8_8_8_8_SINT", "32_32_UINT", "32_32_SINT", "32_32_FLOAT", "16_16_16_16_UNORM",
    "16_16_16_16_SNORM", "16_16_16_16_USCALED", "16_16_16_16_SSCALED", "16_16_16_16_UINT", "16_16_16_16_SINT",
    "16_16_16_16_FLOAT", "32_32_32_UINT", "32_32_32_SINT", "32_32_32_FLOAT", "32_32_32_32_UINT", "32_32_32_32_SINT",
    "32_32_32_32_FLOAT")


class MtbufGoldenTableTest(unittest.TestCase):
    def test_the_table_is_the_llvm_mc_one_id_by_id(self):
        self.assertEqual(sorted(amdgcn.MTBUF_FORMATS), list(range(1, 78)))
        for fmt, name in enumerate(MTBUF_GOLDEN_FORMATS, 1):
            self.assertEqual(amdgcn.MTBUF_FORMATS[fmt], name, fmt)

    def test_ids_outside_the_table_are_invalid(self):
        for fmt in (0, 78, 100, 127):
            self.assertNotIn(fmt, amdgcn.MTBUF_FORMATS)
            self.assertEqual(amdgcn.mtbuf_spec(fmt), (None, None, None))

    def test_d16_opcodes_are_the_same_instruction_plus_word1_bit_21(self):
        for op in range(8, 16):
            words = [(0xE8081000 & ~(0x7 << 16)) | ((op & 0x7) << 16), 0x80000D04 | (((op >> 3) & 1) << 21)]
            ins = amdgcn.decode_at(words, 0)
            self.assertEqual(ins.opcode, op, hex(words[0]))
            self.assertEqual(ins.name, amdgcn.MTBUF_OPS[op])
            self.assertEqual(refusal(stream(*words)).op, amdgcn.MTBUF_OPS[op])


if __name__ == "__main__":
    unittest.main()
