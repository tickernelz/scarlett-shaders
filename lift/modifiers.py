"""VOP3 input and output modifiers: one definition rendered as HLSL text and as ISA bits."""

import math
import struct

from .tables import Unsupported

OMOD = (1.0, 2.0, 4.0, 0.5)


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def f32bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def uses_c(spec):
    text = spec[0]
    return any(ch == "c" and (i + 1 == len(text) or not (text[i + 1].isalnum() or text[i + 1] == "_"))
               and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
               for i, ch in enumerate(text))


def template_letters(text):
    found = set()
    for i, ch in enumerate(text):
        if ch in "abcd" and (i + 1 == len(text) or not (text[i + 1].isalnum() or text[i + 1] == "_")) \
                and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            found.add(ch)
    return found


def any_set(fields):
    return bool(fields["omod"] or fields["clamp"] or any(fields["neg"]) or any(fields["abs"]) or any(fields["op_sel"]))


def check(fields, offset, kind, sources=(1, 1, 1), result=True):
    if any(fields["op_sel"]):
        raise Unsupported("vop3_op_sel", offset, "op_sel=%s" % (fields["op_sel"],))
    for k in range(3):
        if (fields["neg"][k] or fields["abs"][k]) and not sources[k]:
            raise Unsupported("vop3_modifier_src%d" % k, offset, "neg=%s abs=%s" % (fields["neg"], fields["abs"]))
    if (fields["omod"] or fields["clamp"]) and kind != "f":
        raise Unsupported("vop3_modifier_int", offset, "omod=%d clamp=%s kind=%s" % (fields["omod"], fields["clamp"], kind))
    if (fields["omod"] or fields["clamp"]) and not result:
        raise Unsupported("vop3_modifier_mask_dst", offset, "omod=%d clamp=%s" % (fields["omod"], fields["clamp"]))
    return (fields["omod"], fields["clamp"])


def hlsl_source(text, neg, ab):
    value = "asfloat(%s)" % text
    if ab:
        value = "abs(%s)" % value
    if neg:
        value = "-%s" % value
    return "asuint(%s)" % value


def bits_source(bits, neg, ab):
    if ab:
        bits &= 0x7FFFFFFF
    if neg:
        bits ^= 0x80000000
    return bits & 0xFFFFFFFF


def hlsl_result(expr, omod, clamp):
    if omod:
        expr = "(%s * %r)" % (expr, OMOD[omod])
    if clamp:
        expr = "min(max(%s, 0.0), 1.0)" % expr
    return expr


def bits_result(bits, omod, clamp):
    if omod:
        bits = f32bits(f32(bits) * OMOD[omod])
    if clamp:
        value = f32(bits)
        bits = f32bits(0.0 if math.isnan(value) else min(max(value, 0.0), 1.0))
    return bits
