"""CPU evaluation of lifted HLSL: an expression interpreter over the emitted statements, plus the ISA reference per op."""

import math
import re
from fractions import Fraction
import struct

from lift.tables import Unsupported

FTZ_KEY = "__ftz"
FLUSH = True


def set_flush(on):
    global FLUSH
    FLUSH = bool(on)


def ftz_of(value):
    return FLUSH if value is None else bool(value)


def to_frac(x):
    b = u32(x)
    sign = -1 if b >> 31 else 1
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if e == 0:
        return Fraction(sign * m, 1 << 149)
    return Fraction(sign * (m | 0x800000), 1) * Fraction(2) ** (e - 150)


def from_frac(fr):
    if fr == 0:
        return 0
    sign = 0x80000000 if fr < 0 else 0
    fr = abs(fr)
    e = fr.numerator.bit_length() - fr.denominator.bit_length()
    while Fraction(2) ** e > fr:
        e -= 1
    while Fraction(2) ** (e + 1) <= fr:
        e += 1
    if e >= 128:
        return sign | 0x7F800000
    if e >= -126:
        scaled = fr / Fraction(2) ** (e - 23)
        q, r = divmod(scaled.numerator, scaled.denominator)
        if 2 * r > scaled.denominator or (2 * r == scaled.denominator and q & 1):
            q += 1
        if q == (1 << 24):
            q >>= 1
            e += 1
            if e >= 128:
                return sign | 0x7F800000
        return sign | ((e + 127) << 23) | (q - (1 << 23))
    scaled = fr / Fraction(2) ** (-149)
    q, r = divmod(scaled.numerator, scaled.denominator)
    if 2 * r > scaled.denominator or (2 * r == scaled.denominator and q & 1):
        q += 1
    if q >= (1 << 23):
        return sign | (1 << 23)
    return sign | q


def fma_float(a, b, c, ftz=None):
    ftz = ftz_of(ftz)
    fa, fb, fc = flushed(f32(a), ftz), flushed(f32(b), ftz), flushed(f32(c), ftz)
    for value in (fa, fb, fc):
        if math.isnan(value):
            return f32(0x7FC00000 | (f32bits(value) & 0x80000000))
    if math.isinf(fa) or math.isinf(fb):
        if fa == 0.0 or fb == 0.0:
            return f32(0xFFC00000)
        sgn = math.copysign(1.0, fa) * math.copysign(1.0, fb)
        if math.isinf(fc) and math.copysign(1.0, fc) != sgn:
            return f32(0xFFC00000)
        return math.inf if sgn > 0 else -math.inf
    if math.isinf(fc):
        return fc
    res = to_frac(f32bits(fa)) * to_frac(f32bits(fb)) + to_frac(f32bits(fc))
    if res == 0:
        product_zero = (fa == 0.0 or fb == 0.0)
        product_negative = math.copysign(1.0, fa) * math.copysign(1.0, fb) < 0.0
        if product_zero and product_negative and math.copysign(1.0, fc) < 0.0:
            return -0.0
        return 0.0
    return f32(flush_denormal_bits(from_frac(res), ftz))


def same_bits(want, got):
    if want == got:
        return True
    if want is None or got is None:
        return False
    return (want & 0x7F800000) == 0x7F800000 and (want & 0x007FFFFF) != 0 and \
           (got & 0x7F800000) == 0x7F800000 and (got & 0x007FFFFF) != 0


def u32(x):
    if isinstance(x, float):
        return f32bits(x)
    return int(x) & 0xFFFFFFFF


def bit_operand(value, op):
    """A raw-bit operator needs an integer-tagged operand; a float one is refused, never converted."""
    if isinstance(value, float):
        raise Unsupported("hlsl_bitop_float", 0, op)
    return int(value)


def i32(x):
    x = u32(x)
    return x - (1 << 32) if x & 0x80000000 else x


def f32bits(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def f32(x):
    if isinstance(x, float):
        return x
    return struct.unpack("<f", struct.pack("<I", u32(x)))[0]


def flushed(x, ftz=None):
    if not ftz_of(ftz):
        return x
    b = f32bits(x)
    if (b & 0x7F800000) == 0 and (b & 0x7FFFFF):
        return math.copysign(0.0, x)
    return x


bits = f32bits
mad = lambda a, b, c: f32bits(f32(a) * f32(b) + f32(c))


def i2f(x):
    return f32bits(float(i32(x)))


def u2f(x):
    return f32bits(float(u32(x)))


def f2i(x, ftz=None):
    v = flushed(f32(x), ftz)
    if math.isnan(v):
        return 0
    if v <= -2147483649.0:
        return 0x80000000
    if v >= 2147483648.0:
        return 0x7FFFFFFF
    return u32(int(v))


def f2u(x, ftz=None):
    v = flushed(f32(x), ftz)
    if math.isnan(v) or v <= 0.0:
        return 0
    if v >= 4294967296.0:
        return 0xFFFFFFFF
    return u32(int(v))


def f16_round(x):
    b = f32bits(x)
    sign = (b >> 16) & 0x8000
    exp = ((b >> 23) & 0xFF) - 127 + 15
    mant = b & 0x7FFFFF
    if ((b >> 23) & 0xFF) == 0xFF:
        return sign | 0x7C00 | (0x200 if mant else 0)
    if exp >= 0x1F:
        return sign | 0x7BFF
    if exp <= 0:
        if exp < -10:
            return sign
        mant |= 0x800000
        shift = 14 - exp
        r = mant >> shift
        rem = mant & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (r & 1)):
            r += 1
        return sign | r
    r = (exp << 10) | (mant >> 13)
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (r & 1)):
        r += 1
    if r >= 0x7C00:
        r = 0x7BFF
    return sign | r


def f16_to_f32(h):
    h &= 0xFFFF
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            return sign
        e = -1
        while not (mant & 0x400):
            mant <<= 1
            e += 1
        mant &= 0x3FF
        return sign | ((127 - 15 - e) << 23) | (mant << 13)
    if exp == 0x1F:
        return sign | 0x7F800000 | (mant << 13)
    return sign | ((exp - 15 + 127) << 23) | (mant << 13)


def flush_denormal_bits(b, ftz=None):
    b = u32(b)
    if not ftz_of(ftz):
        return b
    return (b & 0x80000000) if (b & 0x7F800000) == 0 else b


def rcp(x):
    v = f32(flush_denormal_bits(u32(x), True))
    if math.isnan(v):
        return (u32(x) & 0x80000000) | 0x7FC00000
    if v == 0.0:
        return 0x7F800000 if math.copysign(1, v) > 0 else 0xFF800000
    if math.isinf(v):
        return 0 if v > 0 else 0x80000000
    return flush_denormal_bits(f32bits(1.0 / v), True)


def rcp_iflag(x):
    b = u32(x)
    if (b & 0x7F800000) == 0:
        b &= 0x80000000
    return rcp(b)


def rsq(x):
    v = f32(flush_denormal_bits(u32(x), True))
    if math.isnan(v):
        return (u32(x) & 0x80000000) | 0x7FC00000
    if v < 0.0:
        return 0xFFC00000
    if v == 0.0:
        return 0x7F800000
    if math.isinf(v):
        return 0
    return flush_denormal_bits(f32bits(1.0 / math.sqrt(v)), True)


def sqrt_(x):
    v = f32(flush_denormal_bits(u32(x), True))
    if math.isnan(v):
        return (u32(x) & 0x80000000) | 0x7FC00000
    if v < 0.0:
        return 0xFFC00000
    return flush_denormal_bits(f32bits(math.sqrt(v)), True)


def funnelshift_r(lo, hi, s):
    sh = s & 31
    return u32(lo) if sh == 0 else u32(((u32(hi) << (32 - sh)) | (u32(lo) >> sh)))


def bfe(src, off, ln):
    off &= 31
    if ln >= 32:
        return u32(src) if off == 0 else (u32(src) >> off)
    return (u32(src) >> off) & ((1 << ln) - 1)


def bfe_i(src, off, ln):
    off &= 31
    if ln == 0:
        return 0
    v = (u32(src) >> off) & ((1 << ln) - 1) if off else u32(src) & ((1 << ln) - 1)
    if v & (1 << (ln - 1)):
        v -= (1 << ln)
    return u32(v)


def bfi(src0, src1, src2):
    return (u32(src0) & u32(src2)) | (u32(src1) & ~u32(src2) & 0xFFFFFFFF)


def class_f32(a, b):
    a = u32(a)
    b = u32(b)
    e = (a >> 23) & 0xFF
    m = a & 0x7FFFFF
    s = a >> 31
    if e == 0xFF:
        bit = 1 if (m >> 22) & 1 else 0 if m else 2 if s else 9
    elif e == 0:
        bit = (4 if s else 7) if m else (5 if s else 6)
    else:
        bit = 3 if s else 8
    return (1 << bit) & b


def med3(a, b, c, ftz=None):
    fa, fb, fc = flushed(f32(a), ftz), flushed(f32(b), ftz), flushed(f32(c), ftz)
    return f32bits(max(min(fa, fb), min(max(fa, fb), fc)))


def dot2c(a, b):
    ax, ay = f32(f16_to_f32(a)), f32(f16_to_f32(a >> 16))
    bx, by = f32(f16_to_f32(b)), f32(f16_to_f32(b >> 16))
    return f32bits(ax * bx + ay * by)


def unpack_i8(v):
    v = u32(v)
    return [i32((v & 0xFF) << 24), i32(((v >> 8) & 0xFF) << 24), i32(((v >> 16) & 0xFF) << 24), i32(v & 0xFF000000)]


def dot4c(a, b):
    return u32(sum(x * y for x, y in zip(unpack_i8(a), unpack_i8(b))))


def mulhi(a, b):
    return u32((u32(a) * u32(b)) >> 32)


def mulhi_i(a, b):
    return u32((i32(a) * i32(b)) >> 32)


def mul_u24(a, b):
    return u32((u32(a) & 0xFFFFFF) * (u32(b) & 0xFFFFFF))


def i24_value(x):
    return i32((u32(x) & 0xFFFFFF) | (0xFF000000 if u32(x) & 0x800000 else 0))


def mul_i24(a, b):
    return u32(i24_value(a) * i24_value(b))


def mulhi_u24(a, b):
    return mulhi(u32(a) & 0xFFFFFF, u32(b) & 0xFFFFFF)


def mulhi_i24(a, b):
    sa = i32((u32(a) & 0xFFFFFF) | (0xFF000000 if u32(a) & 0x800000 else 0))
    sb = i32((u32(b) & 0xFFFFFF) | (0xFF000000 if u32(b) & 0x800000 else 0))
    return u32((sa * sb) >> 32)


def firstbithigh(x):
    x = u32(x)
    return 32 - x.bit_length() if x else 0


def firstbitlow(x):
    x = u32(x)
    return (x & -x).bit_length() - 1 if x else 32


def reversebits(x):
    return u32(int(format(u32(x), "032b")[::-1], 2))


def hlsl_min(a, b):
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return min(a, b)


def hlsl_max(a, b):
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return max(a, b)


def sat(x, ftz=None):
    v = flushed(f32(x), ftz)
    if math.isnan(v):
        return 0
    return flush_denormal_bits(f32bits(min(max(v, 0.0), 1.0)), ftz)


class Interp(object):
    """Pratt parser over the HLSL subset the lifter emits; uint and float are tagged by Python type."""

    PREC = {"?": 1, "||": 2, "&&": 3, "|": 4, "^": 5, "&": 6, ("==", "!="): 7, ("<", ">", "<=", ">="): 8, ("<<", ">>"): 9, ("+", "-"): 10, ("*", "/"): 11}

    def __init__(self, env, ftz=None):
        self.env = env
        self.ftz = ftz_of(env.get(FTZ_KEY) if ftz is None else ftz)

    def lex(self, s):
        return re.findall(r"0x[0-9A-Fa-f]+u?|\d+\.\d+|\d+u?|[A-Za-z_]\w*|<<|>>|<=|>=|==|!=|&&|\|\||\.|[-+*/%&|^~!<>()?:,]", s)

    def parse(self, toks, pos, rbp=0):
        t = toks[pos]
        pos += 1
        if t == "(" and pos + 1 < len(toks) and toks[pos] in ("float", "uint", "int", "short") and toks[pos + 1] == ")":
            cast = toks[pos]
            pos += 2
            signed_cast = pos < len(toks) and toks[pos] == "asint"
            inner, pos = self.parse(toks, pos, 12)
            if cast == "float":
                v = inner if isinstance(inner, float) else (float(i32(inner)) if signed_cast else float(u32(inner)))
            elif cast == "short":
                v = u32(i32(u32(inner) << 16) >> 16)
            elif cast == "int":
                v = i32(f2i(f32bits(inner), self.ftz)) if isinstance(inner, float) else i32(inner)
            else:
                v = f2u(f32bits(inner), self.ftz) if isinstance(inner, float) else u32(inner)
        elif t == "(":
            v, pos = self.parse(toks, pos, 0)
            assert toks[pos] == ")"
            pos += 1
        elif t == "-":
            v, pos = self.parse(toks, pos, 12)
            v = -v
        elif t == "~":
            v, pos = self.parse(toks, pos, 12)
            v = u32(~bit_operand(v, "~"))
        elif t == "!":
            v, pos = self.parse(toks, pos, 12)
            v = 0 if truthy(v) else 1
        elif re.match(r"0x[0-9A-Fa-f]+u?$", t):
            v = int(t.rstrip("u"), 16)
        elif re.match(r"^\d+u?$", t):
            v = int(t.rstrip("u"))
        elif re.match(r"^\d+\.\d+$", t):
            v = float(t)
        elif t in self.env and pos < len(toks) and toks[pos] == "(":
            pos += 1
            args = []
            if toks[pos] != ")":
                while True:
                    a, pos = self.parse(toks, pos, 0)
                    args.append(a)
                    if toks[pos] == ",":
                        pos += 1
                        continue
                    break
            assert toks[pos] == ")"
            pos += 1
            v = self.call(t, args)
        elif t in self.env:
            v = self.env[t]
        else:
            raise ValueError("token " + t)
        while pos < len(toks) and toks[pos] == ".":
            member = toks[pos + 1]
            pos += 2
            if member in "xyzw":
                v = v["xyzw".index(member)]
            elif member in "rgba":
                v = v["rgba".index(member)]
            else:
                raise ValueError("member " + member)
        while pos < len(toks):
            op = toks[pos]
            if op == "?":
                if rbp >= 1:
                    break
                pos += 1
                a, pos = self.parse(toks, pos, 0)
                assert toks[pos] == ":"
                pos += 1
                b, pos = self.parse(toks, pos, 1)
                return (a if truthy(v) else b), pos
            prec = self.prec(op)
            if prec is None or prec <= rbp:
                break
            pos += 1
            rhs, pos = self.parse(toks, pos, prec)
            v = self.binop(op, v, rhs)
        return v, pos

    def prec(self, op):
        for k, p in self.PREC.items():
            if op == k or (isinstance(k, tuple) and op in k):
                return p
        return None

    def call(self, name, args):
        fn = self.env[name]
        return fn(*args)

    def binop(self, op, a, b):
        if op in ("&&",):
            return 1 if truthy(a) and truthy(b) else 0
        if op in ("||",):
            return 1 if truthy(a) or truthy(b) else 0
        if op in ("==", "!=", "<", ">", "<=", ">="):
            fa, fb = (f32(a), f32(b)) if isinstance(a, float) or isinstance(b, float) else (a, b)
            r = {"==": fa == fb, "!=": fa != fb, "<": fa < fb, ">": fa > fb, "<=": fa <= fb, ">=": fa >= fb}[op]
            return 1 if r else 0
        if op in ("<<", ">>", "&", "|", "^", "%"):
            a, b = bit_operand(a, op), bit_operand(b, op)
            return {"<<": lambda: u32(a << (b & 31)), ">>": lambda: u32(a >> (b & 31)), "&": lambda: u32(a & b),
                    "|": lambda: u32(a | b), "^": lambda: u32(a ^ b), "%": lambda: u32(a % b)}[op]()
        if isinstance(a, float) or isinstance(b, float):
            fa, fb = flushed(f32(a), self.ftz), flushed(f32(b), self.ftz)
            if op == "/":
                if fb == 0.0:
                    r = math.nan if fa == 0.0 or math.isnan(fa) else math.copysign(math.inf, fa) * math.copysign(1.0, fb)
                else:
                    r = fa / fb
                return 0x7FC00000 if math.isnan(r) else flush_denormal_bits(f32bits(r), self.ftz)
            r = {"+": fa + fb, "-": fa - fb, "*": fa * fb}[op]
            return flush_denormal_bits(f32bits(r), self.ftz)
        return u32({"+": a + b, "-": a - b, "*": a * b, "/": (a // b if b else 0xFFFFFFFF)}[op])

    def run(self, text):
        toks = self.lex(text)
        v, pos = self.parse(toks, 0, 0)
        assert pos == len(toks), (pos, len(toks), toks[pos:])
        return v

def truthy(v):
    return (v != 0)
