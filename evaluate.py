"""CPU evaluation of lifted HLSL: an expression interpreter over the emitted statements, plus the ISA reference per op."""
import math
import re
from fractions import Fraction
import struct
import sys

import amdgcn
import lift
import rpf9_shaders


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


def fma_float(a, b, c):
    fa, fb, fc = f32(a), f32(b), f32(c)
    for value in (fa, fb, fc):
        if math.isnan(value):
            return value
    if math.isinf(fa) or math.isinf(fb):
        if fa == 0.0 or fb == 0.0:
            return math.nan
        sgn = math.copysign(1.0, fa) * math.copysign(1.0, fb)
        if math.isinf(fc) and math.copysign(1.0, fc) != sgn:
            return math.nan
        return math.inf if sgn > 0 else -math.inf
    if math.isinf(fc):
        return fc
    return f32(from_frac(to_frac(f32bits(fa)) * to_frac(f32bits(fb)) + to_frac(f32bits(fc))))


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


bits = f32bits
mad = lambda a, b, c: f32bits(f32(a) * f32(b) + f32(c))


def i2f(x):
    return f32bits(float(i32(x)))


def u2f(x):
    return f32bits(float(u32(x)))


def f2i(x):
    v = f32(x)
    if math.isnan(v) or v < -2147483648.0:
        return 0x80000000
    if v >= 2147483648.0:
        return 0x7FFFFFFF
    return u32(int(v))


def f2u(x):
    v = f32(x)
    if math.isnan(v) or v >= 4294967296.0 or v < 0.0:
        return 0xFFFFFFFF
    return u32(int(v))


def f16_round(x):
    b = f32bits(x)
    sign = (b >> 16) & 0x8000
    exp = ((b >> 23) & 0xFF) - 127 + 15
    mant = b & 0x7FFFFF
    if ((b >> 23) & 0xFF) == 0xFF:
        return sign | 0x7C00 | (0x200 if mant else 0)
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
    r = ((mant >> 13) << 10) + ((exp & 0x1F) << 10) | 0
    r = (exp << 10) | (mant >> 13)
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (r & 1)):
        r += 1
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


def rcp(x):
    v = f32(x)
    if math.isnan(v):
        return 0x7FC00000
    if v == 0.0:
        return 0x7F800000 if math.copysign(1, v) > 0 else 0xFF800000
    if math.isinf(v):
        return 0 if v > 0 else 0x80000000
    return f32bits(1.0 / v)


def rsq(x):
    v = f32(x)
    if math.isnan(v) or v < 0.0:
        return 0x7FC00000
    if v == 0.0:
        return 0x7F800000
    if math.isinf(v):
        return 0
    return f32bits(1.0 / math.sqrt(v))


def sqrt_(x):
    v = f32(x)
    if math.isnan(v) or v < 0.0:
        return 0x7FC00000
    return f32bits(math.sqrt(v))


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


def med3(a, b, c):
    return f32bits(max(min(f32(a), f32(b)), min(max(f32(a), f32(b)), f32(c))))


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


def sat(x):
    v = f32(x)
    if math.isnan(v):
        return 0
    return f32bits(min(max(v, 0.0), 1.0))


class Interp(object):
    """Pratt parser over the HLSL subset the lifter emits; uint and float are tagged by Python type."""

    PREC = {"?": 1, "||": 2, "&&": 3, "|": 4, "^": 5, "&": 6, ("==", "!="): 7, ("<", ">", "<=", ">="): 8, ("<<", ">>"): 9, ("+", "-"): 10, ("*", "/"): 11}

    def __init__(self, env):
        self.env = env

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
                v = i32(f2i(f32bits(inner))) if isinstance(inner, float) else i32(inner)
            else:
                v = f2u(f32bits(inner)) if isinstance(inner, float) else u32(inner)
        elif t == "(":
            v, pos = self.parse(toks, pos, 0)
            assert toks[pos] == ")"
            pos += 1
        elif t == "-":
            v, pos = self.parse(toks, pos, 12)
            v = -v
        elif t == "~":
            v, pos = self.parse(toks, pos, 12)
            v = u32(~int(v))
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
            return {"<<": lambda: u32(int(a) << (int(b) & 31)), ">>": lambda: u32(int(a) >> (int(b) & 31)), "&": lambda: u32(int(a) & int(b)),
                    "|": lambda: u32(int(a) | int(b)), "^": lambda: u32(int(a) ^ int(b)), "%": lambda: u32(int(a) % int(b))}[op]()
        if isinstance(a, float) or isinstance(b, float):
            fa, fb = f32(a), f32(b)
            r = {"+": fa + fb, "-": fa - fb, "*": fa * fb, "/": (fa / fb if fb != 0.0 else math.copysign(math.inf, fa) * math.copysign(1.0, fb))}[op]
            return f32bits(r)
        return u32({"+": a + b, "-": a - b, "*": a * b, "/": (a // b if b else 0xFFFFFFFF)}[op])

    def run(self, text):
        toks = self.lex(text)
        v, pos = self.parse(toks, 0, 0)
        assert pos == len(toks), (pos, len(toks), toks[pos:])
        return v


def spec_args(spec):
    return {spec[i] for i in range(len(spec)) if spec[i] in "abcd"
            and (i + 1 == len(spec) or not (spec[i + 1].isalnum() or spec[i + 1] == "_"))
            and (i == 0 or not (spec[i - 1].isalnum() or spec[i - 1] == "_"))}


def truthy(v):
    return (v != 0)


PRELUDE_EVAL = {"mul_legacy", "mad_legacy"}


def prelude_functions():
    out = {}
    for m in re.finditer(r"^(?:float|uint|int) (\w+)\(([^)]*)\) \{ return ([^;]+); \}", lift.PRELUDE, re.M):
        name, params, expr = m.groups()
        decl = [(p.strip().split()[0], p.strip().split()[-1]) for p in params.split(",") if p.strip()]
        out[name] = (decl, expr)
    return out


def make_env():
    def F(fn):
        return lambda *a: fn(*[f32(x) for x in a])
    env = {
        "asuint": lambda x: bits(x) if isinstance(x, float) else u32(x),
        "scc": 0,
        "asfloat": f32, "asint": lambda x: i32(x),
        "min": lambda a, b: (f32bits(hlsl_min(f32(a), f32(b))) if isinstance(a, float) or isinstance(b, float) else u32(min(int(a), int(b)))),
        "max": lambda a, b: (f32bits(hlsl_max(f32(a), f32(b))) if isinstance(a, float) or isinstance(b, float) else u32(max(int(a), int(b)))),
        "abs": lambda x: (f32bits(abs(f32(x))) if isinstance(x, float) else u32(abs(i32(x)))),
        "sqrt": lambda x: f32bits(math.sqrt(x)) if x >= 0.0 else 0x7FC00000,
        "floor": F(lambda v: v if not math.isfinite(v) else float(math.floor(v))), "ceil": F(lambda v: v if not math.isfinite(v) else float(math.ceil(v))),
        "trunc": F(lambda v: v if not math.isfinite(v) else float(math.trunc(v))),
        "round": F(lambda v: v if not math.isfinite(v) else float(math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5))),
        "frac": F(lambda v: math.nan if not math.isfinite(v) else v - float(math.floor(v))),
        "exp2": F(lambda v: math.nan if math.isnan(v) else (2.0 ** v if -150 < v < 128 else (0.0 if v < 0 else math.inf))), "log2": F(lambda v: math.log2(v) if v > 0 else (-math.inf if v == 0 else math.nan)),
        "sin": F(lambda v: math.sin(v) if math.isfinite(v) else math.nan), "cos": F(lambda v: math.cos(v) if math.isfinite(v) else math.nan), "saturate": sat, "reversebits": reversebits,
        "firstbithigh": firstbithigh, "firstbitlow": firstbitlow,
        "f32tof16": f16_round, "f16tof32": f16_to_f32, "countbits": lambda x: bin(u32(x)).count("1"),
        "isnan": lambda x: 1 if math.isnan(f32(x)) else 0,
        "mulhi": mulhi, "mulhi_i": mulhi_i, "mul_u24": mul_u24, "mul_i24": mul_i24, "mulhi_u24": mulhi_u24, "mulhi_i24": mulhi_i24,
        "bfe": bfe, "bfe_i": bfe_i, "bfi": bfi,
        "med3": lambda a, b, c: f32bits(max(min(a, b), min(max(a, b), c))), "rcp": rcp, "rsqrt": rsq,
        "_ld": lambda a: mem_word(int(a)),
        "f16_rtz_pack": lambda a, b: f16_rtz_pack(f32(a), f32(b)),
        "_rc": lambda v, k: mix32((int(v) * 0xC2B2AE35 + int(k) * 0x27D4EB2F) & 0xFFFFFFFF),
        "f16topair": lambda v: [f16_to_f32(v & 0xFFFF), f16_to_f32(v >> 16)], "unpack_i8": unpack_i8,
        "dot2c": dot2c, "dot4c": dot4c, "f": f32,
        "funnelshift_r": funnelshift_r,
        "img_clamp": lambda x, n: img_clamp(int(x), u32(n)),
        "img_floor": lambda x: img_floor(f32(x)),
        "img_int": lambda x: img_int(f32(x)),
        "img_lerp": lambda a, b, t: f32bits(img_lerp(a, b, t)),
        "img_load2": lambda b, w, h, s, t, c: img_load2(b, u32(w), u32(h), s, t, u32(c)),
        "img_sample2": lambda b, w, h, s, t, c: img_sample2(b, u32(w), u32(h), s, t, u32(c)),
        "img_gather2": lambda b, w, h, s, t, c, k: img_gather2(b, u32(w), u32(h), s, t, u32(c), u32(k)),
        "mad": fma_float,
        "fma": fma_float,
        "dot": lambda a, b: f32bits(sum(f32(x) * f32(y) for x, y in zip(a, b))) if isinstance(a[0], int) is False else u32(sum(int(x) * int(y) for x, y in zip(a, b))),
    }
    for name, (decl, expr) in prelude_functions().items():
        if name not in PRELUDE_EVAL:
            continue
        def call(*values, env=env, decl=decl, expr=expr):
            scope = dict(env)
            for (kind, arg), value in zip(decl, values):
                scope[arg] = f32(value) if kind == "float" else u32(value)
            value = Interp(scope).run(expr)
            return bits(value) if isinstance(value, float) else value
        env[name] = call
    return env


def eval_statement(env, stmt):
    name, expr = stmt
    env[name] = Interp(env).run(expr)


EDGE = (0x100, 0x10000, 0xFFFFFFFF, 0x7F800000, 0x3F800000, 0x80000000, 0x00000001, 0x00FF00FF, 0x7F7FFFFF, 0x0000FFFF, 0x000000FF, 0xFF000000, 0x12345678, 0xDEADBEEF, 0x00000002, 0x01000000)


def f16_rtz(x):
    b = f32bits(x)
    s = (b >> 16) & 0x8000
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if e == 0xFF:
        return s | 0x7C00 | (0x200 if m else 0)
    x16 = e - 112
    if x16 >= 0x1F:
        return s | 0x7BFF
    if x16 <= 0:
        if x16 < -10:
            return s
        return s | ((m | 0x800000) >> (14 - x16))
    return s | (x16 << 10) | (m >> 13)


def f16_rtz_pack(a, b):
    return f16_rtz(f32(a)) | (f16_rtz(f32(b)) << 16)


INTERP_SEED = (0x3F800000, 0xBF800000, 0x00000001, 0x0000FFFF, 0x80000000, 0x7F7FFFFF, 0xFF7FFFFF,
               0x3C000000, 0x3F000000, 0x4B000000, 0x7F800000, 0xFF800000, 0x33000000, 0x0000F000,
               0x40000000, 0xC0000000)


def interp_value(lane, attr, chan):
    return INTERP_SEED[(lane * 4 + attr * 4 + chan) % len(INTERP_SEED)]


def mem_word(addr):
    return mix32((addr & 0xFFFFFFFC) * 0x9E3779B1)


def mix32(x):
    x = (x ^ (x >> 16)) * 0x7FEB352D & 0xFFFFFFFF
    x = (x ^ (x >> 15)) * 0x846CA68B & 0xFFFFFFFF
    return x ^ (x >> 16)


def f32r(x):
    return f32(f32bits(x))


def img_clamp(x, n):
    return 0 if x < 0 else (n - 1 if x >= n else x)


def img_floor(x):
    return 0.0 if (x != x or x > 1e9 or x < -1e9) else float(math.floor(x))


def img_int(x):
    return 0 if (x != x or x > 1e9 or x < -1e9) else int(x)


def img_word(base, w, h, x, y, c):
    return mem_word(u32(base) + (((y * w + x) << 4) + (c << 2)))


def img_lerp(a, b, t):
    return f32r(f32r(a) + f32r(f32r(f32r(b) - f32r(a)) * f32r(t)))


def img_load2(base, w, h, s, t, c):
    return img_word(base, w, h, img_clamp(img_int(f32r(s)), w), img_clamp(img_int(f32r(t)), h), c)


def img_sample2(base, w, h, s, t, c):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    fu = img_floor(u)
    fv = img_floor(v)
    x0 = img_clamp(img_int(fu), w)
    y0 = img_clamp(img_int(fv), h)
    x1 = img_clamp(img_int(f32r(fu + 1.0)), w)
    y1 = img_clamp(img_int(f32r(fv + 1.0)), h)
    t00 = f32(img_word(base, w, h, x0, y0, c))
    t10 = f32(img_word(base, w, h, x1, y0, c))
    t01 = f32(img_word(base, w, h, x0, y1, c))
    t11 = f32(img_word(base, w, h, x1, y1, c))
    return f32bits(img_lerp(img_lerp(t00, t10, f32r(u - fu)), img_lerp(t01, t11, f32r(u - fu)), f32r(v - fv)))


def img_gather2(base, w, h, s, t, c, k):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    xi = img_int(img_floor(u)) + (k & 1)
    yi = img_int(img_floor(v)) + ((k >> 1) & 1)
    return img_word(base, w, h, img_clamp(xi, w), img_clamp(yi, h), c)


class Mem(object):
    def __init__(self):
        self.w = {}

    def ld(self, a):
        a = u32(a) & 0xFFFFFFFC
        v = self.w.get(a)
        return mem_word(a) if v is None else v

    def st(self, a, v):
        self.w[u32(a) & 0xFFFFFFFC] = u32(v)


class Lds(object):
    def __init__(self):
        self.w = {}

    def ld(self, a):
        return self.w.get((u32(a) >> 2) & 4095, 0)

    def st(self, a, v):
        self.w[(u32(a) >> 2) & 4095] = u32(v)


def img_word_m(mem, base, w, h, x, y, c):
    return mem.ld(u32(base) + (((u32(y) * w + u32(x)) << 4) + (u32(c) << 2)))


def img_load2m(mem, base, w, h, s, t, c):
    return img_word_m(mem, base, w, h, img_clamp(img_int(f32r(s)), w), img_clamp(img_int(f32r(t)), h), c)


def img_sample2m(mem, base, w, h, s, t, c):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    fu = img_floor(u)
    fv = img_floor(v)
    x0 = img_clamp(img_int(fu), w)
    y0 = img_clamp(img_int(fv), h)
    x1 = img_clamp(img_int(f32r(fu + 1.0)), w)
    y1 = img_clamp(img_int(f32r(fv + 1.0)), h)
    t00 = f32(img_word_m(mem, base, w, h, x0, y0, c))
    t10 = f32(img_word_m(mem, base, w, h, x1, y0, c))
    t01 = f32(img_word_m(mem, base, w, h, x0, y1, c))
    t11 = f32(img_word_m(mem, base, w, h, x1, y1, c))
    return f32bits(img_lerp(img_lerp(t00, t10, f32r(u - fu)), img_lerp(t01, t11, f32r(u - fu)), f32r(v - fv)))


def img_gather2m(mem, base, w, h, s, t, c, k):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    xi = img_int(img_floor(u)) + (k & 1)
    yi = img_int(img_floor(v)) + ((k >> 1) & 1)
    return img_word_m(mem, base, w, h, img_clamp(xi, w), img_clamp(yi, h), c)


def img_addr2(base, w, h, x, y, c):
    return u32(base + (((u32(y) * w + u32(x)) << 4) + (u32(c) << 2)))


def img_addr3(base, w, h, z, x, y, c):
    return u32(base + ((((u32(z) * h + u32(y)) * w + u32(x)) << 4) + (u32(c) << 2)))


def img_word3(mem, base, w, h, z, x, y, c):
    return mem.ld(img_addr3(base, w, h, z, x, y, c))


def img_load3(mem, base, w, h, z, s, t, c):
    return img_word3(mem, base, w, h, z, img_clamp(img_int(f32r(s)), w), img_clamp(img_int(f32r(t)), h), c)


def img_sample3(mem, base, w, h, z, s, t, c):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    fu = img_floor(u)
    fv = img_floor(v)
    x0 = img_clamp(img_int(fu), w)
    y0 = img_clamp(img_int(fv), h)
    x1 = img_clamp(img_int(f32r(fu + 1.0)), w)
    y1 = img_clamp(img_int(f32r(fv + 1.0)), h)
    t00 = f32(img_word3(mem, base, w, h, z, x0, y0, c))
    t10 = f32(img_word3(mem, base, w, h, z, x1, y0, c))
    t01 = f32(img_word3(mem, base, w, h, z, x0, y1, c))
    t11 = f32(img_word3(mem, base, w, h, z, x1, y1, c))
    return f32bits(img_lerp(img_lerp(t00, t10, f32r(u - fu)), img_lerp(t01, t11, f32r(u - fu)), f32r(v - fv)))


def img_gather3(mem, base, w, h, z, s, t, c, k):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    xi = img_int(img_floor(u)) + (k & 1)
    yi = img_int(img_floor(v)) + ((k >> 1) & 1)
    return img_word3(mem, base, w, h, z, img_clamp(xi, w), img_clamp(yi, h), c)


def lane_regs(lane, key=None):
    vid = lane if lane < len(EDGE) + 0 and lane < 8 else EDGE[lane - 8]
    if key is None:
        key = vid
    vgpr = {0: vid}
    for k in range(1, 104):
        vgpr[k] = mix32(lane * 0x9E3779B1 + k * 0x85EBCA6B)
    for k in range(1, 8):
        vgpr[k] = EDGE[(lane + k) % len(EDGE)]
    sgpr = {k: mix32((key * 0xC2B2AE35 + k * 0x27D4EB2F) & 0xFFFFFFFF) for k in range(0, 106)}
    return vid, vgpr, sgpr, mix32(lane * 0x165667B1) & 1


def tid_of(lane, numthreads):
    nx, ny, nz = numthreads
    return (lane % nx, (lane // nx) % ny, lane // (nx * ny))


def cs_regs(lane, numthreads, gid, key=0, layout=None):
    user, group_regs, tidig = layout if layout is not None else lift.cs_layout(None)
    vgpr = {k: 0 for k in range(0, 104)}
    tid = tid_of(lane, numthreads)
    for k in range(min(tidig, 3)):
        vgpr[k] = tid[k]
    sgpr = {k: mix32((key * 0xC2B2AE35 + k * 0x27D4EB2F) & 0xFFFFFFFF) for k in range(0, 106)}
    for k, reg in enumerate(group_regs):
        sgpr[reg] = gid[k]
    return vgpr, sgpr, 0


def render_env(text, lane):
    env = make_env()
    vid, vgpr, sgpr, vcc = lane_regs(lane)
    env.update({"vcc_lo": vcc, "exec_lo": 0xFFFFFFFF, "scc": 0, "vid": vid})
    env.update({"v%d" % k: v for k, v in vgpr.items() if k})
    env.update({"s%d" % k: v for k, v in sgpr.items()})
    entry = re.search(r"^(?:VSOut|PSOut) \w+\(([^)]*)\)", text, re.M)
    for m in re.finditer(r"\bin(\d+) :", entry.group(1)):
        idx = int(m.group(1))
        env["in%d" % idx] = tuple(f32(interp_value(lane, idx, c)) for c in range(4))
    out = {}
    exec_nodes(parse_block(entry_lines(text, entry), 0)[0], env, out)
    return out


def entry_lines(text, entry):
    lines = []
    for line in text[text.index("{", entry.start()) + 1:].splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "}" or line.endswith("{"):
            lines.append(line)
            continue
        for part in line.split(";"):
            part = part.strip()
            if part:
                lines.append(part)
    return lines


def cs_env(lane, numthreads, gid, key, mem, lds, swz=None, layout=None):
    env = make_env()
    vgpr, sgpr, vcc = cs_regs(lane, numthreads, gid, key, layout)
    env.update({"vcc_lo": vcc, "exec_lo": 0xFFFFFFFF, "scc": 0})
    env.update({"v%d" % k: v for k, v in vgpr.items() if k})
    env.update({"s%d" % k: v for k, v in sgpr.items()})
    env["tid"] = tid_of(lane, numthreads)
    env["gid"] = tuple(gid)
    env["_ld"] = lambda a: mem.ld(u32(a))
    env["_st"] = lambda a, v: mem.st(u32(a), u32(v))
    env["_lds"] = lambda a: lds.ld(u32(a))
    env["_sts"] = lambda a, v: lds.st(u32(a), u32(v))
    env["_bar"] = lambda: 0
    if swz is not None:
        env["_sput"] = lambda i, v: swz.st((u32(i) & 255) << 2, u32(v))
        env["_sget"] = lambda i: swz.ld((u32(i) & 255) << 2)
    env["img_addr2"] = img_addr2
    env["img_addr3"] = img_addr3
    env["img_word"] = lambda base, w, h, x, y, c: mem.ld(img_addr2(base, w, h, x, y, c))
    env["img_load2"] = lambda b, w, h, st, t, c: img_load2m(mem, b, u32(w), u32(h), st, t, u32(c))
    env["img_sample2"] = lambda b, w, h, st, t, c: img_sample2m(mem, b, u32(w), u32(h), st, t, u32(c))
    env["img_gather2"] = lambda b, w, h, st, t, c, k: img_gather2m(mem, b, u32(w), u32(h), st, t, u32(c), u32(k))
    env["img_word3"] = lambda base, w, h, z, x, y, c: mem.ld(img_addr3(base, u32(w), u32(h), u32(z), u32(x), u32(y), u32(c)))
    env["img_load3"] = lambda b, w, h, z, st, t, c: img_load3(mem, b, u32(w), u32(h), u32(z), st, t, u32(c))
    env["img_sample3"] = lambda b, w, h, z, st, t, c: img_sample3(mem, b, u32(w), u32(h), u32(z), st, t, u32(c))
    env["img_gather3"] = lambda b, w, h, z, st, t, c, k: img_gather3(mem, b, u32(w), u32(h), u32(z), st, t, u32(c), u32(k))
    return env


def run_hlsl_cs(text, numthreads, gid, key, mem, lds, layout=None):
    entry = re.search(r"^\[numthreads[^\]]*\]\s*void \w+\(([^)]*)\)", text, re.M)
    segments = [[]]
    depth = 0
    for line in entry_lines(text, entry):
        if line == "_bar()":
            if depth:
                raise lift.Unsupported("cs_nested_barrier", 0)
            segments.append([])
            continue
        if line.endswith("{"):
            depth += 1
        elif line == "}":
            depth -= 1
        segments[-1].append(line)
    threads = numthreads[0] * numthreads[1] * numthreads[2]
    swz = Lds()
    envs = [cs_env(lane, numthreads, gid, key, mem, lds, swz, layout) for lane in range(threads)]
    gone = set()
    for segment in segments:
        nodes = parse_block(segment, 0)[0]
        for lane, env in enumerate(envs):
            if lane in gone:
                continue
            if exec_nodes(nodes, env, {}) == "return":
                gone.add(lane)


def parse_block(lines, pos):
    nodes = []
    while pos < len(lines):
        line = lines[pos]
        if line == "}":
            return nodes, pos + 1
        if line.startswith("} else"):
            return nodes, pos
        if line.startswith("while (") and line.endswith("{"):
            cond = line[line.index("(") + 1:line.rindex(")")].strip()
            body, pos = parse_block(lines, pos + 1)
            nodes.append(("while", cond, body))
            continue
        if line.startswith("if (") and line.endswith("{"):
            cond = line[line.index("(") + 1:line.rindex(")")].strip()
            body, pos = parse_block(lines, pos + 1)
            node = ("if", cond, body, [])
            head = node
            while pos < len(lines) and lines[pos].startswith("} else"):
                tail = lines[pos]
                if tail == "} else {":
                    other, pos = parse_block(lines, pos + 1)
                    head[3].extend(other)
                    break
                rest = tail[tail.index("else") + 4:].strip()
                body, pos = parse_block(lines, pos + 1)
                nxt = ("if", rest[rest.index("(") + 1:rest.rindex(")")].strip(), body, [])
                head[3].append(nxt)
                head = nxt
            nodes.append(node)
            continue
        nodes.append(("stmt", line))
        pos += 1
    return nodes, pos


def cond_value(env, cond):
    if cond in ("true", "1u", "1"):
        return True
    return bool(Interp(env).run(cond))


def exec_nodes(nodes, env, out):
    for node in nodes:
        if node[0] == "stmt":
            text = node[1]
            if text == "break":
                return "break"
            if text == "return":
                return "return"
            if text == "continue":
                return "continue"
            m = re.match(r"^uint (\w+) = (.*)$", text)
            if m:
                eval_statement(env, (m.group(1), m.group(2)))
                steps = env.get("__steps", 0) + 1
                if steps > STEP_CAP:
                    raise lift.Unsupported("hlsl_step_cap", 0)
                env["__steps"] = steps
                continue
            if re.match(r"^[A-Za-z_]\w*\(", text) and text.split("(", 1)[0] in env:
                Interp(env).run(text)
                continue
            m = re.match(r"^([A-Za-z_]\w*) = (.*)$", text)
            if m:
                eval_statement(env, (m.group(1), m.group(2)))
                continue
            m = re.match(r"^o\.(\w+) = float4\((.*)\)$", text)
            if m:
                out[m.group(1)] = [Interp(env).run(c) for c in re.findall(r"[^,]+", m.group(2))]
            continue
        if node[0] == "if":
            branch = node[2] if cond_value(env, node[1]) else node[3]
            if branch:
                signal = exec_nodes(branch, env, out)
                if signal:
                    return signal
            continue
        rounds = 0
        while cond_value(env, node[1]):
            signal = exec_nodes(node[2], env, out)
            if signal == "break":
                break
            rounds += 1
            if rounds > STEP_CAP:
                raise lift.Unsupported("hlsl_loop_cap", 0)
    return None


STEP_CAP = 1000000


class Isa(object):
    """Reference semantics per op (vectors.REF, from the RDNA2 ISA) driven by the decoder's operands."""

    def __init__(self, ins, lane, key=None, regs=None, mem=None, lds=None):
        self.lane = lane
        if regs is None:
            vid, self.v, self.s, self.vcc = lane_regs(lane, key)
            self.v[0] = vid
        else:
            self.v, self.s, self.vcc = regs
        self.mem = mem
        self.lds = lds
        self.ins = ins
        self.out = {}
        self.exec_lo = 0xFFFFFFFF
        self.exec_hi = 0

    def val(self, op):
        if op.kind in ("vgpr", "sgpr"):
            return (self.v if op.kind == "vgpr" else self.s).get(op.value, 0)
        if op.kind == "literal":
            return op.value
        if op.kind == "iconst":
            return u32(op.value)
        if op.kind == "fconst":
            return f32bits(op.value)
        if op.kind == "vcc_lo":
            return self.vcc
        raise lift.Unsupported("eval-" + op.kind, 0)

    def ssrc(self, raw, literal):
        if raw == 255:
            return u32(literal if literal is not None else 0)
        if raw == 106:
            return self.vcc
        if raw in (107, 124, 126, 127):
            return 0
        if 128 <= raw <= 192:
            return raw - 128
        if 193 <= raw <= 208:
            return u32(192 - raw)
        if raw >= 240:
            return f32bits(lift.amdgcn.inline_const(raw))
        return self.s.get(raw, 0)

    def ssrc64(self, raw, literal, literal_hi):
        if raw == 255:
            return u32(literal or 0), u32(literal_hi or 0)
        if raw == 106:
            return self.vcc, 0
        if raw == 126:
            return self.exec_lo, self.exec_hi
        if raw in (107, 124, 127):
            return 0, 0
        if raw >= 128:
            return self.ssrc(raw, literal), 0
        return self.s.get(raw, 0), self.s.get(raw + 1, 0)

    def sop2_b64(self, n, f):
        a_lo, a_hi = self.ssrc64(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
        b_lo, b_hi = self.ssrc64(f["ssrc1"], f.get("literal"), f.get("literal_hi"))
        dst = f["sdst"]
        if n == "s_cselect_b64":
            lo, hi = (a_lo, a_hi) if self.scc else (b_lo, b_hi)
        elif n in ("s_lshl_b64", "s_lshr_b64"):
            sh = b_lo & 63
            value = (a_hi << 32) | a_lo
            value = (value << sh) & 0xFFFFFFFFFFFFFFFF if n == "s_lshl_b64" else value >> sh
            lo, hi = value & 0xFFFFFFFF, value >> 32
        elif n == "s_and_b64":
            lo, hi = a_lo & b_lo, a_hi & b_hi
        elif n == "s_or_b64":
            lo, hi = a_lo | b_lo, a_hi | b_hi
        elif n == "s_xor_b64":
            lo, hi = a_lo ^ b_lo, a_hi ^ b_hi
        elif n == "s_andn2_b64":
            lo, hi = a_lo & ~b_lo, a_hi & ~b_hi
        elif n == "s_orn2_b64":
            lo, hi = a_lo | ~b_lo, a_hi | ~b_hi
        elif n == "s_nand_b64":
            lo, hi = ~(a_lo & b_lo), ~(a_hi & b_hi)
        elif n == "s_nor_b64":
            lo, hi = ~(a_lo | b_lo), ~(a_hi | b_hi)
        elif n == "s_xnor_b64":
            lo, hi = ~(a_lo ^ b_lo), ~(a_hi ^ b_hi)
        else:
            raise lift.Unsupported("isa-" + str(n), 0)
        self.s[dst] = lo & 0xFFFFFFFF
        self.s[dst + 1] = hi & 0xFFFFFFFF
        if n in ("s_and_b64", "s_or_b64", "s_xor_b64", "s_andn2_b64", "s_orn2_b64", "s_nand_b64", "s_nor_b64", "s_xnor_b64"):
            self.scc = 1 if ((lo | hi) & 0xFFFFFFFFFFFFFFFF) else 0

    def sop1_b64(self, n, f):
        lo, hi = self.ssrc64(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
        dst = f["sdst"]
        if n == "s_wqm_b64":
            self.s[dst], self.s[dst + 1] = lo, hi
        elif n == "s_not_b64":
            self.s[dst], self.s[dst + 1] = ~lo & 0xFFFFFFFF, ~hi & 0xFFFFFFFF
        elif n == "s_and_saveexec_b64":
            self.s[dst], self.s[dst + 1] = self.exec_lo, self.exec_hi
            self.exec_lo &= lo
            self.exec_hi &= hi
        elif n == "s_or_saveexec_b64":
            self.s[dst], self.s[dst + 1] = self.exec_lo, self.exec_hi
            self.exec_lo = (self.exec_lo | lo) & 0xFFFFFFFF
            self.exec_hi = (self.exec_hi | hi) & 0xFFFFFFFF
        elif n == "s_bcnt1_i32_b64":
            self.s[dst] = bin(lo).count("1") + bin(hi).count("1")
        elif n == "s_ff1_i32_b64":
            value = (hi << 32) | lo
            self.s[dst] = 0xFFFFFFFF if value == 0 else (value & -value).bit_length() - 1
        else:
            raise lift.Unsupported("isa-" + str(n), 0)

    def interp(self, attr, chan):
        return interp_value(self.lane, attr, chan)

    def run(self):
        self.scc = 0
        self.run_to(0, frozenset())
        return self.out

    def run_to(self, start, stop):
        pc = start
        steps = 0
        while pc < len(self.ins):
            if pc in stop:
                return ("barrier", pc)
            steps += 1
            if steps > 200000:
                raise lift.Unsupported("isa_branch_loop", self.ins[pc].offset)
            target = self.step(pc)
            if target is None:
                pc += 1
            elif target == "end":
                return ("end", pc)
            else:
                pc = target
        return ("end", pc)

    def branch_taken(self, name):
        if name in ("s_branch", "s_cbranch_execnz"):
            return True
        if name == "s_cbranch_execz":
            return False
        if name == "s_cbranch_scc1":
            return self.scc == 1
        if name == "s_cbranch_scc0":
            return self.scc == 0
        raise lift.Unsupported("isa-" + name, 0)

    def jump(self, pc, ins):
        target = ins.offset + 4 + ins.fields["simm16_signed"] * 4
        for n, i in enumerate(self.ins):
            if i.offset == target:
                return n
        raise lift.Unsupported("isa_branch_target", ins.offset)

    def desc_base(self, sbase):
        hi = self.s.get(sbase + 1, 0) & 0xFFFF
        return (hi << 32) | self.s.get(sbase, 0)

    def image(self, i):
        f = i.fields
        if i.name == lift.IMAGE_STORE:
            self.image_store(i)
            return
        kind = lift.IMAGE_OPS.get(i.name)
        if kind is None:
            raise lift.Unsupported("isa-" + str(i.name), i.offset)
        if f["dim"] not in (lift.IMAGE_DIM_2D, lift.IMAGE_DIM_2D_ARRAY) or f["tfe"] or f["lwe"]:
            raise lift.Unsupported("isa-image_flags", i.offset)
        if kind == "gather":
            if bin(f["dmask"]).count("1") != 1:
                raise lift.Unsupported("isa-image_gather_dmask", i.offset)
        elif f["dmask"] == 0:
            raise lift.Unsupported("isa-image_dmask_0", i.offset)
        sbase = f["srsrc"]
        base = u32(self.s.get(sbase, 0))
        desc = self.s.get(sbase + 2, 0)
        w = (desc & 0x3FFF) + 1
        h = ((desc >> 16) & 0x3FFF) + 1
        slices = f["dim"] == lift.IMAGE_DIM_2D_ARRAY
        if f["a16"]:
            if slices:
                raise lift.Unsupported("isa-image_a16_array", i.offset)
            packed = self.v.get(f["vaddr"], 0)
            s = f16_to_f32(packed & 0xFFFF)
            t = f16_to_f32(packed >> 16)
        else:
            second = f["vaddr_hi"][0] if f["nsa"] else f["vaddr"] + 1
            s = f32(self.v.get(f["vaddr"], 0))
            t = f32(self.v.get(second, 0))
        if self.mem is None:
            if slices:
                raise lift.Unsupported("isa-image_array_no_mem", i.offset)
            if kind == "gather":
                chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
                for k in range(4):
                    self.v[f["vdst"] + k] = img_gather2(base, w, h, s, t, chan, k)
                return
            fn = img_load2 if kind == "load" else img_sample2
            for k in range(4):
                if not (f["dmask"] >> k) & 1:
                    continue
                self.v[f["vdst"] + k] = fn(base, w, h, s, t, k)
            return
        if slices:
            third = f["vaddr_hi"][1] if f["nsa"] else f["vaddr"] + 2
            z = img_int(f32(self.v.get(third, 0)))
            if kind == "gather":
                chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
                for k in range(4):
                    self.v[f["vdst"] + k] = img_gather3(self.mem, base, w, h, z, s, t, chan, k)
                return
            fn = img_load3 if kind == "load" else img_sample3
            for k in range(4):
                if not (f["dmask"] >> k) & 1:
                    continue
                self.v[f["vdst"] + k] = fn(self.mem, base, w, h, z, s, t, k)
            return
        if kind == "gather":
            chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
            for k in range(4):
                self.v[f["vdst"] + k] = img_gather2m(self.mem, base, w, h, s, t, chan, k)
            return
        fn = img_load2m if kind == "load" else img_sample2m
        for k in range(4):
            if not (f["dmask"] >> k) & 1:
                continue
            self.v[f["vdst"] + k] = fn(self.mem, base, w, h, s, t, k)

    def image_store(self, i):
        f = i.fields
        if f["dim"] not in (lift.IMAGE_DIM_2D, lift.IMAGE_DIM_2D_ARRAY) or f["tfe"] or f["lwe"]:
            raise lift.Unsupported("isa-image_store_flags", i.offset)
        if f["dmask"] == 0:
            raise lift.Unsupported("isa-image_dmask_0", i.offset)
        if f["a16"]:
            raise lift.Unsupported("isa-image_a16_array", i.offset)
        if self.mem is None:
            raise lift.Unsupported("isa-image_store_no_mem", i.offset)
        sbase = f["srsrc"]
        base = u32(self.s.get(sbase, 0))
        desc = self.s.get(sbase + 2, 0)
        w = (desc & 0x3FFF) + 1
        h = ((desc >> 16) & 0x3FFF) + 1
        second = f["vaddr_hi"][0] if f["nsa"] else f["vaddr"] + 1
        x = u32(self.v.get(f["vaddr"], 0))
        y = u32(self.v.get(second, 0))
        if f["dim"] == lift.IMAGE_DIM_2D_ARRAY:
            third = f["vaddr_hi"][1] if f["nsa"] else f["vaddr"] + 2
            z = u32(self.v.get(third, 0))
            for k in range(4):
                if (f["dmask"] >> k) & 1:
                    self.mem.st(img_addr3(base, w, h, z, x, y, k), self.v.get(f["vdst"] + k, 0))
            return
        for k in range(4):
            if (f["dmask"] >> k) & 1:
                self.mem.st(img_addr2(base, w, h, x, y, k), self.v.get(f["vdst"] + k, 0))

    def ds(self, i):
        f = i.fields
        n = i.name
        if f["gds"]:
            raise lift.Unsupported("isa-ds_gds", i.offset)
        if self.lds is None:
            raise lift.Unsupported("isa-ds_no_lds", i.offset)
        addr = u32(self.v.get(f["vaddr"], 0))
        if n == "ds_write_b32":
            self.lds.st(addr + f["offset0"], self.v.get(f["data0"], 0))
            return
        if n == "ds_read_b32":
            self.v[f["vdst"]] = self.lds.ld(addr + f["offset0"])
            return
        if n == "ds_swizzle_b32":
            raise lift.Unsupported("isa-ds_swizzle_side_effects", i.offset)
        if n == "ds_read2_b32":
            self.v[f["vdst"]] = self.lds.ld(addr + 4 * f["offset0"])
            self.v[f["vdst"] + 1] = self.lds.ld(addr + 4 * f["offset1"])
            return
        raise lift.Unsupported("isa-" + str(n), i.offset)

    def step(self, pc):
        import vectors
        i = self.ins[pc]
        f = i.fields
        n = i.name
        ref = vectors.REF.get(n)
        if n == "v_nop":
            return None
        if i.format in ("vop1", "vop2"):
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            if "vdst" not in f:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            args = [self.val(f["src0"])] + ([self.val(f["src1"])] if i.format == "vop2" else [])
            if i.format == "vop2" and "vcc_lo" in lift.ALU2.get(n, ("",))[0]:
                args.append(self.vcc)
            if "f(d)" in lift.ALU2.get(n, ("",))[0] if i.format == "vop2" else False:
                args.append(self.v.get(f["vdst"], 0))
            self.v[f["vdst"]] = u32(ref(*args))
        elif i.format == "vop3":
            if n == "v_cndmask_b32":
                self.v[f["vdst"]] = u32(self.val(f["src1"]) if (self.val(f["src2"]) & 1) else self.val(f["src0"]))
                return None
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            spec = lift.ALU3[n][0]
            args = [self.val(f["src0"]), self.val(f["src1"])] + ([self.val(f["src2"])] if "c" in spec_args(spec) else [])
            if "f(d)" in spec:
                args = args + [self.v.get(f["vdst"], 0)]
            self.v[f["vdst"]] = u32(ref(*args))
        elif i.format == "vopc":
            if ref is None and n.startswith("v_cmpx"):
                ref = vectors.REF.get(n.replace("v_cmpx_", "v_cmp_", 1))
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            cond = bool(ref(self.val(f["src0"]), self.val(f["src1"])))
            if n.startswith("v_cmpx"):
                if not cond:
                    return "end"
                return None
            self.vcc = 0xFFFFFFFF if cond else 0
        elif i.format == "sop2":
            if n.endswith("_b64"):
                self.sop2_b64(n, f)
                return None
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            a = self.ssrc(f["ssrc0"], f["literal"] if f["ssrc0"] == 255 else None)
            b = self.ssrc(f["ssrc1"], f["literal"] if f["ssrc1"] == 255 else None)
            old = self.scc
            if n in ("s_addc_u32", "s_subb_u32", "s_cselect_b32"):
                result = u32(ref(a, b, old))
            else:
                result = u32(ref(a, b))
            self.s[f["sdst"]] = result
            if n in ("s_add_u32", "s_add_i32"):
                self.scc = 1 if a + b > 0xFFFFFFFF else 0
            elif n == "s_addc_u32":
                self.scc = 1 if a + b + old > 0xFFFFFFFF else 0
            elif n in ("s_sub_u32", "s_sub_i32"):
                self.scc = 1 if a < b else 0
            elif n == "s_subb_u32":
                self.scc = 1 if a < b + old else 0
            elif n in ("s_min_i32", "s_max_i32"):
                self.scc = 1 if i32(a) < i32(b) else 0
            elif n in ("s_min_u32", "s_max_u32"):
                self.scc = 1 if a < b else 0
            elif n in ("s_and_b32", "s_or_b32", "s_xor_b32", "s_andn2_b32", "s_orn2_b32", "s_nand_b32", "s_nor_b32", "s_xnor_b32", "s_lshl_b32", "s_lshr_b32", "s_ashr_i32"):
                self.scc = 1 if result != 0 else 0
        elif i.format == "sopc":
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            self.scc = 1 if ref(self.ssrc(f["ssrc0"], f["literal"] if f["ssrc0"] == 255 else None), self.ssrc(f["ssrc1"], f["literal"] if f["ssrc1"] == 255 else None)) else 0
        elif i.format == "sopk":
            if n in ("s_setreg_imm32_b32", "s_waitcnt_vscnt"):
                return None
            if n == "s_movk_i32":
                self.s[f["sdst"]] = u32(f["simm16_signed"])
                return None
            raise lift.Unsupported("isa-" + str(n), i.offset)
        elif i.format == "sop1":
            if n == "s_mov_b32":
                self.s[f["sdst"]] = self.ssrc(f["ssrc0"], f["literal"])
            elif n == "s_mov_b64":
                lo, hi = self.ssrc64(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
                self.s[f["sdst"]] = lo
                self.s[f["sdst"] + 1] = hi
            elif n in ("s_wqm_b64", "s_not_b64", "s_and_saveexec_b64", "s_or_saveexec_b64",
                       "s_bcnt1_i32_b64", "s_ff1_i32_b64"):
                self.sop1_b64(n, f)
            else:
                ref = vectors.REF.get(n)
                if ref is None:
                    raise lift.Unsupported("isa-" + str(n), i.offset)
                self.s[f["sdst"]] = u32(ref(self.ssrc(f["ssrc0"], f["literal"])))
        elif i.format == "smem":
            count = lift.SMEM_DWORD_LOADS.get(n)
            if count is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            soff = 0 if f["soffset"] == lift.SMEM_NULL_SOFFSET else self.s.get(f["soffset"] >> 1, 0)
            addr = self.desc_base(f["sbase"]) + soff + f["offset"]
            for k in range(count):
                self.s[f["sdst"] + k] = mem_word(addr + 4 * k)
        elif i.format == "mubuf":
            count = lift.MUBUF_DWORD_LOADS.get(n)
            if count is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            if f["idxen"] or f["tfe"]:
                raise lift.Unsupported("isa-mubuf_flags", i.offset)
            soff = 0 if f["soffset"] == lift.MUBUF_NULL_SOFFSET else self.s.get(f["soffset"], 0)
            addr = self.desc_base(f["srsrc"]) + self.v.get(f["vaddr"], 0) + f["offset"] + soff
            for k in range(count):
                self.v[f["vdst"] + k] = mem_word(addr + 4 * k)
        elif i.format == "vintrp":
            if n == "v_interp_mov_f32":
                if f["op"] != 2 or f["vaddr"] != 2:
                    raise lift.Unsupported("isa-vintrp_%d" % f["vaddr"], i.offset)
                self.v[f["vdst"]] = self.interp(f["attr"], f["attrchan"])
            elif n == "v_interp_p1_f32":
                self.v[f["vdst"]] = f32bits(0.0)
            elif n == "v_interp_p2_f32":
                self.v[f["vdst"]] = self.interp(f["attr"], f["attrchan"])
            else:
                raise lift.Unsupported("isa-vintrp_" + str(n), i.offset)
        elif i.format == "sopp":
            if n == "s_endpgm":
                return "end"
            if n in lift.SCALAR_BRANCHES:
                return self.jump(pc, i) if self.branch_taken(n) else None
            if n in ("s_cbranch_vccz", "s_cbranch_vccnz"):
                raise lift.Unsupported("isa-" + n, i.offset)
            return None
        elif i.format == "mimg":
            self.image(i)
        elif i.format == "ds":
            self.ds(i)
        elif i.format == "exp":
            vals = [None] * 4
            for k in range(4):
                if not f["en"][k]:
                    continue
                if f["compr"]:
                    w = self.v.get(f["src"][k // 2], 0)
                    vals[k] = f16_to_f32(w & 0xFFFF if k % 2 == 0 else (w >> 16) & 0xFFFF)
                else:
                    vals[k] = self.v.get(f["src"][k], 0)
            self.out[lift.EXP_TARGETS[f["target"]]] = vals
        else:
            raise lift.Unsupported("isa-" + i.format, i.offset)
        return None


def swizzle_target(lane, imm):
    if imm & 0x8000:
        raise lift.Unsupported("isa-ds_swizzle_qdmode", 0)
    and_mask = imm & 0x1F
    or_mask = (imm >> 5) & 0x1F
    xor_mask = (imm >> 10) & 0x1F
    return (lane & ~0x1F) | ((((lane & 0x1F) & and_mask) | or_mask) ^ xor_mask)


def cs_workgroup(ins, numthreads, gid, mem, lds, key=0, layout=None):
    stops = frozenset(n for n, i in enumerate(ins) if i.name in ("s_barrier", "ds_swizzle_b32", "v_readlane_b32"))
    threads = numthreads[0] * numthreads[1] * numthreads[2]
    states = [Isa(ins, lane, regs=cs_regs(lane, numthreads, gid, key, layout), mem=mem, lds=lds) for lane in range(threads)]
    for st in states:
        st.scc = 0
    pc = [0] * threads
    while True:
        live = []
        for n, st in enumerate(states):
            if pc[n] is None:
                continue
            kind, at = st.run_to(pc[n], stops)
            if kind == "barrier":
                pc[n] = at
                live.append(n)
            else:
                pc[n] = None
        if not live:
            return states
        if len({pc[n] for n in live}) != 1:
            raise lift.Unsupported("cs_workgroup_divergent_stop", ins[pc[live[0]]].offset)
        here = ins[pc[live[0]]]
        if here.name == "s_barrier":
            for n in live:
                pc[n] = pc[n] + 1
            continue
        f = here.fields
        if here.name == "ds_swizzle_b32":
            imm = f["offset0"] | (f["offset1"] << 8)
            vals = [st.v.get(f["vaddr"], 0) for st in states]
            for n in live:
                target = swizzle_target(n, imm)
                states[n].v[f["vdst"]] = vals[target] if 0 <= target < threads else 0
                pc[n] = pc[n] + 1
        else:
            for n in live:
                lane = states[n].val(f["src1"]) & 63
                peer = (n & ~0x3F) | lane
                states[n].s[f["vdst"]] = states[peer].val(f["src0"]) if 0 <= peer < threads else 0
                pc[n] = pc[n] + 1
    return states


def record0_cases(dxbc_bytes, lanes=(0, 1, 2)):
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    lifter, ins = lift.lift_function(stages[0]["code"], "vs")
    text = lifter.render()
    rows = []
    for lane in lanes:
        isa = Isa(ins, lane).run()
        hl = render_env(text, lane)
        for tgt in sorted(set(isa) | set(hl)):
            for k in range(4):
                want = isa.get(tgt, [None] * 4)[k]
                got = hl.get(tgt, [None] * 4)[k]
                got_bits = bits(got) if isinstance(got, float) else (u32(got) if got is not None else None)
                rows.append((lane, tgt, k, want, got_bits, want is None or same_bits(want, got_bits)))
    return rows


def main():
    dxbc = open(sys.argv[1], "rb").read()
    rows = record0_cases(dxbc)
    bad = [r for r in rows if not r[5]]
    for lane, tgt, k, want, got, ok in rows:
        print("lane=%d %-6s .%s isa=%08x hlsl=%08x %s" % (lane, tgt, "xyzw"[k], want or 0, got or 0, "OK" if ok else "MISMATCH"))
    print("components=%d mismatch=%d" % (len(rows), len(bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
