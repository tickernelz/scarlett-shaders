"""CPU evaluation of lifted HLSL: an expression interpreter over the emitted statements, plus the ISA reference per op."""
import math
import re
import struct
import sys

import amdgcn
import lift
import rpf9_shaders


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
        "f32tof16": f16_round, "f16tof32": f16_to_f32,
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
        "mad": lambda a, b, c: f32bits(f32(a) * f32(b) + f32(c)) if not isinstance(a, float) else f32bits(a * b + c),
        "fma": lambda a, b, c: f32bits(f32(a) * f32(b) + f32(c)) if not isinstance(a, float) else f32bits(a * b + c),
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
    out = {}
    run_block(env, lines, 0, out)
    return out


def skip_block(lines, pos):
    depth = 1
    while pos < len(lines):
        if lines[pos].endswith("{"):
            depth += 1
        elif lines[pos] == "}":
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return pos


def run_block(env, lines, pos, out):
    while pos < len(lines):
        line = lines[pos]
        if line == "}":
            return pos + 1
        if line.startswith("if (") and line.endswith("{"):
            cond = line[line.index("(") + 1:line.rindex(")")].strip()
            if Interp(env).run(cond):
                pos = run_block(env, lines, pos + 1, out)
            else:
                pos = skip_block(lines, pos + 1)
            continue
        m = re.match(r"^uint (\w+) = (.*)$", line)
        if m:
            eval_statement(env, (m.group(1), m.group(2)))
            pos += 1
            continue
        m = re.match(r"^(v\d+|s\d+|vcc_lo|scc) = (.*)$", line)
        if m:
            eval_statement(env, (m.group(1), m.group(2)))
            pos += 1
            continue
        m = re.match(r"^o\.(\w+) = float4\((.*)\)$", line)
        if m:
            toks = re.findall(r"[^,]+", m.group(2))
            out[m.group(1)] = [Interp(env).run(c) for c in toks]
        pos += 1
    return pos


class Isa(object):
    """Reference semantics per op (vectors.REF, from the RDNA2 ISA) driven by the decoder's operands."""

    def __init__(self, ins, lane, key=None):
        self.lane = lane
        vid, self.v, self.s, self.vcc = lane_regs(lane, key)
        self.v[0] = vid
        self.ins = ins
        self.out = {}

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

    def interp(self, attr, chan):
        return interp_value(self.lane, attr, chan)

    def run(self):
        self.scc = 0
        pc = 0
        steps = 0
        while pc < len(self.ins):
            steps += 1
            if steps > len(self.ins) + 8:
                raise lift.Unsupported("isa_branch_loop", self.ins[pc].offset)
            target = self.step(pc)
            if target is None:
                pc += 1
            elif target == "end":
                break
            else:
                pc = target
        return self.out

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

    def step(self, pc):
        import vectors
        i = self.ins[pc]
        f = i.fields
        n = i.name
        ref = vectors.REF.get(n)
        if i.format in ("vop1", "vop2"):
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            args = [self.val(f["src0"])] + ([self.val(f["src1"])] if i.format == "vop2" else [])
            if "f(d)" in lift.ALU2.get(n, ("",))[0] if i.format == "vop2" else False:
                args.append(self.v.get(f["vdst"], 0))
            self.v[f["vdst"]] = u32(ref(*args))
        elif i.format == "vop3":
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            spec = lift.ALU3[n][0]
            args = [self.val(f["src0"]), self.val(f["src1"])] + ([self.val(f["src2"])] if "c" in spec_args(spec) else [])
            if "f(d)" in spec:
                args = args + [self.v.get(f["vdst"], 0)]
            self.v[f["vdst"]] = u32(ref(*args))
        elif i.format == "vopc":
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            self.vcc = 0xFFFFFFFF if ref(self.val(f["src0"]), self.val(f["src1"])) else 0
        elif i.format == "sop2":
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
            if n == "s_setreg_imm32_b32":
                return None
            if n == "s_movk_i32":
                self.s[f["sdst"]] = u32(f["simm16_signed"])
                return None
            raise lift.Unsupported("isa-" + str(n), i.offset)
        elif i.format == "sop1":
            if n == "s_mov_b32":
                self.s[f["sdst"]] = self.ssrc(f["ssrc0"], f["literal"])
            else:
                raise lift.Unsupported("isa-" + str(n), i.offset)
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
            if n != "v_interp_mov_f32" or f["op"] != 2 or f["vaddr"] != 2:
                raise lift.Unsupported("isa-vintrp_%d" % f["vaddr"], i.offset)
            self.v[f["vdst"]] = self.interp(f["attr"], f["attrchan"])
        elif i.format == "sopp":
            if n == "s_endpgm":
                return "end"
            if n in lift.SCALAR_BRANCHES:
                return self.jump(pc, i) if self.branch_taken(n) else None
            if n in ("s_cbranch_vccz", "s_cbranch_vccnz"):
                raise lift.Unsupported("isa-" + n, i.offset)
            return None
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
                rows.append((lane, tgt, k, want, got_bits, want is None or want == got_bits))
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
