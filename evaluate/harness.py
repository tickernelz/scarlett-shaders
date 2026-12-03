"""Expression interpreter over the lifted HLSL and the CPU models behind the equivalence gates."""

import math
import re

import lift

from .ops import (FTZ_KEY, Interp, bfe, bfe_i, bfi, bits, dot2c, dot4c, f16_round, f16_to_f32, f32, f32bits,
                  class_f32, firstbithigh, firstbitlow, flush_denormal_bits, flushed, fma_float, ftz_of, funnelshift_r,
                  hlsl_max, hlsl_min, i32, med3,
                  mul_i24, mul_u24, mulhi, mulhi_i, mulhi_i24, mulhi_u24, rcp, rcp_iflag, reversebits, rsq, sat,
                  u32, unpack_i8)


def spec_args(spec):
    return {spec[i] for i in range(len(spec)) if spec[i] in "abcd"
            and (i + 1 == len(spec) or not (spec[i + 1].isalnum() or spec[i + 1] == "_"))
            and (i == 0 or not (spec[i - 1].isalnum() or spec[i - 1] == "_"))}


PRELUDE_EVAL = {"mul_legacy", "mad_legacy", "ftz_bits", "mul_legacy_bits", "rcp_iflag",
                "_ldb", "mtb_sx", "mtb_uscale", "mtb_sscale", "f16_rne"}


def prelude_functions():
    out = {}
    for m in re.finditer(r"^(?:float|uint|int) (\w+)\(([^)]*)\) \{ return ([^;]+); \}", lift.PRELUDE, re.M):
        name, params, expr = m.groups()
        decl = [(p.strip().split()[0], p.strip().split()[-1]) for p in params.split(",") if p.strip()]
        out[name] = (decl, expr)
    return out


def sqrt_twin(x):
    u = f32(flush_denormal_bits(u32(x), True))
    if math.isnan(u):
        return (u32(x) & 0x80000000) | 0x7FC00000
    if u < 0.0:
        return 0xFFC00000
    return flush_denormal_bits(f32bits(math.sqrt(u)), True)


def make_env(ftz=None):
    ftz = ftz_of(ftz)

    def F(fn):
        return lambda *a: f32(flush_denormal_bits(f32bits(fn(*[flushed(f32(x), ftz) for x in a])), ftz))
    env = {
        "asuint": lambda x: bits(x) if isinstance(x, float) else u32(x),
        "scc": 0,
        "asfloat": f32, "asint": lambda x: i32(x),
        "min": lambda a, b: (flush_denormal_bits(f32bits(hlsl_min(flushed(f32(a), ftz), flushed(f32(b), ftz))), ftz) if isinstance(a, float) or isinstance(b, float) else u32(min(int(a), int(b)))),
        "max": lambda a, b: (flush_denormal_bits(f32bits(hlsl_max(flushed(f32(a), ftz), flushed(f32(b), ftz))), ftz) if isinstance(a, float) or isinstance(b, float) else u32(max(int(a), int(b)))),
        "abs": lambda x: (f32bits(abs(flushed(f32(x), ftz))) if isinstance(x, float) else u32(abs(i32(x)))),
        "sqrt": sqrt_twin,
        "floor": F(lambda v: v if not math.isfinite(v) else float(math.copysign(math.floor(v), v))), "ceil": F(lambda v: v if not math.isfinite(v) else float(math.copysign(math.ceil(v), v))),
        "trunc": F(lambda v: v if not math.isfinite(v) else float(math.copysign(math.trunc(v), v))),
        "round": F(lambda v: v if not math.isfinite(v) else float(math.copysign(math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5), v))),
        "frac": F(lambda v: math.nan if not math.isfinite(v) else v - float(math.floor(v))),
        "exp2": F(lambda v: math.nan if math.isnan(v) else (2.0 ** v if -150 < v < 128 else (0.0 if v < 0 else math.inf))), "log2": F(lambda v: math.log2(v) if v > 0 else (-math.inf if v == 0 else math.nan)),
        "sin": F(lambda v: math.sin(v) if math.isfinite(v) else math.nan), "cos": F(lambda v: math.cos(v) if math.isfinite(v) else math.nan), "saturate": lambda x: sat(x, ftz), "reversebits": reversebits,
        "firstbithigh": firstbithigh, "firstbitlow": firstbitlow,
        "f32tof16": f16_round, "f16_rne": lambda x: f16_round(flushed(f32(x), ftz)), "f16tof32": f16_to_f32,
        "countbits": lambda x: bin(u32(x)).count("1"),
        "isnan": lambda x: 1 if math.isnan(f32(x)) else 0,
        "mulhi": mulhi, "mulhi_i": mulhi_i, "mul_u24": mul_u24, "mul_i24": mul_i24, "mulhi_u24": mulhi_u24, "mulhi_i24": mulhi_i24,
        "bfe": bfe, "bfe_i": bfe_i, "bfi": bfi,
        "med3": lambda a, b, c: med3(a, b, c, ftz), "class_f32": class_f32, "rcp": rcp, "rsqrt": rsq, "rcp_iflag": rcp_iflag,
        "sdwa_src": lambda v, sel: sdwa_src(v, u32(sel)),
        "sdwa_dst": lambda old, res, sel, unused: sdwa_dst(old, res, u32(sel), u32(unused)),
        "mbcnt_lo": lambda mask, base, lane: u32(u32(base) + bin(u32(mask) & ((0xFFFFFFFF if u32(lane) >= 32 else ((1 << (u32(lane) & 31)) - 1)))).count("1")),
        "mbcnt_hi": lambda mask, base, lane: u32(u32(base) + bin(u32(mask) & ((0 if u32(lane) < 32 else ((1 << (u32(lane) & 31)) - 1)))).count("1")),
        "perm_b32": perm_b32,
        "_ld": lambda a: mem_word(int(a)),
        "mtb_norm": mtb_norm, "mtb_unorm": mtb_unorm, "mtb_snorm": mtb_snorm,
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
        "img_load3": lambda b, w, h, z, s, t, c: img_load3s(b, u32(w), u32(h), u32(z), s, t, u32(c)),
        "img_sample3": lambda b, w, h, z, s, t, c: img_sample3s(b, u32(w), u32(h), u32(z), s, t, u32(c)),
        "img_gather3": lambda b, w, h, z, s, t, c, k: img_gather3s(b, u32(w), u32(h), u32(z), s, t, u32(c), u32(k)),
        "mad": lambda a, b, c: fma_float(a, b, c, ftz),
        "fma": lambda a, b, c: fma_float(a, b, c, ftz),
        "dot": lambda a, b: f32bits(sum(f32(x) * f32(y) for x, y in zip(a, b))) if isinstance(a[0], int) is False else u32(sum(int(x) * int(y) for x, y in zip(a, b))),
    }
    env[FTZ_KEY] = ftz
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
    value = Interp(env).run(expr)
    if isinstance(value, float):
        raise lift.Unsupported("hlsl_float_to_uint", 0, name)
    env[name] = value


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


def sdwa_src(v, sel):
    v = u32(v)
    if sel == 6:
        return v
    if sel >= 4:
        return (v >> ((sel - 4) * 16)) & 0xFFFF
    return (v >> (sel * 8)) & 0xFF


def sdwa_dst(old, res, sel, unused):
    res = u32(res)
    shift = 0 if sel == 6 else (((sel - 4) * 16) if sel >= 4 else (sel * 8))
    mask = 0xFFFFFFFF if sel == 6 else (0xFFFF if sel >= 4 else 0xFF)
    part = (res & mask) << shift
    if unused == 2:
        return u32((u32(old) & ~(mask << shift)) | part)
    if unused == 1:
        sign = 0 if sel == 6 else ((res >> (15 if sel >= 4 else 7)) & 1)
        return u32(((~(mask << shift)) if sign else 0) | part)
    return u32(part)


def perm_byte(a, b, n):
    byte = (u32(a) if (n & 7) < 4 else u32(b)) >> ((n & 3) * 8)
    if n & 8:
        return 0xFF if byte & 0x80 else 0
    return byte & 0xFF


def perm_b32(a, b, sel):
    sel = u32(sel)
    return u32(perm_byte(a, b, sel) | (perm_byte(a, b, sel >> 4) << 8) |
               (perm_byte(a, b, sel >> 8) << 16) | (perm_byte(a, b, sel >> 12) << 24))


INTERP_SEED = (0x3F800000, 0xBF800000, 0x00000001, 0x0000FFFF, 0x80000000, 0x7F7FFFFF, 0xFF7FFFFF,
               0x3C000000, 0x3F000000, 0x4B000000, 0x7F800000, 0xFF800000, 0x33000000, 0x0000F000,
               0x40000000, 0xC0000000)


def interp_value(lane, attr, chan):
    return INTERP_SEED[(lane * 4 + attr * 4 + chan) % len(INTERP_SEED)]


def mem_word(addr):
    return mix32((addr & 0x3FFFC) * 0x9E3779B1)


def mem_byte(addr):
    a = u32(addr)
    return (mem_word(a) >> ((a & 3) * 8)) & 0xFF


def mtb_bytes(reader, base, bit, n):
    first, count = bit >> 3, ((bit & 7) + n + 7) >> 3
    acc = 0
    for k in range(count):
        acc |= reader(u32(base) + first + k) << (8 * k)
    return (acc >> (bit & 7)) & ((1 << n) - 1 if n < 32 else 0xFFFFFFFF)


def mtb_field(addr, bit, n):
    return mtb_bytes(mem_byte, addr, bit, n)


def mtb_norm(x, d, k, r):
    x, d, k, r = u32(x), u32(d), u32(k), u32(r)
    if x == 0:
        return 0
    if x >= d:
        return 0x3F800000
    q = u32(x * k + ((x * r) // d if r else 0))
    h = q.bit_length() - 1
    b = h - 23 if h > 23 else 0
    top = q >> b
    if b and q & (1 << (b - 1)):
        top += 1
    return f32bits(float(top) * 2.0 ** (b - 32))


def mtb_unorm(x, d, k, r):
    return mtb_norm(x, d, k, r)


def mtb_snorm(s, d, k, r):
    mag = min(u32(abs(i32(s))), u32(d))
    return mtb_norm(mag, d, k, r) | (u32(s) & 0x80000000)


def mtb_conv(numfmt, bits, n):
    signed = bits - (1 << n) if bits >> (n - 1) else bits
    if numfmt == "UNORM":
        return f32bits(bits / ((1 << n) - 1))
    if numfmt == "SNORM":
        return f32bits(max(-1.0, signed / ((1 << (n - 1)) - 1)))
    if numfmt == "USCALED":
        return f32bits(float(bits))
    if numfmt == "SSCALED":
        return f32bits(float(signed))
    if numfmt == "UINT":
        return bits & 0xFFFFFFFF
    if numfmt == "SINT":
        return u32(signed)
    if numfmt == "FLOAT":
        return bits if n == 32 else f16_to_f32(bits)
    raise lift.Unsupported("isa-mtbuf_numfmt_" + numfmt, 0)


def mtb_pad(k, numfmt):
    if k != 3:
        return 0
    return 1 if numfmt in ("UINT", "SINT") else 0x3F800000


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


def img_word3s(base, w, h, z, x, y, c):
    return mem_word(img_addr3(base, w, h, z, x, y, c))


def img_load3s(base, w, h, z, s, t, c):
    return img_word3s(base, w, h, z, img_clamp(img_int(f32r(s)), w), img_clamp(img_int(f32r(t)), h), c)


def img_sample3s(base, w, h, z, s, t, c):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    fu = img_floor(u)
    fv = img_floor(v)
    x0 = img_clamp(img_int(fu), w)
    y0 = img_clamp(img_int(fv), h)
    x1 = img_clamp(img_int(f32r(fu + 1.0)), w)
    y1 = img_clamp(img_int(f32r(fv + 1.0)), h)
    t00 = f32(img_word3s(base, w, h, z, x0, y0, c))
    t10 = f32(img_word3s(base, w, h, z, x1, y0, c))
    t01 = f32(img_word3s(base, w, h, z, x0, y1, c))
    t11 = f32(img_word3s(base, w, h, z, x1, y1, c))
    return f32bits(img_lerp(img_lerp(t00, t10, f32r(u - fu)), img_lerp(t01, t11, f32r(u - fu)), f32r(v - fv)))


def img_gather3s(base, w, h, z, s, t, c, k):
    u = f32r(f32r(f32r(s) * f32r(float(w))) - 0.5)
    v = f32r(f32r(f32r(t) * f32r(float(h))) - 0.5)
    fu = img_floor(u)
    fv = img_floor(v)
    return img_word3s(base, w, h, z, img_clamp(img_int(fu) + (k & 1), w),
                       img_clamp(img_int(fv) + (k >> 1), h), c)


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
    return vid, vgpr, sgpr, 0


PS_INPUT_WIDTHS = (2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1)
PS_POS_BITS = (8, 9, 10, 11)
PS_FRONT_FACE_BIT = 12


def ps_system_values(lane, ena, vgpr):
    """Zero the front-face VGPR on even lanes, then return the PS system values that the preloaded VGPRs carry."""
    first = {}
    reg = 0
    for bit, width in enumerate(PS_INPUT_WIDTHS):
        if (ena >> bit) & 1:
            first[bit] = reg
            reg += width
    if PS_FRONT_FACE_BIT in first and lane % 2 == 0:
        vgpr[first[PS_FRONT_FACE_BIT]] = 0
    svpos = tuple(f32(vgpr[first[bit]]) if bit in first else 0.0 for bit in PS_POS_BITS)
    return {"svpos": svpos, "isfront": PS_FRONT_FACE_BIT in first and vgpr[first[PS_FRONT_FACE_BIT]] != 0}


VS_FETCH_FIRST_VGPR = 4


def vs_fetch_writes(sig_in):
    """(VGPR, ISG1 register, channel) the fetch subroutine writes: four VGPRs per register the shader reads."""
    regs = {}
    for e in sig_in or []:
        if e["system"]:
            continue
        mask, used = regs.get(e["register"], (0, 0))
        regs[e["register"]] = (mask | e["mask"], used | e["rw"])
    out = []
    slot = 0
    for reg in sorted(regs):
        mask, used = regs[reg]
        if used:
            out.extend((VS_FETCH_FIRST_VGPR + 4 * slot + c, reg, c) for c in range(4) if (mask >> c) & 1)
            slot += 1
    return out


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


def render_env(text, lane, ps_ena=None, ftz=None):
    env = make_env(ftz)
    vid, vgpr, sgpr, vcc = lane_regs(lane)
    if ps_ena is not None:
        env.update(ps_system_values(lane, ps_ena, vgpr))
    env.update({"vcc_lo": vcc, "exec_lo": 0xFFFFFFFF, "scc": 0, "vid": vid, "iid": vgpr[3]})
    env.update({"v%d" % k: v for k, v in vgpr.items() if k})
    env.update({"s%d" % k: v for k, v in sgpr.items()})
    entry = re.search(r"^(?:VSOut|PSOut) \w+\(([^)]*)\)", text, re.M)
    for m in re.finditer(r"\b(\w+) in(\d+) :", entry.group(1)):
        idx = int(m.group(2))
        word = u32 if m.group(1).startswith(("uint", "int")) else f32
        env["in%d" % idx] = tuple(word(interp_value(lane, idx, c)) for c in range(4))
    out = {}
    if exec_nodes(parse_block(entry_lines(text, entry), 0)[0], env, out) == "discard":
        out["@discard"] = [1, None, None, None]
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


def cs_env(lane, numthreads, gid, key, mem, lds, swz=None, layout=None, ftz=None):
    env = make_env(ftz)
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


def run_hlsl_cs(text, numthreads, gid, key, mem, lds, layout=None, ftz=None):
    entry = re.search(r"^\[numthreads[^\]]*\]\s*void \w+\(([^)]*)\)", text, re.M)
    body = entry_lines(text, entry)
    threads = numthreads[0] * numthreads[1] * numthreads[2]
    swz = Lds()
    envs = [cs_env(lane, numthreads, gid, key, mem, lds, swz, layout, ftz) for lane in range(threads)]
    dispatch = cs_dispatcher(body)
    if dispatch is None:
        run_cs_segments(cs_segments(body), envs)
        return
    preamble, blocks = dispatch
    parts = {start: cs_parts(nodes) for start, nodes in blocks.items()}
    for env in envs:
        exec_nodes(preamble, env, {})
    run_cs_dispatch(parts, envs)


def cs_segments(body):
    segments = [[]]
    depth = 0
    for line in body:
        if line == "_bar()":
            if depth:
                raise lift.Unsupported("cs_nested_barrier", 0)
            segments.append([])
            continue
        if line == "}":
            depth -= 1
        elif line.startswith("}"):
            depth -= 1
            if line.endswith("{"):
                depth += 1
        elif line.endswith("{"):
            depth += 1
        segments[-1].append(line)
    return segments


def run_cs_segments(segments, envs):
    gone = set()
    for segment in segments:
        nodes = parse_block(segment, 0)[0]
        for lane, env in enumerate(envs):
            if lane in gone:
                continue
            if exec_nodes(nodes, env, {}) == "return":
                gone.add(lane)


def cs_dispatcher(body):
    nodes = parse_block(body, 0)[0]
    for n, node in enumerate(nodes):
        if node[0] != "while" or node[1] != "true" or not node[2]:
            continue
        head = node[2][0]
        if head[0] != "if" or not re.match(r"^pc == \d+u$", head[1]):
            continue
        if len(node[2]) != 1:
            raise lift.Unsupported("cs_dispatch_body", 0)
        if nodes[n + 1:]:
            raise lift.Unsupported("cs_dispatch_trailer", 0)
        return nodes[:n], cs_dispatch_blocks(head)
    return None


def cs_dispatch_blocks(head):
    blocks = {}
    while head is not None:
        match = re.match(r"^pc == (\d+)u$", head[1])
        if match is None:
            raise lift.Unsupported("cs_dispatch_condition", 0)
        start = int(match.group(1))
        if start in blocks:
            raise lift.Unsupported("cs_dispatch_duplicate", 0)
        blocks[start] = head[2]
        tail = head[3]
        if len(tail) != 1:
            raise lift.Unsupported("cs_dispatch_tail", 0)
        if tail[0] == ("stmt", "break"):
            head = None
        elif tail[0][0] == "if":
            head = tail[0]
        else:
            raise lift.Unsupported("cs_dispatch_tail", 0)
    return blocks


def cs_parts(nodes):
    parts = [[]]
    for node in nodes:
        if node == ("stmt", "_bar()"):
            parts.append([])
            continue
        if node[0] != "stmt" and cs_barrier_inside(node):
            raise lift.Unsupported("cs_barrier_in_control_flow", 0)
        parts[-1].append(node)
    return parts


def cs_barrier_inside(node):
    if node == ("stmt", "_bar()"):
        return True
    for field in node[2:]:
        if isinstance(field, list) and any(cs_barrier_inside(child) for child in field):
            return True
    return False


def run_cs_dispatch(parts, envs):
    pc = [0] * len(envs)
    at = [0] * len(envs)
    steps = [0] * len(envs)
    out = {}
    while True:
        waiting = {}
        for lane, env in enumerate(envs):
            while pc[lane] is not None:
                block = parts.get(pc[lane])
                if block is None:
                    pc[lane] = None
                    break
                signal = exec_nodes(block[at[lane]], env, out)
                steps[lane] += 1
                if steps[lane] > STEP_CAP:
                    raise lift.Unsupported("hlsl_loop_cap", 0)
                if at[lane] + 1 < len(block):
                    if signal is not None:
                        raise lift.Unsupported("cs_barrier_after_control_flow", 0)
                    at[lane] += 1
                    waiting.setdefault((pc[lane], at[lane] - 1), []).append(lane)
                    break
                if signal == "continue":
                    pc[lane] = u32(env.get("pc", 0))
                    at[lane] = 0
                    continue
                if signal == "break":
                    pc[lane] = None
                    break
                raise lift.Unsupported("cs_block_fallthrough", 0)
        if not waiting:
            return
        if len(waiting) != 1:
            raise lift.Unsupported("cs_barrier_divergent", 0)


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
            if text == "discard":
                return "discard"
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
            m = re.match(r"^o\.(\w+) = (.*)$", text)
            if m:
                out[m.group(1)] = [Interp(env).run(m.group(2))] + [None] * 3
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

