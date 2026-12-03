"""Per-op test vectors: the ISA reference (Python, from the RDNA2 ISA) against the lifter's HLSL template evaluated on the CPU."""
import math
from fractions import Fraction
import shutil
import struct
import subprocess
import sys

import amdgcn
import evaluate as ev

import lift
import vectors_exec
import vectors_mtbuf
from evaluate import (bits, f16_round, f16_to_f32, f2i, f2u, f32, f32bits, flush_denormal_bits,
                      flushed, ftz_of, i2f, i32, set_flush, u2f, u32, u32 as U32)


def bfe(src, off, ln):
    off &= 31
    if ln >= 32:
        return u32(src) >> off
    return (u32(src) >> off) & ((1 << ln) - 1)


def bfe_i(src, off, ln):
    off &= 31
    if ln == 0:
        return 0
    v = (u32(src) >> off) & ((1 << ln) - 1)
    return u32(v - (1 << ln) if v & (1 << (ln - 1)) else v)


def bfi(s0, s1, s2):
    return (u32(s0) & u32(s2)) | (u32(s1) & ~u32(s2))


def fsh(a, b, c):
    sh = c & 31
    return u32(a) if sh == 0 else u32((u32(b) << (32 - sh)) | (u32(a) >> sh))


def med3(a, b, c, ftz=None):
    fa, fb, fc = flushed(f32(a), ftz), flushed(f32(b), ftz), flushed(f32(c), ftz)
    return f32bits(max(min(fa, fb), min(max(fa, fb), fc)))


def i24(x):
    return i32((u32(x) & 0xFFFFFF) | (0xFF000000 if u32(x) & 0x800000 else 0))


def fb(x):
    return f32bits(float(x))


def _call(fn, *a, ftz=None):
    flush = lambda v: f32(flush_denormal_bits(f32bits(v), ftz))
    try:
        return flush_denormal_bits(f32bits(fn(*[flush(v) for v in a])), ftz)
    except (OverflowError, ValueError):
        return 0xFFC00000


def ref_rcp(x):
    v = f32(flush_denormal_bits(u32(x), True))
    if math.isnan(v):
        return (u32(x) & 0x80000000) | 0x7FC00000
    if v == 0.0:
        return 0x7F800000 if math.copysign(1.0, v) > 0 else 0xFF800000
    if math.isinf(v):
        return 0 if v > 0 else 0x80000000
    return flush_denormal_bits(f32bits(1.0 / v), True)


def ref_rcp_iflag(x):
    b = u32(x)
    if (b & 0x7F800000) == 0:
        b &= 0x80000000
    return ref_rcp(b)


def ref_rsq(x):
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


def ref_sqrt(x):
    v = f32(flush_denormal_bits(u32(x), True))
    if math.isnan(v):
        return (u32(x) & 0x80000000) | 0x7FC00000
    if v < 0.0:
        return 0xFFC00000
    return flush_denormal_bits(f32bits(math.sqrt(v)), True)


def ref_sat(x, ftz=None):
    v = flushed(f32(x), ftz)
    return 0 if math.isnan(v) else flush_denormal_bits(f32bits(min(max(v, 0.0), 1.0)), ftz)


def ref_i2f(x):
    return f32bits(float(i32(x)))


def ref_u2f(x):
    return f32bits(float(u32(x)))


def ref_f2i(x, ftz=None):
    v = flushed(f32(x), ftz)
    if math.isnan(v):
        return 0
    if v <= -2147483649.0:
        return 0x80000000
    if v >= 2147483648.0:
        return 0x7FFFFFFF
    return u32(int(v))


def ref_f2u(x, ftz=None):
    v = flushed(f32(x), ftz)
    if math.isnan(v) or v <= 0.0:
        return 0
    if v >= 4294967296.0:
        return 0xFFFFFFFF
    return u32(int(v))


def ref_mulhi(a, b):
    return u32((u32(a) * u32(b)) >> 32)


def ref_mulhi_i(a, b):
    return u32((i32(a) * i32(b)) >> 32)


def ref_dot2c(a, b):
    ax, ay = f32(f16_to_f32(a)), f32(f16_to_f32(a >> 16))
    bx, by = f32(f16_to_f32(b)), f32(f16_to_f32(b >> 16))
    return f32bits(ax * bx + ay * by)


def ref_unpack_i8(v):
    v = u32(v)
    return [i32((v & 0xFF) << 24), i32(((v >> 8) & 0xFF) << 24), i32(((v >> 16) & 0xFF) << 24), i32(v & 0xFF000000)]


def ref_dot4c(a, b):
    return u32(sum(x * y for x, y in zip(ref_unpack_i8(a), ref_unpack_i8(b))))


def ref_bfrev(x):
    return int(format(u32(x), "032b")[::-1], 2)


def ref_ffbh(x):
    x = u32(x)
    return 32 - x.bit_length() if x else 0


def ref_ffbl(x):
    x = u32(x)
    return (x & -x).bit_length() - 1 if x else 32


def _mn(a, b):
    return b if a != a else (a if b != b else min(a, b))


def _mx(a, b):
    return b if a != a else (a if b != b else max(a, b))


def _round_keep_sign(fn, v):
    if not math.isfinite(v):
        return v
    r = fn(v)
    return float(math.copysign(r, v)) if r == 0 else float(r)


def _fl(v):
    return _round_keep_sign(math.floor, v)


def _ce(v):
    return _round_keep_sign(math.ceil, v)


def _tr(v):
    return _round_keep_sign(math.trunc, v)


def _rn(v):
    return _round_keep_sign(lambda x: math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5), v)


def _fr(v):
    return math.nan if not math.isfinite(v) else v - float(math.floor(v))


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


def fma_ref(a, b, c, ftz=None):
    a, b, c = flush_denormal_bits(u32(a), ftz), flush_denormal_bits(u32(b), ftz), flush_denormal_bits(u32(c), ftz)
    fa, fb, fc = f32(a), f32(b), f32(c)
    if math.isnan(fa) or math.isnan(fb) or math.isnan(fc):
        sig = f32bits(fa) if math.isnan(fa) else (f32bits(fb) if math.isnan(fb) else f32bits(fc))
        return (sig & 0x80000000) | 0x7FC00000
    if math.isinf(fa) or math.isinf(fb):
        if fa == 0.0 or fb == 0.0:
            return 0xFFC00000
        sgn = math.copysign(1.0, fa) * math.copysign(1.0, fb)
        if math.isinf(fc) and math.copysign(1.0, fc) != sgn:
            return 0xFFC00000
        return 0x7F800000 if sgn > 0 else 0xFF800000
    if math.isinf(fc):
        return f32bits(fc)
    res = to_frac(a) * to_frac(b) + to_frac(c)
    if res == 0:
        product_zero = (fa == 0.0 or fb == 0.0)
        product_negative = math.copysign(1.0, fa) * math.copysign(1.0, fb) < 0.0
        if product_zero and product_negative and math.copysign(1.0, fc) < 0.0:
            return 0x80000000
        return 0
    return flush_denormal_bits(from_frac(res), ftz)


def ftz_bits(b):
    b = u32(b)
    return (b & 0x80000000) if (b & 0x7F800000) == 0 else b


def mul_legacy_bits(a, b):
    sa, sb = ftz_bits(a), ftz_bits(b)
    if (sa & 0x7FFFFFFF) == 0 or (sb & 0x7FFFFFFF) == 0:
        return (sa ^ sb) & 0x80000000
    return ftz_bits(f32bits(f32(sa) * f32(sb)))


def ff(fn):
    return lambda a: _call(fn, f32(a))


def ff2(fn):
    return lambda a, b: _call(fn, f32(a), f32(b))


def ff3(fn):
    return lambda a, b, c: _call(fn, f32(a), f32(b), f32(c))


def cmpf(fn):
    return lambda a, b: 1 if fn(f32(a), f32(b)) else 0


def cmp(fn):
    return lambda a, b: 1 if fn(a, b) else 0


def scc(fn):
    return lambda a, b: 1 if fn(a, b) else 0


def ref_class_f32(a, b):
    word = u32(a)
    x = struct.unpack("<f", struct.pack("<I", word))[0]
    sign = word >> 31
    if math.isnan(x):
        bit = 1 if (word >> 22) & 1 else 0
    elif math.isinf(x):
        bit = 2 if sign else 9
    elif x == 0.0:
        bit = 5 if sign else 6
    elif abs(x) < 2.0 ** -126:
        bit = 4 if sign else 7
    else:
        bit = 3 if sign else 8
    return 1 if (1 << bit) & u32(b) else 0


REF = {
    "v_add_f32": ff2(lambda a, b: a + b), "v_sub_f32": ff2(lambda a, b: a - b), "v_subrev_f32": ff2(lambda a, b: b - a),
    "v_mul_f32": ff2(lambda a, b: a * b), "v_mul_legacy_f32": mul_legacy_bits,
    "v_min_f32": ff2(_mn), "v_max_f32": ff2(_mx),
    "v_and_b32": lambda a, b: u32(a & b), "v_or_b32": lambda a, b: u32(a | b), "v_xor_b32": lambda a, b: u32(a ^ b), "v_xnor_b32": lambda a, b: u32(~(a ^ b)),
    "v_lshlrev_b32": lambda a, b: u32(b << (a & 31)), "v_lshrrev_b32": lambda a, b: u32(b >> (a & 31)),
    "v_ashrrev_i32": lambda a, b: u32(i32(b) >> (a & 31)),
    "v_add_nc_u32": lambda a, b: u32(a + b), "v_sub_nc_u32": lambda a, b: u32(a - b), "v_subrev_nc_u32": lambda a, b: u32(b - a),
    "v_add_u32": lambda a, b: u32(a + b), "v_sub_u32": lambda a, b: u32(a - b), "v_subrev_u32": lambda a, b: u32(b - a),
    "v_add_i32": lambda a, b: u32(a + b), "v_sub_i32": lambda a, b: u32(a - b), "v_subrev_i32": lambda a, b: u32(b - a),
    "v_fmac_f32": fma_ref,
    "v_min_i32": lambda a, b: u32(min(i32(a), i32(b))), "v_max_i32": lambda a, b: u32(max(i32(a), i32(b))),
    "v_min_u32": lambda a, b: u32(min(a, b)), "v_max_u32": lambda a, b: u32(max(a, b)),
    "v_dot2c_f32_f16": ref_dot2c, "v_dot4c_i32_i8": ref_dot4c,
    "v_mul_i32_i24": lambda a, b: u32(i24(a) * i24(b)), "v_mul_hi_i32_i24": lambda a, b: u32((i24(a) * i24(b)) >> 32),
    "v_mul_u32_u24": lambda a, b: u32((a & 0xFFFFFF) * (b & 0xFFFFFF)), "v_mul_hi_u32_u24": lambda a, b: u32(((a & 0xFFFFFF) * (b & 0xFFFFFF)) >> 32),
    "v_cndmask_b32": lambda a, b, c: b if c & 1 else a,
    "v_cndmask_b32_vop2": lambda a, b: a,
    "v_mov_b32": lambda a: u32(a),
    "v_cvt_f32_i32": ref_i2f, "v_cvt_f32_u32": ref_u2f, "v_cvt_i32_f32": ref_f2i, "v_cvt_u32_f32": ref_f2u,
    "v_cvt_f32_ubyte0": lambda a: fb(a & 0xFF), "v_cvt_f32_ubyte1": lambda a: fb((a >> 8) & 0xFF),
    "v_cvt_f32_ubyte2": lambda a: fb((a >> 16) & 0xFF), "v_cvt_f32_ubyte3": lambda a: fb((a >> 24) & 0xFF),
    "v_rcp_f32": ref_rcp, "v_rcp_iflag_f32": ref_rcp_iflag, "v_rsq_f32": ref_rsq, "v_sqrt_f32": ref_sqrt,
    "v_rsq_clamp_f32": lambda a: ref_sat(ref_rsq(a)), "v_rcp_clamp_f32": lambda a: ref_sat(ref_rcp(a)),
    "v_floor_f32": ff(_fl), "v_ceil_f32": ff(_ce), "v_trunc_f32": ff(_tr),
    "v_rndne_f32": ff(_rn), "v_fract_f32": ff(_fr),
    "v_exp_f32": ff(lambda v: math.nan if math.isnan(v) else (2.0 ** v if -150 < v < 128 else (0.0 if v < 0 else math.inf))),
    "v_log_f32": ff(lambda v: math.log2(v) if v > 0 else (-math.inf if v == 0 else math.nan)),
    "v_sin_f32": ff(lambda v: math.sin(f32(f32bits(v * 6.283185307179586))) if math.isfinite(v) else math.nan), "v_cos_f32": ff(lambda v: math.cos(f32(f32bits(v * 6.283185307179586))) if math.isfinite(v) else math.nan),
    "v_not_b32": lambda a: u32(~a),
    "v_cvt_f16_f32": lambda a: u32(f16_round(f32(a))), "v_cvt_f32_f16": lambda a: f16_to_f32(a),
    "s_bitset1_b32": lambda a, d: u32(u32(d) | (1 << (u32(a) & 31))),
    "v_cvt_pkrtz_f16_f32": lambda a, b: u32(ev.f16_rtz(f32(a)) | (ev.f16_rtz(f32(b)) << 16)),
    "v_bfrev_b32": ref_bfrev, "v_ffbh_u32": ref_ffbh, "v_ffbl_b32": ref_ffbl,
    "v_ffbh_i32": ref_ffbh,
    "v_fma_f32": fma_ref,
    "v_mad_u32_u24": lambda a, b, c: u32((a & 0xFFFFFF) * (b & 0xFFFFFF) + c), "v_mad_i32_i24": lambda a, b, c: u32(i24(a) * i24(b) + c),
    "v_bfe_u32": lambda a, b, c: bfe(c, b, a), "v_bfi_b32": lambda a, b, c: bfi(c, a, b), "v_alignbit_b32": fsh,
    "v_alignbyte_b32": lambda a, b, c: fsh(a, b, (c & 3) * 8),
    "v_min3_f32": ff3(lambda a, b, c: _mn(_mn(a, b), c)), "v_max3_f32": ff3(lambda a, b, c: _mx(_mx(a, b), c)), "v_med3_f32": med3,
    "v_mul_lo_u32": lambda a, b: u32(a * b), "v_mul_hi_u32": ref_mulhi, "v_mul_hi_i32": ref_mulhi_i,
    "v_add3_u32": lambda a, b, c: u32(a + b + c), "v_add_nc_u32": lambda a, b: u32(a + b), "v_sub_nc_u32": lambda a, b: u32(a - b),
    "v_subrev_nc_u32": lambda a, b: u32(b - a),
    "v_lshrrev_b32": lambda a, b: u32(b >> (a & 31)), "v_ashrrev_i32": lambda a, b: u32(i32(b) >> (a & 31)),
    "v_lshlrev_b32": lambda a, b: u32(b << (a & 31)), "v_and_b32": lambda a, b: u32(a & b), "v_or_b32": lambda a, b: u32(a | b),
    "v_xor_b32": lambda a, b: u32(a ^ b), "v_xnor_b32": lambda a, b: u32(~(a ^ b)),
    "v_xad_u32": lambda a, b, c: u32(a + (b << (c & 31))), "v_lshl_add_u32": lambda a, b, c: u32((a << (b & 31)) + c),
    "v_perm_b32": lambda a, b, c: ev.perm_b32(a, b, c),
    "v_add_lshl_u32": lambda a, b, c: u32(a + (b << (c & 31))), "v_and_or_b32": lambda a, b, c: u32((a & b) | c),
    "v_or3_b32": lambda a, b, c: u32(a | b | c), "v_xor3_b32": lambda a, b, c: u32(a ^ b ^ c), "v_div_fmas_f32": fma_ref,
    "v_cmp_f_f32": lambda a, b: 0, "v_cmp_tru_f32": lambda a, b: 1, "v_cmp_class_f32": ref_class_f32,
    "v_cmp_lt_f32": cmpf(lambda a, b: a < b), "v_cmp_eq_f32": cmpf(lambda a, b: a == b), "v_cmp_le_f32": cmpf(lambda a, b: a <= b),
    "v_cmp_gt_f32": cmpf(lambda a, b: a > b), "v_cmp_lg_f32": cmpf(lambda a, b: a != b), "v_cmp_ge_f32": cmpf(lambda a, b: a >= b),
    "v_cmp_o_f32": cmpf(lambda a, b: not (math.isnan(a) or math.isnan(b))), "v_cmp_u_f32": cmpf(lambda a, b: math.isnan(a) or math.isnan(b)),
    "v_cmp_nge_f32": cmpf(lambda a, b: not (a >= b)), "v_cmp_nlg_f32": cmpf(lambda a, b: not (a != b)), "v_cmp_ngt_f32": cmpf(lambda a, b: not (a > b)),
    "v_cmp_nle_f32": cmpf(lambda a, b: not (a <= b)), "v_cmp_neq_f32": cmpf(lambda a, b: not (a == b)), "v_cmp_nlt_f32": cmpf(lambda a, b: not (a < b)),
    "v_cmp_lt_i32": cmp(lambda a, b: i32(a) < i32(b)), "v_cmp_eq_i32": cmp(lambda a, b: i32(a) == i32(b)), "v_cmp_le_i32": cmp(lambda a, b: i32(a) <= i32(b)),
    "v_cmp_gt_i32": cmp(lambda a, b: i32(a) > i32(b)), "v_cmp_ne_i32": cmp(lambda a, b: i32(a) != i32(b)), "v_cmp_ge_i32": cmp(lambda a, b: i32(a) >= i32(b)),
    "v_cmp_lt_u32": cmp(lambda a, b: u32(a) < u32(b)), "v_cmp_eq_u32": cmp(lambda a, b: a == b), "v_cmp_le_u32": cmp(lambda a, b: a <= b),
    "v_cmp_gt_u32": cmp(lambda a, b: a > b), "v_cmp_ne_u32": cmp(lambda a, b: a != b), "v_cmp_ge_u32": cmp(lambda a, b: a >= b),
    "s_add_u32": lambda a, b: u32(a + b), "s_add_i32": lambda a, b: u32(a + b), "s_addc_u32": lambda a, b, scc: u32(a + b + (scc & 1)),
    "s_sub_u32": lambda a, b: u32(a - b), "s_sub_i32": lambda a, b: u32(a - b), "s_subb_u32": lambda a, b, scc: u32(a - b - (scc & 1)),
    "s_min_i32": lambda a, b: u32(min(i32(a), i32(b))), "s_max_i32": lambda a, b: u32(max(i32(a), i32(b))),
    "s_min_u32": lambda a, b: u32(min(a, b)), "s_max_u32": lambda a, b: u32(max(a, b)),
    "s_cselect_b32": lambda a, b, scc: u32(a) if scc & 1 else u32(b),
    "s_and_b32": lambda a, b: u32(a & b), "s_or_b32": lambda a, b: u32(a | b), "s_xor_b32": lambda a, b: u32(a ^ b),
    "s_andn2_b32": lambda a, b: u32(a & ~b), "s_orn2_b32": lambda a, b: u32(a | ~b), "s_nand_b32": lambda a, b: u32(~(a & b)),
    "s_nor_b32": lambda a, b: u32(~(a | b)), "s_xnor_b32": lambda a, b: u32(~(a ^ b)),
    "s_lshl_b32": lambda a, b: u32(a << (b & 31)), "s_lshr_b32": lambda a, b: u32(a >> (b & 31)),
    "s_ashr_i32": lambda a, b: u32(i32(a) >> (b & 31)),
    "s_bfm_b32": lambda a, b: u32((((1 << (a & 31)) - 1) << (b & 31))),
    "s_mul_i32": lambda a, b: u32(a * b),
    "s_bfe_u32": lambda a, b: bfe(b, a & 0x7F, (a >> 16) & 0x7F), "s_bfe_i32": lambda a, b: bfe_i(b, a & 0x7F, (a >> 16) & 0x7F),
    "s_absdiff_i32": lambda a, b: u32(i32(a) - i32(b)) if i32(a) >= i32(b) else u32(i32(b) - i32(a)), "s_mul_hi_u32": ref_mulhi, "s_mul_hi_i32": ref_mulhi_i,
    "s_mov_b32": lambda a: u32(a), "s_mov_b64": lambda a: u32(a), "s_not_b32": lambda a: u32(~a), "s_brev_b32": ref_bfrev,
    "s_ff1_i32_b32": ref_ffbl, "s_flbit_i32_b32": ref_ffbh,
    "s_abs_i32": lambda a: u32(abs(i32(a))),
    "s_sext_i32_i8": lambda a: u32((a & 0xFF) - (0x100 if a & 0x80 else 0)), "s_sext_i32_i16": lambda a: u32((a & 0xFFFF) - (0x10000 if a & 0x8000 else 0)),
    "s_cmp_eq_i32": scc(lambda a, b: i32(a) == i32(b)), "s_cmp_lg_i32": scc(lambda a, b: i32(a) != i32(b)),
    "s_cmp_gt_i32": scc(lambda a, b: i32(a) > i32(b)), "s_cmp_ge_i32": scc(lambda a, b: i32(a) >= i32(b)),
    "s_cmp_lt_i32": scc(lambda a, b: i32(a) < i32(b)), "s_cmp_le_i32": scc(lambda a, b: i32(a) <= i32(b)),
    "s_cmp_eq_u32": scc(lambda a, b: a == b), "s_cmp_lg_u32": scc(lambda a, b: a != b),
    "s_cmp_gt_u32": scc(lambda a, b: a > b), "s_cmp_ge_u32": scc(lambda a, b: a >= b),
    "s_cmp_lt_u32": scc(lambda a, b: a < b), "s_cmp_le_u32": scc(lambda a, b: a <= b),
}
REF[("vop2", "v_cndmask_b32")] = lambda a, b, c: u32(b) if c else u32(a)

SCC_REF = {
    "s_add_u32": lambda a, b, d, scc: 1 if a + b > 0xFFFFFFFF else 0,
    "s_add_i32": lambda a, b, d, scc: 1 if a + b > 0xFFFFFFFF else 0,
    "s_addc_u32": lambda a, b, d, scc: 1 if a + b + scc > 0xFFFFFFFF else 0,
    "s_sub_u32": lambda a, b, d, scc: 1 if a < b else 0,
    "s_sub_i32": lambda a, b, d, scc: 1 if a < b else 0,
    "s_subb_u32": lambda a, b, d, scc: 1 if a < b + scc else 0,
    "s_min_i32": lambda a, b, d, scc: 1 if i32(a) < i32(b) else 0,
    "s_max_i32": lambda a, b, d, scc: 1 if i32(a) < i32(b) else 0,
    "s_min_u32": lambda a, b, d, scc: 1 if a < b else 0,
    "s_max_u32": lambda a, b, d, scc: 1 if a < b else 0,
}
def ref_logic(name, a, b):
    if name == "s_and_b32":
        return a & b
    if name == "s_or_b32":
        return a | b
    if name == "s_xor_b32":
        return a ^ b
    if name == "s_andn2_b32":
        return a & ~b
    if name == "s_orn2_b32":
        return a | ~b
    if name == "s_nand_b32":
        return ~(a & b)
    if name == "s_nor_b32":
        return ~(a | b)
    if name == "s_xnor_b32":
        return ~(a ^ b)
    if name == "s_lshl_b32":
        return a << (b & 31)
    if name == "s_lshr_b32":
        return a >> (b & 31)
    return i32(a) >> (b & 31)


for _n in ("s_and_b32", "s_or_b32", "s_xor_b32", "s_andn2_b32", "s_orn2_b32", "s_nand_b32", "s_nor_b32", "s_xnor_b32", "s_lshl_b32", "s_lshr_b32", "s_ashr_i32"):
    SCC_REF[_n] = (lambda nm: lambda a, b, d, scc: 1 if u32(ref_logic(nm, a, b)) != 0 else 0)(_n)

APPROX = {"v_rcp_f32", "v_rsq_f32", "v_sqrt_f32", "v_exp_f32", "v_log_f32", "v_sin_f32", "v_cos_f32", "v_rsq_clamp_f32", "v_rcp_clamp_f32"}
U = [0x00000000, 0x00000001, 0x00000002, 0x00000003, 0x0000007F, 0x000000FF, 0x00000100, 0x0000FFFF, 0x00010000, 0x12345678, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xDEADBEEF, 0xFFFFFFFF, 0x00F0F0F0, 0xF0F0F0F0, 0xFF00FF00, 0x0F0F0F0F, 0x08080808]
Fv = [0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x40000000, 0x3F000000, 0x3FC00000, 0xBFC00000, 0x40490FDB, 0x7F800000, 0xFF800000, 0x7FC00000, 0x00800000, 0x00000001, 0x4F000000, 0xCF000000, 0x4B7FFFFF, 0x43480000]


def inputs_for(op, arity):
    pool = Fv if any(k in op for k in ("f32", "f16", "sqrt", "rcp", "rsq", "sin", "cos", "exp", "log", "floor", "ceil", "trunc", "rndne", "fract")) and "i32" not in op[5:] and "u32" not in op[5:] else U
    if op in ("v_cvt_f32_f16",):
        pool = [0x0000, 0x3C00, 0xBC00, 0x7BFF, 0x7C00, 0x8000]
    if op in ("v_cvt_f16_f32",):
        pool = Fv
    if op in ("v_dot2c_f32_f16", "v_dot4c_i32_i8"):
        pool = [0x3C003C00, 0xBC004000, 0x010201FF, 0xFF02FF03, 0, 0xFFFFFFFF]
    if op in ("v_cmp_class_f32", "v_cmpx_class_f32"):
        values = [0x7F800001, 0x7FC00000, 0xFF800000, 0x7F800000, 0x80000001, 0x00000001, 0x80000000, 0x00000000, 0xBF800000, 0x3F800000]
        masks = [0x3FF, 0x000] + [1 << k for k in range(10)]
        return [(v, m) for v in values for m in masks]
    out = []
    if arity == 1:
        return [(a,) for a in pool]
    if arity == 2:
        return [(pool[i], pool[(i * 7 + 3) % len(pool)]) for i in range(len(pool))] + [(pool[i], pool[i]) for i in range(0, len(pool), 3)]
    if arity == 3:
        return [(pool[i], pool[(i * 5 + 1) % len(pool)], pool[(i * 3 + 2) % len(pool)]) for i in range(len(pool))]
    return []


def program_cases():
    def ins(offset, fmt, name, opcode, size, fields):
        fields = dict(fields)
        fields.setdefault("literal", None)
        return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)

    def sgpr(index):
        return amdgcn.Operand("sgpr", index)

    def exp_mrt(offset, srcs, size=8):
        return ins(offset, "exp", "exp", 0, size, {"target": 0, "en": (True, True, False, False), "done": True,
                                                   "compr": False, "vm": True, "src": list(srcs) + [0, 0]})

    endpgm = lambda off: ins(off, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})
    loop = [
        ins(0, "sop1", "s_mov_b32", 3, 4, {"sdst": 0, "ssrc0": 128}),
        ins(4, "sop2", "s_add_u32", 0, 4, {"sdst": 0, "ssrc0": 0, "ssrc1": 129, "op_byte3": 0}),
        ins(8, "sopc", "s_cmp_lt_u32", 3, 4, {"ssrc0": 0, "ssrc1": 136}),
        ins(12, "sopp", "s_cbranch_scc1", 132, 4, {"simm16": 0xFFFD, "simm16_signed": -3}),
        ins(16, "vop1", "v_mov_b32", 1, 4, {"vdst": 0, "src0": sgpr(0)}),
        exp_mrt(20, [0, 0]),
        endpgm(28),
    ]
    pair = [
        ins(0, "sop1", "s_mov_b64", 4, 4, {"sdst": 2, "ssrc0": 4}),
        ins(4, "vop1", "v_mov_b32", 1, 4, {"vdst": 0, "src0": sgpr(2)}),
        ins(8, "vop1", "v_mov_b32", 1, 4, {"vdst": 1, "src0": sgpr(3)}),
        exp_mrt(12, [0, 1]),
        endpgm(20),
    ]
    exec_pair = [
        ins(0, "sop1", "s_mov_b64", 4, 4, {"sdst": 0, "ssrc0": 126}),
        ins(4, "vop1", "v_mov_b32", 1, 4, {"vdst": 0, "src0": sgpr(0)}),
        ins(8, "vop1", "v_mov_b32", 1, 4, {"vdst": 1, "src0": sgpr(1)}),
        exp_mrt(12, [0, 1]),
        endpgm(20),
    ]
    forward = [
        ins(0, "sopc", "s_cmp_lt_u32", 3, 4, {"ssrc0": 128, "ssrc1": 129}),
        ins(4, "sopp", "s_cbranch_scc0", 132, 4, {"simm16": 3, "simm16_signed": 3}),
        ins(8, "vop1", "v_mov_b32", 1, 4, {"vdst": 0, "src0": sgpr(0)}),
        exp_mrt(12, [0, 0]),
        endpgm(20),
    ]
    rows = []
    for name, code in (("loop", loop), ("pair", pair), ("exec_pair", exec_pair), ("forward", forward)):
        try:
            lifter, ins_list = lift.lift_function(None, "ps", {}, ins=code)
            text = lifter.render()
        except Exception as e:
            rows.append((name, "LIFT " + type(e).__name__ + ": " + str(e)[:60]))
            continue
        if name == "loop":
            want_mode = "blocks"
        elif name == "forward":
            want_mode = "structured"
        else:
            want_mode = "structured"
        if lifter.mode != want_mode:
            rows.append((name, "MODE %s != %s" % (lifter.mode, want_mode)))
            continue
        bad = 0
        try:
            for lane in range(4):
                isa = ev.Isa(ins_list, lane, 0).run()
                hl = ev.render_env(text, lane)
                for tgt in sorted(set(isa) | set(hl)):
                    for k in range(4):
                        want = isa.get(tgt, [None] * 4)[k]
                        got = hl.get(tgt, [None] * 4)[k]
                        if want is None:
                            continue
                        got_bits = bits(got) if isinstance(got, float) else got
                        if not ev.same_bits(want, got_bits):
                            bad += 1
        except (lift.Unsupported, ValueError, KeyError, IndexError, TypeError, ZeroDivisionError) as e:
            rows.append((name, "EVAL " + type(e).__name__ + ": " + str(e)[:60]))
            continue
        rows.append((name, "lane_mismatch=%d" % bad if bad else "ok"))
    return rows


def pair_ops():
    def ins(offset, fmt, name, opcode, size, fields):
        fields = dict(fields)
        fields.setdefault("literal", None)
        return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)

    def sgpr(index):
        return amdgcn.Operand("sgpr", index)

    def exp_pair(offset, srcs):
        return ins(offset, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                                "compr": False, "vm": True, "src": list(srcs) + [0, 0]})

    def tail(offset, count=2):
        return [ins(offset + 4 * k, "vop1", "v_mov_b32", 1, 4, {"vdst": k, "src0": sgpr(4 + k)})
                for k in range(count)]

    cases = []
    for name, opcode in (("s_and_b64", 0xF), ("s_or_b64", 0x11), ("s_xor_b64", 0x13), ("s_andn2_b64", 0x15),
                         ("s_orn2_b64", 0x17), ("s_nand_b64", 0x19), ("s_nor_b64", 0x1B), ("s_xnor_b64", 0x1D),
                         ("s_lshl_b64", 0x1F), ("s_lshr_b64", 0x21)):
        cases.append((name, [ins(0, "sop2", name, opcode, 4, {"sdst": 4, "ssrc0": 0, "ssrc1": 2, "op_byte3": 0})]
                      + tail(4) + [exp_pair(12, [0, 1]), ins(20, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})]))
    cases.append(("s_cselect_b64", [
        ins(0, "sopc", "s_cmp_lt_u32", 3, 4, {"ssrc0": 0, "ssrc1": 2}),
        ins(4, "sop2", "s_cselect_b64", 0xB, 4, {"sdst": 4, "ssrc0": 0, "ssrc1": 2, "op_byte3": 0})]
        + tail(8) + [exp_pair(16, [0, 1]), ins(24, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})]))
    for name, opcode in (("s_wqm_b64", 0xA), ("s_not_b64", 0x8), ("s_and_saveexec_b64", 0x24), ("s_or_saveexec_b64", 0x25)):
        cases.append((name, [ins(0, "sop1", name, opcode, 4, {"sdst": 4, "ssrc0": 2})]
                      + tail(4) + [exp_pair(12, [0, 1]), ins(20, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})]))
    for name, opcode in (("s_bcnt1_i32_b64", 0x10), ("s_ff1_i32_b64", 0x14)):
        cases.append((name, [ins(0, "sop1", name, opcode, 4, {"sdst": 4, "ssrc0": 0})]
                      + tail(4, 1) + [exp_pair(8, [0, 0]), ins(16, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})]))
    rows = []
    for name, code in cases:
        try:
            lifter, ins_list = lift.lift_function(None, "ps", {}, ins=code)
            text = lifter.render()
            bad = 0
            for lane in range(4):
                isa = ev.Isa(ins_list, lane, 0, stage="ps").run()
                hl = ev.render_env(text, lane)
                for tgt in sorted(set(isa) | set(hl)):
                    for k in range(4):
                        want = isa.get(tgt, [None] * 4)[k]
                        got = hl.get(tgt, [None] * 4)[k]
                        if want is None:
                            continue
                        got_bits = bits(got) if isinstance(got, float) else got
                        if not ev.same_bits(want, got_bits):
                            bad += 1
            rows.append((name, "lane_mismatch=%d" % bad if bad else "ok"))
        except Exception as e:
            rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
    return rows

INLINE64_PROGRAMS = (
    ("s_xor_b64 -1", (0xBE8203C1, 0xBE8303C1, 0x8980C102, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_xor_b64 s[0:1], s[2:3], -1", (0x00000000, 0x00000000)),
    ("s_andn2_b64 -1", (0xBE8203C1, 0xBE8303C1, 0x8A80C102, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_andn2_b64 s[0:1], s[2:3], -1", (0x00000000, 0x00000000)),
    ("s_mov_b64 -1", (0xBE8004C1, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 0,
     "s_mov_b64 s[0:1], -1", (0xFFFFFFFF, 0xFFFFFFFF)),
    ("s_not_b64 -1", (0xBE8008C1, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 0,
     "s_not_b64 s[0:1], -1", (0x00000000, 0x00000000)),
    ("s_xor_b64 -1.0", (0xBE8203C1, 0xBE8303C1, 0x8980F302, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_xor_b64 s[0:1], s[2:3], -1.0", (0xFFFFFFFF, 0x400FFFFF)),
    ("s_mov_b64 -1.0", (0xBE8004F3, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 0,
     "s_mov_b64 s[0:1], -1.0", (0x00000000, 0xBFF00000)),
    ("s_xor_b64 1/2pi", (0xBE800480, 0x8980F800, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 1,
     "s_xor_b64 s[0:1], s[0:1], 0.15915494309189532", (0x6DC9C882, 0x3FC45F30)),
    ("s_xor_b64 1.0", (0xBE800480, 0x8980F200, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 1,
     "s_xor_b64 s[0:1], s[0:1], 1.0", (0x00000000, 0x3FF00000)),
    ("s_xor_b64 64", (0xBE800480, 0x8980C000, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 1,
     "s_xor_b64 s[0:1], s[0:1], 64", (0x00000040, 0x00000000)),
    ("s_xor_b64 -16", (0xBE8203C1, 0xBE8303C1, 0x8980D002, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_xor_b64 s[0:1], s[2:3], -16", (0x0000000F, 0x00000000)),
)


def inline64_ops():
    rows = []
    llvm = shutil.which("llvm-mc")
    for name, dwords, at, text, want in INLINE64_PROGRAMS:
        body = struct.pack("<%dI" % len(dwords), *dwords)
        bad = []
        if llvm:
            proc = subprocess.run([llvm, "--disassemble", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1030"],
                                  input=" ".join("0x%02x" % b for b in body) + chr(10), capture_output=True, text=True)
            dis = [line.strip() for line in proc.stdout.splitlines() if line.strip() and not line.startswith("<stdin>")]
            if proc.returncode == 0 and len(dis) > at and dis[at] != text:
                bad.append("llvm-mc reads %s" % dis[at])
        try:
            lifter, ins_list = lift.lift_function(None, "ps", {}, ins=amdgcn.decode(body))
            rendered = lifter.render()
        except Exception as e:
            rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
            continue
        for lane in range(4):
            isa = ev.Isa(ins_list, lane, 0, stage="ps").run()
            hl = ev.render_env(rendered, lane)
            for k in (0, 1):
                word = (isa.get("mrt0") or [None] * 4)[k]
                if word is None or (word & 0xFFFFFFFF) != want[k]:
                    bad.append("isa[%d]=%s" % (k, "none" if word is None else "%08x" % (word & 0xFFFFFFFF)))
                got = (hl.get("mrt0") or [None] * 4)[k]
                got = bits(got) if isinstance(got, float) else got
                if got is None or (got & 0xFFFFFFFF) != want[k]:
                    bad.append("hlsl[%d]=%s" % (k, "none" if got is None else "%08x" % (got & 0xFFFFFFFF)))
        rows.append((name, "; ".join(bad[:2]) if bad else "ok"))
    return rows


def texture_ops():
    def ins(offset, fmt, name, opcode, size, fields):
        return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)

    def tex(offset, name, opcode, vdst, vaddr, dmask, **extra):
        f = {"dim": 1, "nsa": 0, "a16": False, "tfe": False, "lwe": False, "unorm": False, "vaddr_hi": [],
             "vdst": vdst, "vaddr": vaddr, "srsrc": 8, "ssamp": 4, "dmask": dmask}
        f.update(extra)
        return ins(offset, "mimg", name, opcode, 8 + 4 * f["nsa"], f)

    def interp(offset, name, opcode, vdst, vaddr, chan):
        return ins(offset, "vintrp", name, opcode, 4, {"op": opcode, "vdst": vdst, "vaddr": vaddr, "attr": 0, "attrchan": chan})

    def mix(offset, vdst, src0, src1, src2, op_sel=(0, 0, 0), hi=(False, False, False)):
        return ins(offset, "vop3p", "v_fma_mix_f32", 0x20, 8,
                   {"op": 0x20, "vdst": vdst, "clamp": False, "omod": 0, "neg": (0, 0, 0), "abs": (0, 0, 0),
                    "op_sel": (op_sel[0], op_sel[1], op_sel[2], 1 if hi[2] else 0), "hi": hi,
                    "src0": src0, "src1": src1, "src2": src2})

    def interp16(offset, name, opcode, vdst, chan, src1=0, high=False):
        return ins(offset, "vop3", name, opcode, 8,
                   {"op": opcode, "vdst": vdst, "attr": 2, "attrchan": chan, "high": high,
                    "clamp": False, "omod": 0, "neg": (0, 0, 0), "abs": (0, 0, 0), "op_sel": (0, 0, 0, 0),
                    "src1": amdgcn.Operand("vgpr", src1), "src2": amdgcn.Operand("vgpr", 0)})

    def exp_mrt(offset, srcs):
        return ins(offset, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, True, True), "done": True, "compr": False, "vm": True, "src": list(srcs)})

    def end(offset):
        return ins(offset, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})

    def coords(offset):
        return [ins(offset, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("sgpr", 4)}),
                ins(offset + 4, "vop1", "v_mov_b32", 1, 4, {"vdst": 3, "src0": amdgcn.Operand("sgpr", 5)})]

    cases = [
        ("image_load", coords(0) + [tex(8, "image_load", 0, 4, 2, 0xF), exp_mrt(16, [4, 5, 6, 7]), end(24)]),
        ("image_load_dmask_5", coords(0) + [tex(8, "image_load", 0, 4, 2, 0x5), exp_mrt(16, [4, 4, 5, 5]), end(24)]),
        ("image_sample_lz", coords(0) + [tex(8, "image_sample_lz", 39, 4, 2, 0xF), exp_mrt(16, [4, 5, 6, 7]), end(24)]),
        ("image_sample_l", coords(0) + [tex(8, "image_sample_l", 36, 4, 2, 0xF), exp_mrt(16, [4, 5, 6, 7]), end(24)]),
        ("image_sample_b", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 0, "src0": amdgcn.Operand("fconst", 3.0)}),
                            ins(4, "vop1", "v_mov_b32", 1, 4, {"vdst": 1, "src0": amdgcn.Operand("fconst", 1.0)}),
                            ins(8, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 2.0)}),
                            tex(12, "image_sample_b", 37, 4, 0, 0xF), exp_mrt(20, [4, 5, 6, 7]), end(28)]),
        ("image_sample_d_lead", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 0, "src0": amdgcn.Operand("fconst", 5.0)}),
                                 ins(4, "vop1", "v_mov_b32", 1, 4, {"vdst": 1, "src0": amdgcn.Operand("fconst", 6.0)}),
                                 ins(8, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 7.0)}),
                                 ins(12, "vop1", "v_mov_b32", 1, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 8.0)}),
                                 ins(16, "vop1", "v_mov_b32", 1, 4, {"vdst": 4, "src0": amdgcn.Operand("fconst", 1.5)}),
                                 ins(20, "vop1", "v_mov_b32", 1, 4, {"vdst": 5, "src0": amdgcn.Operand("fconst", 2.5)}),
                                 tex(24, "image_sample_d", 0x22, 6, 0, 0xF), exp_mrt(32, [6, 7, 8, 9]), end(40)]),
        ("image_gather4_lz", coords(0) + [tex(8, "image_gather4_lz", 71, 4, 2, 0x2), exp_mrt(16, [4, 5, 6, 7]), end(24)]),
        ("image_sample_lz_a16", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("sgpr", 4)}),
                                 tex(4, "image_sample_lz", 39, 4, 2, 0xF, a16=True), exp_mrt(12, [4, 5, 6, 7]), end(20)]),
        ("image_sample_lz_nsa", coords(0) + [ins(8, "vop1", "v_mov_b32", 1, 4, {"vdst": 9, "src0": amdgcn.Operand("sgpr", 6)}),
                                             tex(12, "image_sample_lz", 39, 4, 2, 0xF, nsa=1, vaddr_hi=[9, 0, 0]),
                                             exp_mrt(24, [4, 5, 6, 7]), end(32)]),
        ("interp_pair_f16", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 6, "src0": amdgcn.Operand("fconst", 2.0)}),
                             interp16(4, "v_interp_p1ll_f16", 0x742, 4, 1),
                             interp16(12, "v_interp_p2_f16", 0x75A, 6, 1, src1=1),
                             exp_mrt(20, [6, 6, 6, 6]), end(28)]),
        ("interp_p2_f16_keeps_the_high_half", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 6, "src0": amdgcn.Operand("fconst", 2.0)}),
                                               interp16(4, "v_interp_p1ll_f16", 0x742, 4, 2),
                                               interp16(12, "v_interp_p2_f16", 0x75A, 6, 2, src1=1),
                                               exp_mrt(20, [6, 6, 6, 6]), end(28)]),
        ("fma_mix_f32_f32_sources", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 1.5)}),
                                      ins(4, "vop1", "v_mov_b32", 1, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
                                      mix(8, 4, amdgcn.Operand("vgpr", 2), amdgcn.Operand("vgpr", 3), amdgcn.Operand("fconst", 0.0)),
                                      exp_mrt(16, [4, 4, 4, 4]), end(24)]),
        ("fma_mix_f32_f16_low", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 1.5)}),
                                 ins(4, "vop1", "v_mov_b32", 1, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
                                 mix(8, 4, amdgcn.Operand("vgpr", 2), amdgcn.Operand("vgpr", 3), amdgcn.Operand("vgpr", 3),
                                     hi=(True, True, False)),
                                 exp_mrt(16, [4, 4, 4, 4]), end(24)]),
        ("fma_mix_f32_f16_high", [ins(0, "vop1", "v_mov_b32", 1, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 1.5)}),
                                  mix(4, 4, amdgcn.Operand("vgpr", 2), amdgcn.Operand("vgpr", 2), amdgcn.Operand("vgpr", 2),
                                      op_sel=(1, 1, 1), hi=(True, True, True)),
                                  exp_mrt(12, [4, 4, 4, 4]), end(20)]),
        ("interp_pair", [interp(0, "v_interp_p1_f32", 0, 2, 0, 0), interp(4, "v_interp_p1_f32", 0, 3, 0, 1),
                         interp(8, "v_interp_p2_f32", 1, 2, 1, 0), interp(12, "v_interp_p2_f32", 1, 3, 1, 1),
                         tex(16, "image_sample_lz", 39, 4, 2, 0xF), exp_mrt(24, [4, 5, 6, 7]), end(32)]),
    ]
    split = {"in": [{"semantic": "TEXCOORD", "index": 1, "system": 0, "type": "float4", "register": 1, "mask": 3, "rw": 3},
                    {"semantic": "TEXCOORD", "index": 5, "system": 0, "type": "float4", "register": 1, "mask": 12, "rw": 12}],
             "out": []}
    cases.append(("interp_split_register", [interp(0, "v_interp_p1_f32", 0, 2, 0, 0), interp(4, "v_interp_p1_f32", 0, 3, 0, 3),
                                            interp(8, "v_interp_p2_f32", 1, 2, 1, 0), interp(12, "v_interp_p2_f32", 1, 3, 1, 3),
                                            exp_mrt(16, [2, 3, 2, 3]), end(24)]))
    rows = []
    for case in cases:
        name, code = case[0], case[1]
        sig = case[2] if len(case) > 2 else {}
        try:
            lifter, ins_list = lift.lift_function(None, "ps", sig, ins=code)
            text = lifter.render()
            bad = 0
            for lane in range(4):
                isa = ev.Isa(ins_list, lane, 0).run()
                hl = ev.render_env(text, lane)
                for tgt in sorted(set(isa) | set(hl)):
                    for k in range(4):
                        want = isa.get(tgt, [None] * 4)[k]
                        got = hl.get(tgt, [None] * 4)[k]
                        if want is None:
                            continue
                        got_bits = bits(got) if isinstance(got, float) else got
                        if not ev.same_bits(want, got_bits):
                            bad += 1
            if sig and not any(line.startswith("float4 in0 : TEXCOORD1") for line in text.splitlines()):
                bad += 1
            rows.append((name, "lane_mismatch=%d" % bad if bad else "ok"))
        except Exception as e:
            rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
    return rows

INLINE64_PROGRAMS = (
    ("s_xor_b64 -1", (0xBE8203C1, 0xBE8303C1, 0x8980C102, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_xor_b64 s[0:1], s[2:3], -1", (0x00000000, 0x00000000)),
    ("s_andn2_b64 -1", (0xBE8203C1, 0xBE8303C1, 0x8A80C102, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_andn2_b64 s[0:1], s[2:3], -1", (0x00000000, 0x00000000)),
    ("s_mov_b64 -1", (0xBE8004C1, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 0,
     "s_mov_b64 s[0:1], -1", (0xFFFFFFFF, 0xFFFFFFFF)),
    ("s_not_b64 -1", (0xBE8008C1, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 0,
     "s_not_b64 s[0:1], -1", (0x00000000, 0x00000000)),
    ("s_xor_b64 -1.0", (0xBE8203C1, 0xBE8303C1, 0x8980F302, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_xor_b64 s[0:1], s[2:3], -1.0", (0xFFFFFFFF, 0x400FFFFF)),
    ("s_mov_b64 -1.0", (0xBE8004F3, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 0,
     "s_mov_b64 s[0:1], -1.0", (0x00000000, 0xBFF00000)),
    ("s_xor_b64 1/2pi", (0xBE800480, 0x8980F800, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 1,
     "s_xor_b64 s[0:1], s[0:1], 0.15915494309189532", (0x6DC9C882, 0x3FC45F30)),
    ("s_xor_b64 1.0", (0xBE800480, 0x8980F200, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 1,
     "s_xor_b64 s[0:1], s[0:1], 1.0", (0x00000000, 0x3FF00000)),
    ("s_xor_b64 64", (0xBE800480, 0x8980C000, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 1,
     "s_xor_b64 s[0:1], s[0:1], 64", (0x00000040, 0x00000000)),
    ("s_xor_b64 -16", (0xBE8203C1, 0xBE8303C1, 0x8980D002, 0x7E000200, 0x7E020201, 0xF8001803, 0x00000100, 0xBF810000), 2,
     "s_xor_b64 s[0:1], s[2:3], -16", (0x0000000F, 0x00000000)),
)


def inline64_ops():
    rows = []
    llvm = shutil.which("llvm-mc")
    for name, dwords, at, text, want in INLINE64_PROGRAMS:
        body = struct.pack("<%dI" % len(dwords), *dwords)
        bad = []
        if llvm:
            proc = subprocess.run([llvm, "--disassemble", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx1030"],
                                  input=" ".join("0x%02x" % b for b in body) + chr(10), capture_output=True, text=True)
            dis = [line.strip() for line in proc.stdout.splitlines() if line.strip() and not line.startswith("<stdin>")]
            if proc.returncode == 0 and len(dis) > at and dis[at] != text:
                bad.append("llvm-mc reads %s" % dis[at])
        try:
            lifter, ins_list = lift.lift_function(None, "ps", {}, ins=amdgcn.decode(body))
            rendered = lifter.render()
        except Exception as e:
            rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
            continue
        for lane in range(4):
            isa = ev.Isa(ins_list, lane, 0, stage="ps").run()
            hl = ev.render_env(rendered, lane)
            for k in (0, 1):
                word = (isa.get("mrt0") or [None] * 4)[k]
                if word is None or (word & 0xFFFFFFFF) != want[k]:
                    bad.append("isa[%d]=%s" % (k, "none" if word is None else "%08x" % (word & 0xFFFFFFFF)))
                got = (hl.get("mrt0") or [None] * 4)[k]
                got = bits(got) if isinstance(got, float) else got
                if got is None or (got & 0xFFFFFFFF) != want[k]:
                    bad.append("hlsl[%d]=%s" % (k, "none" if got is None else "%08x" % (got & 0xFFFFFFFF)))
        rows.append((name, "; ".join(bad[:2]) if bad else "ok"))
    return rows


def image_lead_positions():
    def decoded(name, opcode, size, fields):
        return amdgcn.Decoded(0, "mimg", opcode, name, [0] * (size // 4), fields)

    def sample_b_with(bias_bits):
        code = [
            amdgcn.Decoded(0, "vop1", 1, "v_mov_b32", [0], {"vdst": 0, "src0": amdgcn.Operand("fconst", bias_bits)}),
            amdgcn.Decoded(4, "vop1", 1, "v_mov_b32", [0], {"vdst": 1, "src0": amdgcn.Operand("fconst", 1.0)}),
            amdgcn.Decoded(8, "vop1", 1, "v_mov_b32", [0], {"vdst": 2, "src0": amdgcn.Operand("fconst", 2.0)}),
            decoded("image_sample_b", 0x25, 8, {"dim": 1, "nsa": 0, "a16": False, "tfe": False, "lwe": False,
                                                "unorm": False, "vaddr_hi": [], "vdst": 4, "vaddr": 0,
                                                "srsrc": 8, "ssamp": 4, "dmask": 0xF}),
            amdgcn.Decoded(12, "exp", 0, "exp", [0, 0], {"target": 0, "en": (True, True, True, True), "done": True,
                                                         "compr": False, "vm": True, "src": [4, 5, 6, 7]}),
            amdgcn.Decoded(20, "sopp", 129, "s_endpgm", [0], {"simm16": 0, "simm16_signed": 0}),
        ]
        lifter, ins = lift.lift_function(None, "ps", {}, ins=code)
        return ev.render_env(lifter.render(), 0).get("mrt0")

    def sample_d_with(derivatives):
        values = tuple(derivatives) + (0.5, 0.5)
        code = [amdgcn.Decoded(4 * k, "vop1", 1, "v_mov_b32", [0], {"vdst": k, "src0": amdgcn.Operand("fconst", v)})
                for k, v in enumerate(values)]
        code.append(decoded("image_sample_d", 0x22, 8, {"dim": 1, "nsa": 0, "a16": False, "tfe": False, "lwe": False,
                                                        "unorm": False, "vaddr_hi": [], "vdst": 6, "vaddr": 0,
                                                        "srsrc": 8, "ssamp": 4, "dmask": 0xF}))
        code.append(amdgcn.Decoded(4 * len(values), "exp", 0, "exp", [0, 0],
                                   {"target": 0, "en": (True, True, True, True), "done": True, "compr": False,
                                    "vm": True, "src": [6, 7, 8, 9]}))
        code.append(amdgcn.Decoded(4 * len(values) + 8, "sopp", 129, "s_endpgm", [0],
                                   {"simm16": 0, "simm16_signed": 0}))
        lifter, ins = lift.lift_function(None, "ps", {}, ins=code)
        return ev.render_env(lifter.render(), 0).get("mrt0")

    a = sample_b_with(0.5)
    b = sample_b_with(6.5)
    c = sample_d_with((0.25, 0.30, 0.35, 0.40))
    d = sample_d_with((0.75, 0.70, 0.65, 0.60))
    return [("bias_is_not_a_coordinate", a is not None and a == b),
            ("derivatives_are_not_coordinates", c is not None and c == d)]


def texture_model():
    base, w, h = 0x4000, 8, 8
    one, zero, half = ev.f32(0x3F800000), ev.f32(0), ev.f32(0x3F000000)

    def texel(x, y, c):
        return ev.mem_word(base + (((y * w + x) << 4) + (c << 2)))

    checks = []
    checks.extend(image_lead_positions())
    checks.append(("load_center", ev.img_load2(base, w, h, ev.f32(0x40000000), ev.f32(0x40400000), 1) == texel(2, 3, 1)))
    checks.append(("load_clamp_high", ev.img_load2(base, w, h, ev.f32(0x42C80000), zero, 0) == texel(7, 0, 0)))
    checks.append(("load_clamp_low", ev.img_load2(base, w, h, ev.f32(0xBF800000), ev.f32(0xBF800000), 3) == texel(0, 0, 3)))
    center = ev.f32(0x3E400000)
    checks.append(("sample_texel_center", ev.img_sample2(base, w, h, center, center, 0) == texel(1, 1, 0)))
    checks.append(("gather_offsets", [ev.img_gather2(base, w, h, center, center, 0, k) for k in range(4)]
                   == [texel(1, 1, 0), texel(2, 1, 0), texel(1, 2, 0), texel(2, 2, 0)]))
    checks.append(("sample_edge_clamp", ev.img_sample2(base, w, h, ev.f32(0x41200000), ev.f32(0xC1200000), 0)
                   == texel(7, 0, 0)))
    rows = [(name, "ok" if good else "mismatch") for name, good in checks]
    return rows


def arity_of(spec):
    expr = spec[0]
    return max([len(set(ch for ch in expr if ch in "abcd"))] + [1])


def denorm_mode():
    if "--denorm" not in sys.argv:
        return "flush"
    i = sys.argv.index("--denorm")
    mode = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
    if mode not in ("flush", "preserve"):
        raise SystemExit("--denorm takes flush or preserve")
    return mode


def required_args(fn):
    code = getattr(fn, "__code__", None)
    return None if code is None else code.co_argcount - len(fn.__defaults__ or ())


def denorm_ops():
    env = lambda ftz: ev.make_env(ftz)
    cases = [
        ("sat_denorm_in", lambda ftz: env(ftz)["saturate"](f32(0x00000001)), 0x00000000, 0x00000001),
        ("sat_normal_small", lambda ftz: env(ftz)["saturate"](f32(0x37800000)), 0x37800000, 0x37800000),
        ("abs_denorm_in", lambda ftz: env(ftz)["abs"](f32(0x80000001)), 0x00000000, 0x00000001),
        ("exp2_denorm_out", lambda ftz: env(ftz)["exp2"](-140.0), 0x00000000, 0x00000200),
        ("log2_denorm_in", lambda ftz: env(ftz)["log2"](f32(0x00000001)), 0xFF800000, 0xC3150000),
        ("f16_rne_denorm_in", lambda ftz: env(ftz)["f16_rne"](f32(0x00000001)), 0x00000000, 0x00000000),
        ("f16tof32_denorm_f16", lambda ftz: env(ftz)["f16tof32"](0x0001), 0x33800000, 0x33800000),
        ("fma_denorm_prod", lambda ftz: f32bits(ev.fma_float(f32(0x00000001), 2.0, 0.0, ftz)), 0x00000000, 0x00000002),
        ("mul_denorm_prod", lambda ftz: ev.Interp({"a": f32(0x00000001), "b": 2.0}, ftz).run("a * b"), 0x00000000, 0x00000002),
        ("min_denorm", lambda ftz: env(ftz)["min"](f32(0x00000001), f32(0x3F800000)), 0x00000000, 0x00000001),
        ("med3_denorm", lambda ftz: env(ftz)["med3"](f32(0x00000001), f32(0x40000000), f32(0x00000000)), 0x00000000, 0x00000001),
        ("div_zero_over_zero", lambda ftz: ev.Interp({"a": 0.0, "b": -0.0}, ftz).run("a / b"), 0x7FC00000, 0x7FC00000),
        ("div_one_over_zero", lambda ftz: ev.Interp({"a": 1.0, "b": 0.0}, ftz).run("a / b"), 0x7F800000, 0x7F800000),
        ("div_nan_over_zero", lambda ftz: ev.Interp({"a": float("nan"), "b": 0.0}, ftz).run("a / b"), 0x7FC00000, 0x7FC00000),
        ("cast_int_nan", lambda ftz: ev.Interp({"a": float("nan")}, ftz).run("(int) a"), 0x00000000, 0x00000000),
    ]
    rows = []
    for name, fn, flush, preserve in cases:
        want = flush if ftz_of(None) else preserve
        got = u32(fn(None))
        rows.append((name, "ok" if got == want else "want=%08x got=%08x" % (want, got)))
    return rows


def run():
    tables = {"vop2": lift.ALU2, "vop1": lift.ALU1, "vop3": lift.ALU3, "vopc": lift.CMP, "sop2": lift.SOP2, "sop1": lift.SOP1, "sopc": lift.SOPC}
    mode = denorm_mode()
    set_flush(mode == "flush")
    print("denorm=%s" % mode)
    total_pass = total_fail = 0
    report = []
    template_ops = set()
    per_op = {}
    for table in tables.values():
        template_ops.update(op for op, spec in table.items() if spec[0] != "Unsupported")
    for fmt, table in tables.items():
        for op, spec in sorted(table.items()):
            ref = REF.get((fmt, op)) or REF.get(op)
            if ref is None or spec[0] == "Unsupported":
                report.append((op, "no reference (must be Unsupported)"))
                continue
            arity = required_args(ref) or (len(set(ch for ch in spec[0] if ch in "abcd")) + (1 if "f(d)" in spec[0] else 0))
            passed = failed = 0
            for inputs in inputs_for(op, arity):
                env = ev.make_env()
                for k, val in enumerate(inputs):
                    env["abcd"[k]] = val
                env["d"] = inputs[-1]
                env["vcc_lo"] = 0
                env["scc"] = 0
                if "scc" in spec[0] and len(inputs) == 3:
                    env["scc"] = inputs[2] & 1
                if "vcc_lo" in spec[0] and len(inputs) == 3:
                    env["vcc_lo"] = 0xFFFFFFFF if inputs[2] else 0
                if op.startswith("v_cvt_") and any(isinstance(x, float) and not math.isfinite(x) for x in inputs):
                    continue
                want = u32(ref(*inputs))
                try:
                    got = ev.Interp(env).run(spec[0])
                    got = bits(got) if isinstance(got, float) else u32(got)
                except Exception as e:
                    failed += 1
                    report.append((op, "EXC in=%s: %s" % (" ".join("%08x" % x for x in inputs), str(e)[:50])))
                    continue
                good = approx(got, want) if op in APPROX else got == want
                if good:
                    passed += 1
                else:
                    failed += 1
                    report.append((op, "FAIL in=%s want=%08x got=%08x" % (" ".join("%08x" % x for x in inputs), want, got)))
            per_op[op] = per_op.get(op, True) and failed == 0 and passed > 0
            total_pass += passed
            total_fail += failed
            report.append((op, "pass=%d fail=%d%s" % (passed, failed, " (approx)" if op in APPROX else "")))
    suggested = {op for op in template_ops if per_op.get(op)}
    if "--write-tested" in sys.argv:
        NL = "\n"
        lines, cur = [], "    "
        for k in sorted(suggested):
            tok = '"%s", ' % k
            if len(cur) + len(tok) > 116:
                lines.append(cur.rstrip())
                cur = "    "
            cur += tok
        lines.append(cur.rstrip())
        block = "TESTED = {" + NL + NL.join(lines) + NL + "}" + NL
        src = open("lift.py").read()
        i = src.index("TESTED = {")
        j = src.index(NL + "}" + NL, i) + 3
        open("lift.py", "w").write(src[:i] + block + src[j:])
        print("lift.py TESTED rewritten:", len(suggested), "ops")
        return 0
    tested = set(lift.TESTED)
    bad_gate = {op for op in tested if not per_op.get(op)}
    missing = suggested - tested
    case_field_expect = {
        0xBF060201: {"name": "s_cmp_eq_u32", "ssrc0": 1, "ssrc1": 2},
        0xBF06FF01: {"name": "s_cmp_eq_u32", "ssrc0": 1, "ssrc1": 255, "literal": 0x12345678},
        0xBF120402: {"name": "s_cmp_eq_u64", "ssrc0": 2, "ssrc1": 4},
        0xBF130402: {"name": "s_cmp_lg_u64", "ssrc0": 2, "ssrc1": 4},
        0xBFA10001: {"name": "s_clause", "simm16": 1},
        0xBFA50003: {"name": "s_denorm_mode", "simm16": 3},
        0xBF810000: {"name": "s_endpgm"},
        0xBF8C3F70: {"name": "s_waitcnt"},
        0xBFA03FFC: {"name": "s_inst_prefetch"},
        0xBE853406: {"name": "s_abs_i32", "sdst": 5, "ssrc0": 6},
        0xBE813C02: {"name": "s_and_saveexec_b32", "sdst": 1, "ssrc0": 2},
        0xBE814702: {"name": "s_andn2_wrexec_b32", "sdst": 1, "ssrc0": 2},
        0xBE820404: {"name": "s_mov_b64", "sdst": 2, "ssrc0": 4},
        0xBE822104: {"name": "s_swappc_b64", "sdst": 2, "ssrc0": 4},
        0x90820604: {"name": "s_lshr_b64", "sdst": 2, "ssrc0": 4, "ssrc1": 6},
        0x8F820604: {"name": "s_lshl_b64", "sdst": 2, "ssrc0": 4, "ssrc1": 6},
        0x8F010302: {"name": "s_lshl_b32", "sdst": 1, "ssrc0": 2, "ssrc1": 3},
        0xBE011234: {"name": "s_subvector_loop_end", "simm16": 0x1234},
        0xBB021234: {"name": "s_call_b64", "simm16": 0x1234},
        0xB9010001: {"name": "s_getreg_b32", "simm16": 1},
        0xC8040002: {"name": "v_interp_p1_f32", "vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0},
        0xC8140D09: {"name": "v_interp_p1_f32", "vdst": 5, "vaddr": 9, "attr": 3, "attrchan": 1},
        0xCBFC7FFF: {"name": "v_interp_p1_f32", "vdst": 255, "vaddr": 255, "attr": 31, "attrchan": 3},
        0xC8060002: {"name": "v_interp_mov_f32", "vdst": 1, "attrchan": 0},
        0xC8050D09: {"name": "v_interp_p2_f32", "vdst": 1, "vaddr": 9, "attr": 3, "attrchan": 1},
        0xC8080000: {"name": "v_interp_p1_f32", "vdst": 2, "vaddr": 0, "attr": 0, "attrchan": 0},
        0xBBFD0000: {"name": "s_waitcnt_vscnt"},
        0xF100110A: {"name": "image_gather4"},
        0xD7111011: {"name": "v_pack_b32_f16", "op_sel": (0, 1, 0, 0)},
        (0xCC200005, 0x040E0501): {"name": "v_fma_mix_f32", "vdst": 5, "hi": (False, False, False)},
        (0xCC204005, 0x040E0501): {"name": "v_fma_mix_f32", "vdst": 5, "hi": (False, False, True)},
        (0xCC200005, 0x0C0E0501): {"name": "v_fma_mix_f32", "vdst": 5, "hi": (True, False, False)},
        (0xCC200005, 0x140E0501): {"name": "v_fma_mix_f32", "vdst": 5, "hi": (False, True, False)},
        0xD7420005: {"name": "v_interp_p1ll_f16", "vdst": 5, "attr": 4, "attrchan": 1, "high": False},
        0xD75A000F: {"name": "v_interp_p2_f16", "vdst": 15, "attr": 1, "attrchan": 0, "high": False},
        0xD75A0005: {"name": "v_interp_p2_f16", "vdst": 5, "attr": 4, "attrchan": 1, "high": True},
        0xD8000000: {"name": "ds_add_u32"},
        0xF8001881: {"name": "exp", "target": 8, "en": (True, False, False, False), "done": True, "vm": True, "compr": False},
        0xF8001890: {"name": "exp", "target": 9, "en": (False, False, False, False), "done": True, "vm": True, "compr": False},
        0xD707000A: {"name": "v_lshrrev_b16"},
        0xD4E20000: {"name": "v_cmp_eq_u64"},
        0xBE870F07: {"name": "s_bcnt1_i32_b32", "sdst": 7, "ssrc0": 7},
        0xB9811019: {"name": "s_setreg_b32"},
        0xD7630033: {"name": "v_bfm_b32"},
        0xD5408015: {"name": "v_fma_legacy_f32"},
        0x58020702: {"name": "v_fmamk_f32", "vdst": 1, "literal": 0x3F800000},
        0xf09c0f08: {"name": "image_sample_lz", "vdst": 0, "vaddr": 2, "srsrc": 4, "ssamp": 0, "dmask": 15, "dim": 1},
        0xf11c0108: {"name": "image_gather4_lz", "vdst": 0, "vaddr": 2, "srsrc": 4, "ssamp": 0, "dmask": 1, "dim": 1},
        0xf0001f08: {"name": "image_load", "vdst": 0, "vaddr": 2, "srsrc": 4, "ssamp": 0, "dmask": 15, "dim": 1, "unorm": True},
        0xf09c0f0a: {"name": "image_sample_lz", "vaddr": 2, "vaddr_hi": [9, 0, 0], "nsa": 1, "dmask": 15},
    }
    decoder_cases = [
        (0xF8001881, 0, None, 8),
        (0xF8001890, 0, None, 8),
        (0x7e2416f9, 0, "sdwa", 8),
        (0x3e5b81f9, 0, None, 4),
        (0x3a4040f9, 0, "sdwa", 8),
        (0x020a06fb, 0, None, 4),
        (0x3a0201e9, 0, None, 4),
        (0x3602f907, 0, None, 4),
        (0x3602fa07, 0, None, 4),
        (0x7e0202fa, 0x02050606, "dpp16", 8),
        (0x3a0206fa, 0xff00e402, "dpp16", 8),
        (0x060206e9, 0x02c688fa, "dpp8", 8),
        (0x7e0203f9, 0, None, 4),
        (0x06020aff, 0x3f800000, None, 8),
        (0x06020bff, 0, None, 4),
        (0xf000120a, 0x00001414, 0, None, 12),
        (0xf0001208, 0x00001414, 0, None, 8),
        (0xf11c110a, 0x00400114, 0, None, 12),
        (0xf100000a, 0x00400114, 0, None, 12),
        (0xBF060201, 0, None, 4),
        (0xBF06FF01, 0x12345678, None, 8),
        (0xBF120402, 0, None, 4),
        (0xBF130402, 0, None, 4),
        (0xBFA10001, 0, None, 4),
        (0xBFA50003, 0, None, 4),
        (0xBF8C3F70, 0, None, 4),
        (0xBFA03FFC, 0, None, 4),
        (0xBE853406, 0, None, 4),
        (0xBE813C02, 0, None, 4),
        (0xBE814702, 0, None, 4),
        (0xBE820404, 0, None, 4),
        (0xBE822104, 0, None, 4),
        (0x90820604, 0, None, 4),
        (0x8F820604, 0, None, 4),
        (0x8F010302, 0, None, 4),
        (0xBE011234, 0, None, 4),
        (0xBB021234, 0, None, 4),
        (0xB9010001, 0, None, 4),
        (0xC8040002, 0, None, 4),
        (0xC8140D09, 0, None, 4),
        (0xCBFC7FFF, 0, None, 4),
        (0xC8060002, 0, None, 4),
        (0xC8050D09, 0, None, 4),
        (0xC8080000, 0, None, 4),
        (0xBBFD0000, 0, None, 4),
        (0xF100110A, 0x00400114, None, 8),
        (0xf09c0f08, 0x00010002, None, 8),
        (0xf11c0108, 0x00010002, None, 8),
        (0xf0001f08, 0x00010002, None, 8),
        (0xf09c0f0a, 0x00010002, 0x00000009, None, 12),
        (0xf09c0f08, 0x40010002, None, 8),
        (0xCC200005, 0x040E0501, None, 8),
        (0xCC204005, 0x040E0501, None, 8),
        (0xCC200005, 0x0C0E0501, None, 8),
        (0xCC200005, 0x140E0501, None, 8),
        (0xD7420005, 0x00020644, None, 8),
        (0xD75A000F, 0x042E0201, None, 8),
        (0xD75A0005, 0x04260744, None, 8),
        (0xD7111011, 0x00022311, None, 8), (0xD8000000, 0x01020000, None, 8), (0xD707000A, 0x00022083, None, 8), (0xD4E20000, 0x0002641E, None, 8), (0xBE870F07, 0, None, 4), (0xB9811019, 0, None, 4), (0xD7630033, 0x00026734, None, 8), (0xD5408015, 0x23CA5315, None, 8),
        (0x58020702, 0x3F800000, None, 8),
    ]
    dec_pass = dec_fail = 0
    for case in decoder_cases:
        d = amdgcn.decode_at(list(case[:-2]), 0)
        want = {"modifier": case[-2], "size": case[-1]}
        want.update(case_field_expect.get(tuple(case[:-2]), case_field_expect.get(case[0], {})))
        got = {"modifier": d.fields.get("modifier"), "size": d.size}
        got.update({k: v for k, v in d.fields.items() if k in want})
        if "name" in want:
            got["name"] = d.name
        if got == want:
            dec_pass += 1
        else:
            dec_fail += 1
            print("DECODER FAIL %08x got %s want %s" % (case[0], got, want))
    print("decoder_vectors pass=%d fail=%d" % (dec_pass, dec_fail))
    total_fail += dec_fail
    scc_pass = scc_fail = 0
    for name, expr in sorted(lift.SCC_EXPR.items()):
        ref = SCC_REF.get(name)
        if ref is None:
            print("SCC_EXPR %s has no reference" % name)
            scc_fail += 1
            continue
        base_ref = REF.get(name)
        pool = [0x00000000, 0x00000001, 0x0000007F, 0x000000FF, 0x0000FFFF, 0x12345678, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xDEADBEEF, 0xFFFFFFFF, 0x00F0F0F0, 0xF0F0F0F0, 0xFF00FF00, 0x0F0F0F0F, 0x08080808]
        for a in pool:
            for b in pool:
                for scc in (0, 1):
                    d = u32(base_ref(a, b, scc)) if base_ref.__code__.co_argcount == 3 else u32(base_ref(a, b))
                    want = ref(a, b, d, scc)
                    env = ev.make_env()
                    env.update({"a": a, "b": b, "d": d, "scc": scc})
                    try:
                        got = u32(ev.Interp(env).run(expr))
                    except Exception as e:
                        got = "EXC " + str(e)[:40]
                    if got == want:
                        scc_pass += 1
                    else:
                        scc_fail += 1
                        report.append(("SCC " + name, "FAIL a=%08x b=%08x d=%08x scc=%d want=%d got=%s" % (a, b, d, scc, want, got)))
    for op, line in report:
        if op.startswith("SCC ") and line.startswith("FAIL"):
            print("%-28s %s" % (op, line))
    print("scc_expr ops=%d pass=%d fail=%d" % (len(lift.SCC_EXPR), scc_pass, scc_fail))
    total_fail += scc_fail
    for op, line in report:
        if not line.startswith("pass=") or "fail=0" not in line:
            print("%-28s %s" % (op, line))
    print("ops with vectors=%d pass=%d fail=%d" % (sum(1 for o, l in report if l.startswith("pass=")), total_pass, total_fail))
    prog_fail = 0
    for name, status in program_cases():
        print("program %-10s %s" % (name, status))
        if status != "ok":
            prog_fail += 1
    print("programs fail=%d" % prog_fail)
    total_fail += prog_fail
    pair_fail = 0
    for name, status in pair_ops():
        print("pair %-22s %s" % (name, status))
        if status != "ok":
            pair_fail += 1
    print("pair_ops fail=%d" % pair_fail)
    total_fail += pair_fail
    inline_fail = 0
    for name, status in inline64_ops():
        print("inline64 %-18s %s" % (name, status))
        if status != "ok":
            inline_fail += 1
    print("inline64_ops fail=%d" % inline_fail)
    total_fail += inline_fail
    exec_fail = 0
    for name, status in vectors_exec.exec_ops():
        print("exec %-24s %s" % (name, status))
        if status != "ok":
            exec_fail += 1
    print("exec_ops fail=%d" % exec_fail)
    total_fail += exec_fail
    total_fail += vectors_exec.run_vcc_rows()
    tex_fail = 0
    for name, status in texture_ops():
        print("texture %-22s %s" % (name, status))
        if status != "ok":
            tex_fail += 1
    print("texture_ops fail=%d" % tex_fail)
    total_fail += tex_fail
    model_fail = 0
    for name, status in texture_model():
        print("model %-22s %s" % (name, status))
        if status != "ok":
            model_fail += 1
    print("texture_model fail=%d" % model_fail)
    total_fail += model_fail
    denorm_fail = 0
    for name, status in denorm_ops():
        if status != "ok":
            print("denorm %-24s %s" % (name, status))
            denorm_fail += 1
    print("denorm fail=%d" % denorm_fail)
    total_fail += denorm_fail
    mtbuf_fail = 0
    for name, status in vectors_mtbuf.mtbuf_ops():
        if status != "ok":
            print("mtbuf %-26s %s" % (name, status))
            mtbuf_fail += 1
    print("mtbuf_ops fail=%d" % mtbuf_fail)
    total_fail += mtbuf_fail
    conv_fail = 0
    for name, status in vectors_mtbuf.mtbuf_model():
        print("conversion %-20s %s" % (name, status))
        if status != "ok":
            conv_fail += 1
    print("mtbuf_model fail=%d" % conv_fail)
    total_fail += conv_fail
    if bad_gate or missing:
        print("TESTED gate out of sync: in-gate-but-failing=%s passing-not-in-gate=%s" % (sorted(bad_gate), sorted(missing)))
    return 1 if (total_fail or bad_gate or missing) else 0


def approx(a, b, tol=4):
    if a == b:
        return True
    fa, fb = f32(a), f32(b)
    if fa == fb:
        return True
    if fa == 0.0 or fb == 0.0 or math.isnan(fa) or math.isnan(fb):
        return False
    ia = struct.unpack("<I", struct.pack("<f", fa))[0]
    ib = struct.unpack("<I", struct.pack("<f", fb))[0]
    return abs(ia - ib) <= tol


def census_tables():
    fmts = ("vop1", "vop2", "vopc", "vop3", "vop3p", "sop1", "sop2", "sopk", "sopc", "sopp")
    out = {}
    for fmt in fmts:
        keys = sorted(c for (f, c) in amdgcn.OPCODES if f == fmt)
        out[fmt] = (len(keys), len(set(amdgcn.OPCODES[(fmt, c)] for c in keys)), keys[0], keys[-1])
    for name, tbl in (("smem", amdgcn.SMEM_OPS), ("mubuf", amdgcn.MUBUF_OPS), ("mtbuf", amdgcn.MTBUF_OPS), ("ds", amdgcn.DS_OPS), ("flat", amdgcn.FLAT_OPS), ("mimg", amdgcn.MIMG_OPS), ("vintrp", amdgcn.VINTRP_OPS)):
        out[name] = (len(tbl), len(set(tbl.values())), min(tbl), max(tbl))
    return out


if __name__ == "__main__":
    if "census" in sys.argv[1:]:
        for fmt, (keys, names, lo, hi) in sorted(census_tables().items()):
            print("%-6s keys=%-3d names=%-3d range=0x%X..0x%X" % (fmt, keys, names, lo, hi))
        sys.exit(0)
    sys.exit(run())
