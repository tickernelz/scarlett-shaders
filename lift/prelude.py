"""HLSL prelude fragments per stage and the compute user-SGPR layout."""

from .tables import Unsupported


PRELUDE_HEAD = """ByteAddressBuffer g_mem : register(t0);
uint _ld(uint a) { return g_mem.Load(a & 0x3FFFCu); }
"""
PRELUDE_MATH = """uint _mix(uint x) { x = (x ^ (x >> 16)) * 0x7FEB352Du; x = (x ^ (x >> 15)) * 0x846CA68Bu; return x ^ (x >> 16); }
uint ftz_bits(uint x) { return ((x & 0x7F800000u) == 0u) ? (x & 0x80000000u) : x; }
uint mul_legacy_bits(uint a, uint b) { return ((a & 0x7F800000u) == 0u || (b & 0x7F800000u) == 0u) ? ((a ^ b) & 0x80000000u) : ftz_bits(asuint(asfloat(ftz_bits(a)) * asfloat(ftz_bits(b)))); }
uint _rc(uint v, uint k) { return _mix(v * 0xC2B2AE35u + k * 0x27D4EB2Fu); }
float rcp_iflag(float a) { return 1.0 / asfloat(((asuint(a) & 0x7F800000u) == 0u) ? (asuint(a) & 0x80000000u) : asuint(a)); }
uint perm_fill(uint byte, uint n) { return ((n & 8u) != 0u) ? (((byte & 0x80u) != 0u) ? 0xFFu : 0u) : byte; }
uint perm_byte(uint a, uint b, uint n) { return perm_fill(((n & 7u) < 4u ? a : b) >> (((n & 3u) * 8u)), n) & 0xFFu; }
uint perm_b32(uint a, uint b, uint sel) { return perm_byte(a, b, sel) | (perm_byte(a, b, sel >> 4) << 8u) | (perm_byte(a, b, sel >> 8) << 16u) | (perm_byte(a, b, sel >> 12) << 24u); }
uint mbcnt_lo(uint mask, uint base, uint lane) { uint m = (lane >= 32u) ? 0xFFFFFFFFu : ((1u << (lane & 31u)) - 1u); return base + countbits(mask & m); }
uint mbcnt_hi(uint mask, uint base, uint lane) { uint m = (lane < 32u) ? 0u : ((1u << (lane & 31u)) - 1u); return base + countbits(mask & m); }
uint sdwa_src(uint v, uint sel) { return (sel == 6u) ? v : ((sel >= 4u) ? ((v >> ((sel - 4u) * 16u)) & 0xFFFFu) : ((v >> (sel * 8u)) & 0xFFu)); }
uint sdwa_dst(uint old, uint res, uint sel, uint unused) {
    uint shift = (sel == 6u) ? 0u : ((sel >= 4u) ? ((sel - 4u) * 16u) : (sel * 8u));
    uint mask = (sel == 6u) ? 0xFFFFFFFFu : ((sel >= 4u) ? 0xFFFFu : 0xFFu);
    uint part = (res & mask) << shift;
    if (unused == 2u) { return (old & ~(mask << shift)) | part; }
    if (unused == 1u) { uint sign = (sel == 6u) ? 0u : ((res >> ((sel >= 4u) ? 15u : 7u)) & 1u); return (sign != 0u ? ~(mask << shift) : 0u) | part; }
    return part;
}
uint f16_rtz(float x) { uint b = asuint(x); uint s = (b >> 16) & 0x8000u; uint e = (b >> 23) & 0xFFu; uint m = b & 0x7FFFFFu;
    if (e == 0xFFu) { return s | 0x7C00u | (m != 0u ? 0x200u : 0u); }
    int x16 = int(e) - 112;
    if (x16 >= 0x1F) { return s | 0x7BFFu; }
    if (x16 <= 0) { if (x16 < -10) { return s; } return s | ((m | 0x800000u) >> uint(14 - x16)); }
    return s | (uint(x16) << 10) | (m >> 13); }
uint f16_rne(float x) { uint b = asuint(x); uint s = (b >> 16) & 0x8000u; uint e = (b >> 23) & 0xFFu; uint m = b & 0x7FFFFFu;
    if (e == 0xFFu) { return s | 0x7C00u | (m != 0u ? 0x200u : 0u); }
    int x16 = int(e) - 112;
    if (x16 >= 0x1F) { return s | 0x7BFFu; }
    if (x16 <= 0) { if (x16 < -10) { return s; } uint w = m | 0x800000u; uint sh = uint(14 - x16); uint r2 = w >> sh; uint rem = w & ((1u << sh) - 1u); uint half = 1u << (sh - 1u); if (rem > half || (rem == half && (r2 & 1u) != 0u)) { r2 += 1u; } return s | r2; }
    uint r = (uint(x16) << 10) | (m >> 13);
    uint rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u) != 0u)) { r += 1u; }
    if (r >= 0x7C00u) { r = 0x7BFFu; }
    return s | r; }
uint f16_rtz_pack(float a, float b) { return f16_rtz(a) | (f16_rtz(b) << 16); }
uint mulhi(uint a, uint b) { return uint(((uint64_t(a) * uint64_t(b)) >> 32) & 0xFFFFFFFFu); }
uint mulhi_i(int a, int b) { return asuint(int((int64_t(a) * int64_t(b)) >> 32)); }
uint mul_u24(uint a, uint b) { return (a & 0xFFFFFFu) * (b & 0xFFFFFFu); }
int sx24(int v) { return (v & 0x800000) != 0 ? (v | 0xFF000000) : (v & 0xFFFFFF); }
uint mul_i24(int a, int b) { return asuint(sx24(a) * sx24(b)); }
uint mulhi_u24(uint a, uint b) { return mulhi(a & 0xFFFFFFu, b & 0xFFFFFFu); }
uint mulhi_i24(int a, int b) { return mulhi_i(sx24(a), sx24(b)); }
uint bfe(uint src, uint off, uint len) { uint m = (len >= 32u) ? 0xFFFFFFFFu : ((1u << len) - 1u); return (src >> (off & 31u)) & m; }
uint bfe_i(uint src, uint off, uint len) { off &= 31u; if (len == 0u) { return 0u; } uint v = (src >> off) & ((len >= 32u) ? 0xFFFFFFFFu : ((1u << len) - 1u)); if (len < 32u && ((v >> (len - 1u)) & 1u) != 0u) { v |= 0xFFFFFFFFu << len; } return v; }
uint bfi(uint src0, uint src1, uint src2) { return (src0 & src2) | (src1 & ~src2); }
float med3(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
uint class_f32(uint a, uint mask) { uint e = (a >> 23) & 0xFFu; uint m = a & 0x7FFFFFu; uint s = a >> 31; uint bit;
    if (e == 0xFFu) { if (m) { bit = ((m >> 22) & 1u) ? 1u : 0u; } else { bit = s ? 2u : 9u; } }
    else if (e == 0u) { bit = m ? (s ? 4u : 7u) : (s ? 5u : 6u); }
    else { bit = s ? 3u : 8u; }
    return (1u << bit) & mask; }
uint med3_i32(uint a, uint b, uint c) { int x = asint(a); int y = asint(b); int z = asint(c); return asuint(max(min(x, y), min(max(x, y), z))); }
float rcp(float a) { return 1.0 / a; }
float rsqrt(float a) { return 1.0 / sqrt(a); }
float2 f16topair(uint v) { return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16)); }
int4 unpack_i8(int v) { int4 r; r.x = (v << 24) >> 24; r.y = (v << 16) >> 24; r.z = (v << 8) >> 24; r.w = v >> 24; return r; }
uint dot2c(uint a, uint b) { return asuint(dot(f16topair(a), f16topair(b))); }
int dot4c(int a, int b) { return dot(unpack_i8(a), unpack_i8(b)); }
float f(uint v) { return asfloat(v); }
float mul_legacy(float a, float b) { return asfloat(mul_legacy_bits(asuint(a), asuint(b))); }
float mad_legacy(float a, float b, float c) { return mul_legacy(a, b) + c; }
uint funnelshift_r(uint lo, uint hi, uint s) { uint sh = s & 31u; return (sh == 0u) ? lo : ((hi << (32u - sh)) | (lo >> sh)); }
"""
PRELUDE_IMAGE = """uint img_clamp(int x, uint n) { return (uint)(x < 0 ? 0 : (x >= (int)n ? (int)n - 1 : x)); }
float img_floor(float x) { return (x != x || x > 1e9f || x < -1e9f) ? 0.0 : floor(x); }
int img_int(float x) { return (x != x || x > 1e9f || x < -1e9f) ? 0 : (int)x; }
"""
PRELUDE_LERP = """float img_lerp(float a, float b, float t) { return a + (b - a) * t; }"""
PRELUDE_IMAGE_MEM = """uint img_word(uint base, uint w, uint h, uint x, uint y, uint c) { return _ld(base + (((y * w + x) << 4) + (c << 2))); }
uint img_load2(uint base, uint w, uint h, float s, float t, uint c) { return img_word(base, w, h, img_clamp(img_int(s), w), img_clamp(img_int(t), h), c); }
uint img_sample2(uint base, uint w, uint h, float s, float t, uint c) {
    float u = s * (float)w - 0.5;
    float v = t * (float)h - 0.5;
    float fu = img_floor(u);
    float fv = img_floor(v);
    uint x0 = img_clamp(img_int(fu), w);
    uint y0 = img_clamp(img_int(fv), h);
    uint x1 = img_clamp(img_int(fu + 1.0), w);
    uint y1 = img_clamp(img_int(fv + 1.0), h);
    float t00 = asfloat(img_word(base, w, h, x0, y0, c));
    float t10 = asfloat(img_word(base, w, h, x1, y0, c));
    float t01 = asfloat(img_word(base, w, h, x0, y1, c));
    float t11 = asfloat(img_word(base, w, h, x1, y1, c));
    return asuint(img_lerp(img_lerp(t00, t10, u - fu), img_lerp(t01, t11, u - fu), v - fv));
}
uint img_gather2(uint base, uint w, uint h, float s, float t, uint c, uint k) {
    float u = s * (float)w - 0.5;
    float v = t * (float)h - 0.5;
    int xi = img_int(img_floor(u)) + (int)(k & 1u);
    int yi = img_int(img_floor(v)) + (int)(k >> 1);
    return img_word(base, w, h, img_clamp(xi, w), img_clamp(yi, h), c);
}
"""
PRELUDE_IMAGE_ARRAY = """uint img_word3(uint base, uint w, uint h, uint z, uint x, uint y, uint c) { return _ld(base + ((((z * h + y) * w + x) << 4) + (c << 2))); }
uint img_load3(uint base, uint w, uint h, uint z, float s, float t, uint c) { return img_word3(base, w, h, z, img_clamp(img_int(s), w), img_clamp(img_int(t), h), c); }
uint img_sample3(uint base, uint w, uint h, uint z, float s, float t, uint c) {
    float u = s * (float)w - 0.5;
    float v = t * (float)h - 0.5;
    float fu = img_floor(u);
    float fv = img_floor(v);
    uint x0 = img_clamp(img_int(fu), w);
    uint y0 = img_clamp(img_int(fv), h);
    uint x1 = img_clamp(img_int(fu + 1.0), w);
    uint y1 = img_clamp(img_int(fv + 1.0), h);
    float t00 = asfloat(img_word3(base, w, h, z, x0, y0, c));
    float t10 = asfloat(img_word3(base, w, h, z, x1, y0, c));
    float t01 = asfloat(img_word3(base, w, h, z, x0, y1, c));
    float t11 = asfloat(img_word3(base, w, h, z, x1, y1, c));
    return asuint(img_lerp(img_lerp(t00, t10, u - fu), img_lerp(t01, t11, u - fu), v - fv));
}
uint img_gather3(uint base, uint w, uint h, uint z, float s, float t, uint c, uint k) {
    float u = s * (float)w - 0.5;
    float v = t * (float)h - 0.5;
    int xi = img_int(img_floor(u)) + (int)(k & 1u);
    int yi = img_int(img_floor(v)) + (int)(k >> 1);
    return img_word3(base, w, h, z, img_clamp(xi, w), img_clamp(yi, h), c);
}
"""
PRELUDE_TYPED = """uint _ldb(uint a) { return (_ld(a & 0xFFFFFFFCu) >> ((a & 3u) * 8u)) & 0xFFu; }
uint mtb_sx(uint x, uint n) { return n >= 32u ? x : asuint(asint(x << (32u - n)) >> (32u - n)); }
uint mtb_norm(uint x, uint d, uint k, uint r) {
    if (x == 0u) { return 0u; }
    if (x >= d) { return 0x3F800000u; }
    uint q = x * k;
    if (r != 0u) { q += (x * r) / d; }
    uint b = firstbithigh(q) > 23u ? firstbithigh(q) - 23u : 0u;
    uint top = q >> b;
    if (b != 0u && (q & (1u << (b - 1u))) != 0u) { top += 1u; }
    return asuint((float)top * asfloat((127u + b - 32u) << 23u));
}
uint mtb_unorm(uint x, uint d, uint k, uint r) { return mtb_norm(x, d, k, r); }
uint mtb_snorm(uint s, uint d, uint k, uint r) { return mtb_norm(min(asuint(abs(asint(s))), d), d, k, r) | (asuint(s) & 0x80000000u); }
uint mtb_uscale(uint x) { return asuint((float)x); }
uint mtb_sscale(uint s) { return asuint((float)asint(s)); }
"""
PRELUDE = "\n".join([PRELUDE_HEAD, PRELUDE_MATH, PRELUDE_IMAGE, PRELUDE_LERP, PRELUDE_IMAGE_MEM,
                      PRELUDE_IMAGE_ARRAY, PRELUDE_TYPED])

PRELUDE_GPU_IMAGE = """
uint _pick(uint4 v, uint c) { return c == 0u ? v.x : (c == 1u ? v.y : (c == 2u ? v.z : v.w)); }
uint4 _set(uint4 v, uint c, uint x) { if (c == 0u) { v.x = x; } else if (c == 1u) { v.y = x; } else if (c == 2u) { v.z = x; } else { v.w = x; } return v; }
uint img_sample4(uint4 t00, uint4 t10, uint4 t01, uint4 t11, float du, float dv, uint c) {
    float a = asfloat(_pick(t00, c));
    float b = asfloat(_pick(t10, c));
    float d = asfloat(_pick(t01, c));
    float e = asfloat(_pick(t11, c));
    return asuint(img_lerp(img_lerp(a, b, du), img_lerp(d, e, du), dv));
}
"""
PRELUDE_GPU = "\n".join([PRELUDE_MATH, PRELUDE_IMAGE, PRELUDE_LERP, PRELUDE_GPU_IMAGE])

PRELUDE_CS_OUT = """RWByteAddressBuffer g_out : register(u0);
void _st(uint a, uint v) { g_out.Store(a & 0xFFFFFFFCu, v); }"""
PRELUDE_CS_SHARED = """groupshared uint g_lds[4096];
groupshared uint g_swz[256];
void _sput(uint i, uint v) { g_swz[i & 255u] = v; }
uint _sget(uint i) { return g_swz[i & 255u]; }
uint _lds(uint a) { return g_lds[(a >> 2) & 4095u]; }
void _sts(uint a, uint v) { g_lds[(a >> 2) & 4095u] = v; }
void _bar() { GroupMemoryBarrierWithGroupSync(); }
"""
PRELUDE_CS_ADDR = """uint img_addr2(uint base, uint w, uint h, uint x, uint y, uint c) { return base + (((y * w + x) << 4) + (c << 2)); }
uint img_addr3(uint base, uint w, uint h, uint z, uint x, uint y, uint c) { return base + ((((z * h + y) * w + x) << 4) + (c << 2)); }
"""
PRELUDE_CS = "\n".join([PRELUDE_CS_OUT, PRELUDE_CS_SHARED, PRELUDE_CS_ADDR])


def cs_layout(rsrc2):
    if rsrc2 is None:
        raise Unsupported("cs_rsrc2_missing", 0)
    user = (rsrc2 >> 1) & 0x1F
    tgid = []
    for bit in (7, 8, 9):
        if (rsrc2 >> bit) & 1:
            tgid.append(user + len(tgid))
    return user, tuple(tgid), ((rsrc2 >> 11) & 3) + 1


PS_INPUT_FIELDS = (("persp_sample", 2), ("persp_center", 2), ("persp_centroid", 2), ("persp_pull_model", 3),
                   ("linear_sample", 2), ("linear_center", 2), ("linear_centroid", 2), ("line_stipple_tex", 1),
                   ("pos_x_float", 1), ("pos_y_float", 1), ("pos_z_float", 1), ("pos_w_float", 1),
                   ("front_face", 1), ("ancillary", 1), ("sample_coverage", 1), ("pos_fixed_pt", 1))
PS_INPUT_HLSL = {"pos_x_float": "asuint(svpos.x)", "pos_y_float": "asuint(svpos.y)", "pos_z_float": "asuint(svpos.z)",
                 "front_face": "(isfront ? 1u : 0u)"}


def ps_input_vgprs(ena):
    """VGPR index -> SPI_PS_INPUT_ENA field name for the VGPRs the hardware preloads in a pixel shader."""
    if ena is None:
        raise Unsupported("ps_input_ena_missing", 0)
    out = {}
    reg = 0
    for bit, (name, width) in enumerate(PS_INPUT_FIELDS):
        if (ena >> bit) & 1:
            for k in range(width):
                out[reg + k] = name if width == 1 else "%s_%d" % (name, k)
            reg += width
    return out
