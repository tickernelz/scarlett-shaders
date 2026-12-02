ByteAddressBuffer g_mem : register(t0);
uint _ld(uint a) { return g_mem.Load(a); }
uint _mix(uint x) { x = (x ^ (x >> 16)) * 0x7FEB352Du; x = (x ^ (x >> 15)) * 0x846CA68Bu; return x ^ (x >> 16); }
uint _rc(uint v, uint k) { return _mix(v * 0xC2B2AE35u + k * 0x27D4EB2Fu); }
uint f16_rtz(float x) { uint b = asuint(x); uint s = (b >> 16) & 0x8000u; uint e = (b >> 23) & 0xFFu; uint m = b & 0x7FFFFFu;
    if (e == 0xFFu) { return s | 0x7C00u | (m != 0u ? 0x200u : 0u); }
    int x16 = int(e) - 112;
    if (x16 >= 0x1F) { return s | 0x7BFFu; }
    if (x16 <= 0) { if (x16 < -10) { return s; } return s | ((m | 0x800000u) >> uint(14 - x16)); }
    return s | (uint(x16) << 10) | (m >> 13); }
uint f16_rtz_pack(float a, float b) { return f16_rtz(a) | (f16_rtz(b) << 16); }
uint mulhi(uint a, uint b) { return uint(((uint64_t(a) * uint64_t(b)) >> 32) & 0xFFFFFFFFu); }
uint mulhi_i(int a, int b) { return asuint(int((int64_t(a) * int64_t(b)) >> 32)); }
uint mul_u24(uint a, uint b) { return (a & 0xFFFFFFu) * (b & 0xFFFFFFu); }
int sx24(int v) { return (v & 0x800000) != 0 ? (v | 0xFF000000) : (v & 0xFFFFFF); }
uint mul_i24(int a, int b) { return asuint(sx24(a) * sx24(b)); }
uint mulhi_u24(uint a, uint b) { return mulhi(a & 0xFFFFFFu, b & 0xFFFFFFu); }
uint mulhi_i24(int a, int b) { return mulhi_i(sx24(a), sx24(b)); }
uint bfe(uint src, uint off, uint len) { uint m = (len >= 32u) ? 0xFFFFFFFFu : ((1u << len) - 1u); return (src >> (off & 31u)) & m; }
uint bfe_i(uint src, uint off, uint len) { uint sh = (off & 31u) + len; return (len == 0u) ? 0u : asuint(asint(src << (32u - sh)) >> (32u - len)); }
uint bfi(uint src0, uint src1, uint src2) { return (src0 & src2) | (src1 & ~src2); }
float med3(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
float rcp(float a) { return 1.0 / a; }
float rsqrt(float a) { return 1.0 / sqrt(a); }
float2 f16topair(uint v) { return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16)); }
int4 unpack_i8(int v) { int4 r; r.x = (v << 24) >> 24; r.y = (v << 16) >> 24; r.z = (v << 8) >> 24; r.w = v >> 24; return r; }
uint dot2c(uint a, uint b) { return asuint(dot(f16topair(a), f16topair(b))); }
int dot4c(int a, int b) { return dot(unpack_i8(a), unpack_i8(b)); }
float f(uint v) { return asfloat(v); }
float mul_legacy(float a, float b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }
float mad_legacy(float a, float b, float c) { return mul_legacy(a, b) + c; }
uint funnelshift_r(uint lo, uint hi, uint s) { uint sh = s & 31u; return (sh == 0u) ? lo : ((hi << (32u - sh)) | (lo >> sh)); }
uint img_clamp(int x, uint n) { return (uint)(x < 0 ? 0 : (x >= (int)n ? (int)n - 1 : x)); }
float img_floor(float x) { return (x != x || x > 1e9f || x < -1e9f) ? 0.0 : floor(x); }
int img_int(float x) { return (x != x || x > 1e9f || x < -1e9f) ? 0 : (int)x; }
uint img_word(uint base, uint w, uint h, uint x, uint y, uint c) { return _ld(base + (((y * w + x) << 4) + (c << 2))); }
float img_lerp(float a, float b, float t) { return a + (b - a) * t; }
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

RWByteAddressBuffer g_out : register(u0);
groupshared uint g_lds[4096];
groupshared uint g_swz[256];
void _sput(uint i, uint v) { g_swz[i & 255u] = v; }
uint _sget(uint i) { return g_swz[i & 255u]; }
void _st(uint a, uint v) { g_out.Store(a & 0xFFFFFFFCu, v); }
uint _lds(uint a) { return g_lds[(a >> 2) & 4095u]; }
void _sts(uint a, uint v) { g_lds[(a >> 2) & 4095u] = v; }
void _bar() { GroupMemoryBarrierWithGroupSync(); }
uint img_addr2(uint base, uint w, uint h, uint x, uint y, uint c) { return base + (((y * w + x) << 4) + (c << 2)); }
uint img_addr3(uint base, uint w, uint h, uint z, uint x, uint y, uint c) { return base + ((((z * h + y) * w + x) << 4) + (c << 2)); }
uint img_word3(uint base, uint w, uint h, uint z, uint x, uint y, uint c) { return _ld(img_addr3(base, w, h, z, x, y, c)); }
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

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint vcc_lo = 0u; uint exec_lo = 0xFFFFFFFFu; uint scc = 0u; uint m0 = 0u;
    uint v3 = 0u;
    uint v4 = 0u;
    uint v5 = 0u;
    uint v0 = tid.x;
    uint v1 = tid.y;
    uint v2 = 0u;
    uint s2 = _rc(0u, 2u);
    uint s4 = _rc(0u, 4u);
    uint s5 = _rc(0u, 5u);
    uint s6 = gid.x;
    uint s7 = gid.y;
    uint s8 = _rc(0u, 8u);
    uint s9 = _rc(0u, 9u);
    uint s10 = _rc(0u, 10u);
    uint s11 = _rc(0u, 11u);
    uint s12 = _rc(0u, 12u);
    uint s13 = _rc(0u, 13u);
    uint s14 = _rc(0u, 14u);
    uint s15 = _rc(0u, 15u);
s2 = s5;
s5 = 0u;
v4 = (s6 << (0x00000003u & 31u)) + v0;
uint a1 = s4 + 0u + 0x0u;
s8 = _ld(a1 + 0u);
s9 = _ld(a1 + 4u);
s10 = _ld(a1 + 8u);
s11 = _ld(a1 + 12u);
s12 = _ld(a1 + 16u);
s13 = _ld(a1 + 20u);
s14 = _ld(a1 + 24u);
s15 = _ld(a1 + 28u);
v5 = (s7 << (0x00000003u & 31u)) + v1;
uint k2 = v4;
uint k3 = v5;
v0 = img_load2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, f(k2), f(k3), 0u);
v1 = img_load2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, f(k2), f(k3), 1u);
v2 = img_load2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, f(k2), f(k3), 2u);
v3 = img_load2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, f(k2), f(k3), 3u);
v3 = asuint(log2(f(v3)));
v3 = asuint(mul_legacy(f(s2), f(v3)));
v3 = asuint(exp2(f(v3)));
uint k4 = v4;
uint k5 = v5;
_st(img_addr2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, k4, k5, 0u), v0);
_st(img_addr2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, k4, k5, 1u), v1);
_st(img_addr2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, k4, k5, 2u), v2);
_st(img_addr2(s8, (s10 & 0x3FFFu) + 1u, ((s10 >> 16) & 0x3FFFu) + 1u, k4, k5, 3u), v3);
}