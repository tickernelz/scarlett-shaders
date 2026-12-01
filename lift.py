"""Lift one straight-line FSSM stage (RDNA2 GFX10) to HLSL that DXC compiles to DXIL."""
import struct
import amdgcn
from amdgcn import Operand

S_ENDPGM = 1
EXP_TARGETS = {12: "pos0", 13: "pos1", 14: "pos2", 15: "pos3", 0: "mrt0", 1: "mrt1", 2: "mrt2",
               3: "mrt3", 4: "mrt4", 5: "mrt5", 6: "mrt6", 7: "mrt7"}
for _i in range(32):
    EXP_TARGETS[32 + _i] = "param%d" % _i


class Unsupported(Exception):
    def __init__(self, op, offset, detail=""):
        Exception.__init__(self, "%s at byte %d %s" % (op, offset, detail))
        self.op = op
        self.offset = offset


F = "f"
U = "u"
ALU2 = {
    "v_add_f32": ("f(a) + f(b)", F), "v_sub_f32": ("f(a) - f(b)", F), "v_subrev_f32": ("f(b) - f(a)", F),
    "v_mul_f32": ("f(a) * f(b)", F), "v_mul_legacy_f32": ("mul_legacy(f(a), f(b))", F),
    "v_min_f32": ("min(f(a), f(b))", F), "v_max_f32": ("max(f(a), f(b))", F),
    "v_and_b32": ("a & b", U), "v_or_b32": ("a | b", U), "v_xor_b32": ("a ^ b", U), "v_xnor_b32": ("~(a ^ b)", U),
    "v_lshlrev_b32": ("b << (a & 31u)", U), "v_lshrrev_b32": ("b >> (a & 31u)", U),
    "v_ashrrev_i32": ("asuint(asint(b) >> (a & 31u))", U),
    "v_add_nc_u32": ("a + b", U), "v_sub_nc_u32": ("a - b", U), "v_subrev_nc_u32": ("b - a", U),
    "v_add_u32": ("a + b", U), "v_sub_u32": ("a - b", U), "v_subrev_u32": ("b - a", U),
    "v_add_i32": ("a + b", U), "v_sub_i32": ("a - b", U), "v_subrev_i32": ("b - a", U),
    "v_fmac_f32": ("mad(f(a), f(b), f(d))", F), "v_fmac_legacy_f32": ("mad_legacy(f(a), f(b), f(d))", F),
    "v_min_i32": ("min(asint(a), asint(b))", U), "v_max_i32": ("max(asint(a), asint(b))", U),
    "v_min_u32": ("min(a, b)", U), "v_max_u32": ("max(a, b)", U),
    "v_dot2c_f32_f16": ("dot2c(a, b)", F), "v_dot4c_i32_i8": ("asuint(dot4c(a, b))", U),
    "v_mul_i32_i24": ("mul_i24(a, b)", U), "v_mul_hi_i32_i24": ("mulhi_i24(a, b)", U),
    "v_mul_u32_u24": ("mul_u24(a, b)", U), "v_mul_hi_u32_u24": ("mulhi_u24(a, b)", U),
    "v_cndmask_b32": ("(vcc_lo ? b : a)", U),
}
ALU1 = {
    "v_mov_b32": ("a", U),
    "v_cvt_f32_i32": ("(float)asint(a)", F), "v_cvt_f32_u32": ("(float)a", F),
    "v_cvt_i32_f32": ("asuint((int)f(a))", U), "v_cvt_u32_f32": ("asuint((uint)f(a))", U),
    "v_cvt_f32_ubyte0": ("(float)(a & 0xFFu)", F),
    "v_cvt_f32_ubyte1": ("(float)((a >> 8) & 0xFFu)", F),
    "v_cvt_f32_ubyte2": ("(float)((a >> 16) & 0xFFu)", F),
    "v_cvt_f32_ubyte3": ("(float)((a >> 24) & 0xFFu)", F),
    "v_rcp_f32": ("rcp(f(a))", F), "v_rsq_f32": ("rsqrt(f(a))", F),
    "v_sqrt_f32": ("sqrt(f(a))", F), "v_rsq_clamp_f32": ("saturate(rsqrt(f(a)))", F),
    "v_rcp_clamp_f32": ("saturate(rcp(f(a)))", F),
    "v_floor_f32": ("floor(f(a))", F), "v_ceil_f32": ("ceil(f(a))", F),
    "v_trunc_f32": ("trunc(f(a))", F), "v_rndne_f32": ("round(f(a))", F),
    "v_fract_f32": ("frac(f(a))", F), "v_exp_f32": ("exp2(f(a))", F),
    "v_log_f32": ("log2(f(a))", F), "v_sin_f32": ("sin(f(a) * 6.283185307179586)", F),
    "v_cos_f32": ("cos(f(a) * 6.283185307179586)", F), "v_not_b32": ("~a", U),
    "v_cvt_f16_f32": ("f32tof16(f(a))", U), "v_cvt_f32_f16": ("f16tof32(a & 0xFFFFu)", F),
    "v_bfrev_b32": ("reversebits(a)", U), "v_ffbh_u32": ("firstbithigh(a)", U),
    "v_ffbl_b32": ("firstbitlow(a)", U), "v_ffbh_i32": ("firstbithigh(asint(a))", U),
}
ALU3 = {
    "v_fma_f32": ("mad(f(a), f(b), f(c))", F),
    "v_mad_u32_u24": ("mul_u24(a, b) + c", U), "v_mad_i32_i24": ("mul_i24(a, b) + c", U),
    "v_bfe_u32": ("bfe(c, b, a)", U), "v_bfi_b32": ("bfi(c, a, b)", U),
    "v_alignbit_b32": ("funnelshift_r(a, b, c)", U), "v_alignbyte_b32": ("funnelshift_r(a, b, (c & 3u) * 8u)", U),
    "v_min3_f32": ("min(min(f(a), f(b)), f(c))", F), "v_max3_f32": ("max(max(f(a), f(b)), f(c))", F),
    "v_med3_f32": ("med3(f(a), f(b), f(c))", F),
    "v_mul_lo_u32": ("a * b", U), "v_mul_hi_u32": ("mulhi(a, b)", U), "v_mul_hi_i32": ("mulhi_i(a, b)", U),
    "v_add3_u32": ("a + b + c", U), "v_add_nc_u32": ("a + b", U), "v_sub_nc_u32": ("a - b", U),
    "v_subrev_nc_u32": ("b - a", U), "v_add_f32": ("f(a) + f(b)", F), "v_sub_f32": ("f(a) - f(b)", F),
    "v_subrev_f32": ("f(b) - f(a)", F), "v_mul_f32": ("f(a) * f(b)", F),
    "v_mul_legacy_f32": ("mul_legacy(f(a), f(b))", F), "v_min_f32": ("min(f(a), f(b))", F),
    "v_max_f32": ("max(f(a), f(b))", F), "v_min_i32": ("min(asint(a), asint(b))", U),
    "v_max_i32": ("max(asint(a), asint(b))", U), "v_min_u32": ("min(a, b)", U), "v_max_u32": ("max(a, b)", U),
    "v_lshrrev_b32": ("b >> (a & 31u)", U), "v_ashrrev_i32": ("asuint(asint(b) >> (a & 31u))", U),
    "v_lshlrev_b32": ("b << (a & 31u)", U), "v_and_b32": ("a & b", U), "v_or_b32": ("a | b", U),
    "v_xor_b32": ("a ^ b", U), "v_xnor_b32": ("~(a ^ b)", U), "v_fmac_f32": ("mad(f(a), f(b), f(d))", F),
    "v_xad_u32": ("a + (b << (c & 31u))", U), "v_lshl_add_u32": ("(a << (b & 31u)) + c", U),
    "v_add_lshl_u32": ("a + (b << (c & 31u))", U), "v_and_or_b32": ("(a & b) | c", U),
    "v_or3_b32": ("a | b | c", U), "v_xor3_b32": ("a ^ b ^ c", U), "v_div_fmas_f32": ("fma(f(a), f(b), f(c))", F),
    "v_div_fixup_f32": ("Unsupported", U),
}
CMP = {
    "v_cmp_f_f32": ("0u", U), "v_cmp_lt_f32": ("f(a) < f(b)", U), "v_cmp_eq_f32": ("f(a) == f(b)", U),
    "v_cmp_le_f32": ("f(a) <= f(b)", U), "v_cmp_gt_f32": ("f(a) > f(b)", U), "v_cmp_lg_f32": ("f(a) != f(b)", U),
    "v_cmp_ge_f32": ("f(a) >= f(b)", U), "v_cmp_o_f32": ("!isnan(f(a)) && !isnan(f(b))", U),
    "v_cmp_u_f32": ("isnan(f(a)) || isnan(f(b))", U), "v_cmp_nge_f32": ("!(f(a) >= f(b))", U),
    "v_cmp_nlg_f32": ("!(f(a) != f(b))", U), "v_cmp_ngt_f32": ("!(f(a) > f(b))", U),
    "v_cmp_nle_f32": ("!(f(a) <= f(b))", U), "v_cmp_neq_f32": ("!(f(a) == f(b))", U),
    "v_cmp_nlt_f32": ("!(f(a) < f(b))", U), "v_cmp_tru_f32": ("1u", U),
    "v_cmp_lt_i32": ("asint(a) < asint(b)", U), "v_cmp_eq_i32": ("asint(a) == asint(b)", U),
    "v_cmp_le_i32": ("asint(a) <= asint(b)", U), "v_cmp_gt_i32": ("asint(a) > asint(b)", U),
    "v_cmp_ne_i32": ("asint(a) != asint(b)", U), "v_cmp_ge_i32": ("asint(a) >= asint(b)", U),
    "v_cmp_lt_u32": ("a < b", U), "v_cmp_eq_u32": ("a == b", U), "v_cmp_le_u32": ("a <= b", U),
    "v_cmp_gt_u32": ("a > b", U), "v_cmp_ne_u32": ("a != b", U), "v_cmp_ge_u32": ("a >= b", U),
}
SOP2 = {
    "s_add_u32": ("a + b", U), "s_add_i32": ("a + b", U), "s_addc_u32": ("a + b + scc", U),
    "s_sub_u32": ("a - b", U), "s_sub_i32": ("a - b", U), "s_subb_u32": ("a - b - scc", U),
    "s_min_i32": ("min(asint(a), asint(b))", U), "s_max_i32": ("max(asint(a), asint(b))", U),
    "s_min_u32": ("min(a, b)", U), "s_max_u32": ("max(a, b)", U),
    "s_cselect_b32": ("scc ? a : b", U),
    "s_and_b32": ("a & b", U), "s_or_b32": ("a | b", U), "s_xor_b32": ("a ^ b", U),
    "s_andn2_b32": ("a & ~b", U), "s_orn2_b32": ("a | ~b", U), "s_nand_b32": ("~(a & b)", U),
    "s_nor_b32": ("~(a | b)", U), "s_xnor_b32": ("~(a ^ b)", U),
    "s_lshl_b32": ("a << (b & 31u)", U), "s_lshr_b32": ("a >> (b & 31u)", U),
    "s_ashr_i32": ("asuint(asint(a) >> (b & 31u))", U),
    "s_bfm_b32": ("((1u << (a & 31u)) - 1u) << (b & 31u)", U),
    "s_mul_i32": ("a * b", U), "s_bfe_u32": ("bfe(b, a & 0x7Fu, (a >> 16) & 0x7Fu)", U),
    "s_bfe_i32": ("bfe_i(b, a & 0x7Fu, (a >> 16) & 0x7Fu)", U),
    "s_absdiff_i32": ("(asint(a) >= asint(b)) ? (a - b) : (b - a)", U), "s_mul_hi_u32": ("mulhi(a, b)", U),
    "s_mul_hi_i32": ("mulhi_i(a, b)", U),
}
SOP1 = {"s_mov_b32": ("a", U), "s_mov_b64": ("a", U), "s_not_b32": ("~a", U), "s_brev_b32": ("reversebits(a)", U),
        "s_ff1_i32_b32": ("firstbitlow(a)", U), "s_flbit_i32_b32": ("firstbithigh(a)", U),
        "s_abs_i32": ("abs(asint(a))", U), "s_sext_i32_i8": ("asuint((int)(int)(a << 24) >> 24)", U),
        "s_sext_i32_i16": ("asuint((int)(short)(a & 0xFFFFu))", U)}
SOPC = {
    "s_cmp_eq_i32": ("asint(a) == asint(b)", U), "s_cmp_lg_i32": ("asint(a) != asint(b)", U),
    "s_cmp_gt_i32": ("asint(a) > asint(b)", U), "s_cmp_ge_i32": ("asint(a) >= asint(b)", U),
    "s_cmp_lt_i32": ("asint(a) < asint(b)", U), "s_cmp_le_i32": ("asint(a) <= asint(b)", U),
    "s_cmp_eq_u32": ("a == b", U), "s_cmp_lg_u32": ("a != b", U), "s_cmp_gt_u32": ("a > b", U),
    "s_cmp_ge_u32": ("a >= b", U), "s_cmp_lt_u32": ("a < b", U), "s_cmp_le_u32": ("a <= b", U),
}
SCC_EXPR = {
    "s_add_u32": "(d < a) ? 1u : 0u",
    "s_add_i32": "(d < a) ? 1u : 0u",
    "s_addc_u32": "((a + scc < a) || (d < a + scc)) ? 1u : 0u",
    "s_sub_u32": "(a < b) ? 1u : 0u",
    "s_sub_i32": "(a < b) ? 1u : 0u",
    "s_subb_u32": "((a < b) || (a == b && scc)) ? 1u : 0u",
    "s_min_i32": "(asint(a) < asint(b)) ? 1u : 0u",
    "s_max_i32": "(asint(a) < asint(b)) ? 1u : 0u",
    "s_min_u32": "(a < b) ? 1u : 0u",
    "s_max_u32": "(a < b) ? 1u : 0u",
    "s_and_b32": "(d != 0u) ? 1u : 0u",
    "s_or_b32": "(d != 0u) ? 1u : 0u",
    "s_xor_b32": "(d != 0u) ? 1u : 0u",
    "s_andn2_b32": "(d != 0u) ? 1u : 0u",
    "s_orn2_b32": "(d != 0u) ? 1u : 0u",
    "s_nand_b32": "(d != 0u) ? 1u : 0u",
    "s_nor_b32": "(d != 0u) ? 1u : 0u",
    "s_xnor_b32": "(d != 0u) ? 1u : 0u",
    "s_lshl_b32": "(d != 0u) ? 1u : 0u",
    "s_lshr_b32": "(d != 0u) ? 1u : 0u",
    "s_ashr_i32": "(d != 0u) ? 1u : 0u",
}
AMBIGUOUS_TARGET = {"v_mad_f32", "v_mac_f32", "v_madak_f32", "v_madmk_f32", "v_fma_legacy_f32", "v_fmac_legacy_f32"}
NOP_SOPP = {"s_nop", "s_waitcnt", "s_barrier", "s_inst_prefetch", "s_clause", "s_code_end"}

TESTED = {
    "s_abs_i32", "s_absdiff_i32", "s_add_i32", "s_add_u32", "s_addc_u32", "s_and_b32", "s_andn2_b32", "s_ashr_i32",
    "s_bfe_i32", "s_bfe_u32", "s_bfm_b32", "s_brev_b32", "s_cmp_eq_i32", "s_cmp_eq_u32", "s_cmp_ge_i32",
    "s_cmp_ge_u32", "s_cmp_gt_i32", "s_cmp_gt_u32", "s_cmp_le_i32", "s_cmp_le_u32", "s_cmp_lg_i32", "s_cmp_lg_u32",
    "s_cmp_lt_i32", "s_cmp_lt_u32", "s_cselect_b32", "s_ff1_i32_b32", "s_flbit_i32_b32", "s_lshl_b32",
    "s_lshr_b32", "s_max_i32", "s_max_u32", "s_min_i32", "s_min_u32", "s_mov_b32", "s_mul_hi_i32", "s_mul_hi_u32",
    "s_mul_i32", "s_nand_b32", "s_nor_b32", "s_not_b32", "s_or_b32", "s_orn2_b32", "s_sext_i32_i16",
    "s_sext_i32_i8", "s_sub_i32", "s_sub_u32", "s_subb_u32", "s_xnor_b32", "s_xor_b32", "v_add3_u32", "v_add_f32",
    "v_add_i32", "v_add_lshl_u32", "v_add_nc_u32", "v_add_u32", "v_alignbit_b32", "v_alignbyte_b32", "v_and_b32",
    "v_and_or_b32", "v_ashrrev_i32", "v_bfe_u32", "v_bfi_b32", "v_bfrev_b32", "v_ceil_f32", "v_cmp_eq_f32",
    "v_cmp_eq_i32", "v_cmp_eq_u32", "v_cmp_f_f32", "v_cmp_ge_f32", "v_cmp_ge_i32", "v_cmp_ge_u32", "v_cmp_gt_f32",
    "v_cmp_gt_i32", "v_cmp_gt_u32", "v_cmp_le_f32", "v_cmp_le_i32", "v_cmp_le_u32", "v_cmp_lg_f32", "v_cmp_lt_f32",
    "v_cmp_lt_i32", "v_cmp_lt_u32", "v_cmp_ne_i32", "v_cmp_ne_u32", "v_cmp_neq_f32", "v_cmp_nge_f32",
    "v_cmp_ngt_f32", "v_cmp_nle_f32", "v_cmp_nlg_f32", "v_cmp_nlt_f32", "v_cmp_o_f32", "v_cmp_tru_f32",
    "v_cmp_u_f32", "v_cndmask_b32", "v_cos_f32", "v_cvt_f16_f32", "v_cvt_f32_f16", "v_cvt_f32_i32",
    "v_cvt_f32_u32", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2", "v_cvt_f32_ubyte3",
    "v_cvt_i32_f32", "v_cvt_u32_f32", "v_div_fmas_f32", "v_dot2c_f32_f16", "v_dot4c_i32_i8", "v_exp_f32",
    "v_ffbh_i32", "v_ffbh_u32", "v_ffbl_b32", "v_floor_f32", "v_fma_f32", "v_fmac_f32",
    "v_fract_f32", "v_log_f32", "v_lshl_add_u32", "v_lshlrev_b32", "v_lshrrev_b32", "v_mad_i32_i24",
    "v_mad_u32_u24", "v_max3_f32", "v_max_f32", "v_max_i32", "v_max_u32", "v_med3_f32", "v_min3_f32", "v_min_f32",
    "v_min_i32", "v_min_u32", "v_mov_b32", "v_mul_f32", "v_mul_hi_i32", "v_mul_hi_i32_i24", "v_mul_hi_u32",
    "v_mul_hi_u32_u24", "v_mul_i32_i24", "v_mul_legacy_f32", "v_mul_lo_u32", "v_mul_u32_u24", "v_not_b32",
    "v_or3_b32", "v_or_b32", "v_rcp_clamp_f32", "v_rcp_f32", "v_rndne_f32", "v_rsq_clamp_f32", "v_rsq_f32",
    "v_sin_f32", "v_sqrt_f32", "v_sub_f32", "v_sub_i32", "v_sub_nc_u32", "v_sub_u32", "v_subrev_f32",
    "v_subrev_i32", "v_subrev_nc_u32", "v_subrev_u32", "v_trunc_f32", "v_xad_u32", "v_xnor_b32", "v_xor3_b32",
    "v_xor_b32",
}



PRELUDE = """uint mulhi(uint a, uint b) { return uint(((uint64_t(a) * uint64_t(b)) >> 32) & 0xFFFFFFFFu); }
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
"""

def asfloat_en(name, enabled):
    return "asfloat(%s)" % name if enabled else "0.0"


class Lifter(object):
    def __init__(self, stage):
        self.stage = stage
        self.body = []
        self.exports = {}
        self.export_en = {}
        self.defined = set()
        self.inputs = []
        self.read_unwritten = []
        self.snapshots = 0
        self.scc_known = True
        self.temps = 0

    def v(self, index):
        if index not in self.defined:
            self.read_unwritten.append(index)
        return "v%d" % index

    def s(self, index):
        return "s%d" % index

    def sop_src(self, raw, literal=None):
        if raw == 255:
            return "0x%08Xu" % (literal if literal is not None else 0)
        if raw == 106:
            return "vcc_lo"
        if raw == 107:
            return "vcc_hi"
        if raw == 124:
            return "m0"
        if raw == 126:
            return "exec_lo"
        if raw == 127:
            return "exec_hi"
        if raw in (251, 252, 253, 239, 254, 250, 249, 248):
            raise Unsupported("sop_src_%d" % raw, self.offset)
        if 128 <= raw <= 192:
            return "%du" % (raw - 128)
        if 193 <= raw <= 208:
            return "%du" % (raw - 192 - 64)
        if raw >= 240:
            return "0x%08Xu" % struct.unpack("<I", struct.pack("<f", amdgcn.inline_const(raw)))[0]
        return self.s(raw)

    def operand(self, op):
        if op.kind == "vgpr":
            return self.v(op.value)
        if op.kind == "sgpr":
            return self.s(op.value)
        if op.kind == "literal":
            return "0x%08Xu" % op.value
        if op.kind == "iconst":
            return "0x%08Xu" % (op.value & 0xFFFFFFFF)
        if op.kind == "fconst":
            return "0x%08Xu" % struct.unpack("<I", struct.pack("<f", op.value))[0]
        if op.kind == "vcc_lo":
            return "vcc_lo"
        if op.kind == "exec_lo":
            return "exec_lo"
        raise Unsupported("operand-" + op.kind, self.offset, op.kind)

    def emit(self, dst, spec, values):
        expr, kind = spec
        expr = self.subst(expr, values)
        if kind == F:
            expr = "asuint(%s)" % expr
        if expr == "Unsupported":
            raise Unsupported("template_unverified", self.offset)
        self.body.append("    v%d = %s;" % (dst, expr))
        self.defined.add(dst)

    @staticmethod
    def subst(template, values):
        out = []
        i = 0
        while i < len(template):
            if template[i] in "abcd" and (i + 1 == len(template) or not (template[i + 1].isalnum() or template[i + 1] == "_")) \
                    and (i == 0 or not (template[i - 1].isalnum() or template[i - 1] == "_")):
                out.append(values[template[i]])
                i += 1
            else:
                out.append(template[i])
                i += 1
        return "".join(out)

    def template(self, table, name):
        spec = table.get(name)
        if spec is None or spec[0] == "Unsupported" or name not in TESTED:
            raise Unsupported(name, self.offset)
        return spec


    def update_scc(self, name, sdst, a, b):
        expr = SCC_EXPR.get(name)
        if expr is not None:
            self.body.append("    scc = %s;" % self.subst(expr, {"a": a, "b": b, "d": sdst}))
            self.scc_known = True
        elif name != "s_cselect_b32":
            self.scc_known = False

    def lift(self, ins):
        name = ins.name
        f = ins.fields
        self.offset = ins.offset
        if f.get("modifier"):
            raise Unsupported(f["modifier"], ins.offset, "%s op 0x%x" % (ins.format, ins.opcode or 0))
        if name is None:
            raise Unsupported("%s_op_0x%x" % (ins.format, ins.opcode or 0), ins.offset)
        if ins.format == "vop2":
            self.emit(f["vdst"], self.template(ALU2, name), {"a": self.operand(f["src0"]), "b": self.operand(f["src1"]), "d": "v%d" % f["vdst"]})
            return
        if ins.format == "vop1":
            if name == "v_nop":
                return
            self.emit(f["vdst"], self.template(ALU1, name), {"a": self.operand(f["src0"])})
            return
        if ins.format == "vop3":
            if f["clamp"] or f["omod"] or any(f["neg"]) or any(f["abs"]) or any(f["op_sel"]):
                raise Unsupported("vop3_modifier", ins.offset, "clamp=%s omod=%s neg=%s abs=%s op_sel=%s" % (f["clamp"], f["omod"], f["neg"], f["abs"], f["op_sel"]))
            if name == "v_cndmask_b32":
                self.emit(f["vdst"], ("((%c & 1u) != 0u) ? %b : %a", U), {"a": self.operand(f["src0"]), "b": self.operand(f["src1"]), "c": self.operand(f["src2"])})
                return
            self.emit(f["vdst"], self.template(ALU3, name), {"a": self.operand(f["src0"]), "b": self.operand(f["src1"]), "c": self.operand(f["src2"]), "d": "v%d" % f["vdst"]})
            return
        if ins.format == "vopc":
            if name.startswith("v_cmpx"):
                raise Unsupported(name, ins.offset)
            cond = self.subst(self.template(CMP, name)[0], {"a": self.operand(f["src0"]), "b": self.operand(f["src1"])})
            self.body.append("    vcc_lo = (%s) ? 0xFFFFFFFFu : 0u;" % cond)
            return
        if ins.format == "sop2":
            if "b64" in name:
                raise Unsupported(name, ins.offset)
            if name in ("s_addc_u32", "s_subb_u32", "s_cselect_b32") and not self.scc_known:
                raise Unsupported("scc_source_unknown", ins.offset, name)
            a = self.sop_src(f["ssrc0"], f["literal"] if f["ssrc0"] == 255 else None)
            b = self.sop_src(f["ssrc1"], f["literal"] if f["ssrc1"] == 255 else None)
            sdst = "s%d" % f["sdst"]
            if name in ("s_add_u32", "s_add_i32", "s_addc_u32", "s_sub_u32", "s_sub_i32", "s_subb_u32",
                        "s_min_i32", "s_max_i32", "s_min_u32", "s_max_u32"):
                self.temps += 1
                t0, t1 = "c%da" % self.temps, "c%db" % self.temps
                self.body.append("    uint %s = %s; uint %s = %s;" % (t0, a, t1, b))
                a, b = t0, t1
            self.body.append("    %s = %s;" % (sdst, self.subst(self.template(SOP2, name)[0], {"a": a, "b": b})))
            self.update_scc(name, sdst, a, b)
            return
        if ins.format == "sop1":
            src = self.sop_src(f["ssrc0"], f["literal"])
            self.body.append("    s%d = %s;" % (f["sdst"], self.subst(self.template(SOP1, name)[0], {"a": src})))
            if name == "s_mov_b64" and f["ssrc0"] < 106:
                self.body.append("    s%d = s%d;" % (f["sdst"] + 1, f["ssrc0"] + 1))
            if name not in ("s_mov_b32", "s_mov_b64"):
                self.scc_known = False
            return
        if ins.format == "sopc":
            self.body.append("    scc = (%s) ? 1u : 0u;" % self.subst(self.template(SOPC, name)[0], {"a": self.sop_src(f["ssrc0"], f["literal"] if f["ssrc0"] == 255 else None), "b": self.sop_src(f["ssrc1"], f["literal"] if f["ssrc1"] == 255 else None)}))
            self.scc_known = True
            return
        if ins.format == "sopk":
            if name == "s_setreg_imm32_b32":
                return
            if name == "s_movk_i32":
                self.body.append("    s%d = 0x%08Xu;" % (f["sdst"], f["simm16_signed"] & 0xFFFFFFFF))
                return
            raise Unsupported(name, ins.offset)
        if ins.format == "sopp":
            if name in NOP_SOPP or name == "s_endpgm":
                return
            raise Unsupported(name, ins.offset)
        if ins.format == "exp":
            tgt = EXP_TARGETS.get(f["target"])
            if tgt is None:
                raise Unsupported("exp_target_%d" % f["target"], ins.offset)
            if f["compr"]:
                raise Unsupported("exp_compr", ins.offset)
            names = []
            for k in range(4):
                reg = self.v(f["src"][k])
                if f["en"][k]:
                    self.snapshots += 1
                    tmp = "e%d_%d" % (self.snapshots, k)
                    self.body.append("    uint %s = %s;" % (tmp, reg))
                    names.append(tmp)
                else:
                    names.append("0u")
            self.exports[tgt] = names
            self.export_en[tgt] = list(f["en"])
            return
        raise Unsupported("%s_%s" % (ins.format, name), ins.offset)
    def render(self, entry_name="main"):
        outs = []
        for tgt in sorted(self.exports, key=lambda t: (t.startswith("param"), t)):
            if tgt == "pos0":
                sem = "SV_Position"
            elif tgt.startswith("pos"):
                raise Unsupported("exp_%s_needs_OSG1" % tgt, 0)
            elif tgt.startswith("param"):
                sem = "TEXCOORD%d" % int(tgt[5:])
            elif tgt.startswith("mrt"):
                sem = "SV_Target%d" % int(tgt[3:])
            else:
                sem = "SEM_%s" % tgt.upper()
            outs.append((tgt, sem))
        struct = "struct VSOut { %s };" % " ".join("float4 %s : %s;" % (t, s) for t, s in outs)
        used_s = set()
        for line in self.body:
            for tok in line.replace("=", " = ").replace(";", " ; ").replace("(", " ( ").replace(")", " ) ").replace(",", " , ").split():
                if tok.startswith("s") and tok[1:].isdigit() and "_" not in tok:
                    used_s.add(int(tok[1:]))
        lines = [PRELUDE, struct]
        lines.append("VSOut %s(uint vid : SV_VertexID) {" % entry_name)
        lines.append("    uint vcc_lo = 0u; uint exec_lo = 0xFFFFFFFFu; uint scc = 0u;")
        for idx in sorted(self.defined | set(self.read_unwritten)):
            lines.append("    uint v%d = 0u;" % idx)
        for idx in sorted(used_s):
            lines.append("    uint s%d = 0u;" % idx)
        lines.append("    v0 = vid;")
        lines.extend(self.body)
        lines.append("    VSOut o;")
        for tgt, sem in outs:
            names = self.exports[tgt]
            en = self.export_en[tgt]
            comps = [asfloat_en(n, e) for n, e in zip(names, en)]
            lines.append("    o.%s = float4(%s);" % (tgt, ", ".join(comps)))
        lines.append("    return o;")
        lines.append("}")
        return "\n".join(lines)


def render_record(dxbc_bytes, stage="vs"):
    import rpf9_shaders
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    lifter, _ = lift_function(stages[0]["code"], (stage or rpf9_shaders.STAGE_ID.get(stage_id, "vs")).lower())
    return lifter.render()


def lift_function(code, stage="vs"):
    body, tail = amdgcn.split_stream(code)
    body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
    ins = amdgcn.decode(struct.pack("<%dI" % len(body), *body))
    lifter = Lifter(stage)
    for i in ins:
        lifter.lift(i)
    return lifter, ins
