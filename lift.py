"""Lift one straight-line FSSM stage (RDNA2 GFX10) to HLSL that DXC compiles to DXIL."""
import re
import struct
import amdgcn
import gpu_bindings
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
    "v_cvt_pkrtz_f16_f32": ("f16_rtz_pack(f(a), f(b))", U),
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
SMEM_DWORD_LOADS = {"s_buffer_load_dword": 1, "s_buffer_load_dwordx2": 2, "s_buffer_load_dwordx4": 4,
                    "s_buffer_load_dwordx8": 8, "s_buffer_load_dwordx16": 16,
                    "s_load_dword": 1, "s_load_dwordx2": 2, "s_load_dwordx4": 4,
                    "s_load_dwordx8": 8, "s_load_dwordx16": 16}
MUBUF_DWORD_LOADS = {"buffer_load_dword": 1, "buffer_load_dwordx2": 2, "buffer_load_dwordx3": 3,
                     "buffer_load_dwordx4": 4}
SMEM_NULL_SOFFSET = 0xFA
MUBUF_NULL_SOFFSET = 0x80
IMAGE_OPS = {"image_load": "load", "image_sample": "sample", "image_sample_l": "sample", "image_sample_lz": "sample",
             "image_sample_b": "sample", "image_gather4_lz": "gather"}
IMAGE_DIM_2D = 1
IMAGE_DIM_2D_ARRAY = 5
IMAGE_STORE = "image_store"
SCALAR_BRANCHES = {"s_cbranch_scc1": "scc != 1u", "s_cbranch_scc0": "scc != 0u", "s_branch": "1u == 0u",
                   "s_cbranch_execnz": "1u == 0u", "s_cbranch_execz": "1u != 0u"}
TAKEN = {"s_cbranch_scc1": "scc == 1u", "s_cbranch_scc0": "scc == 0u", "s_branch": "1u != 0u",
         "s_cbranch_execnz": "1u != 0u", "s_cbranch_execz": "1u == 0u"}

TESTED = {
    "s_abs_i32", "s_absdiff_i32", "s_add_i32", "s_add_u32", "s_addc_u32", "s_and_b32", "s_andn2_b32", "s_ashr_i32",
    "s_bfe_i32", "s_bfe_u32", "s_bfm_b32", "s_brev_b32", "s_cmp_eq_i32", "s_cmp_eq_u32", "s_cmp_ge_i32",
    "s_cmp_ge_u32", "s_cmp_gt_i32", "s_cmp_gt_u32", "s_cmp_le_i32", "s_cmp_le_u32", "s_cmp_lg_i32", "s_cmp_lg_u32",
    "s_cmp_lt_i32", "s_cmp_lt_u32", "s_cselect_b32", "s_ff1_i32_b32", "s_flbit_i32_b32", "s_lshl_b32",
    "s_lshr_b32", "s_max_i32", "s_max_u32", "s_min_i32", "s_min_u32", "s_mov_b32", "s_mov_b64", "s_mul_hi_i32", "s_mul_hi_u32",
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
    "v_cvt_i32_f32", "v_cvt_pkrtz_f16_f32", "v_cvt_u32_f32", "v_div_fmas_f32", "v_dot2c_f32_f16", "v_dot4c_i32_i8", "v_exp_f32",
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



PRELUDE_HEAD = """ByteAddressBuffer g_mem : register(t0);
uint _ld(uint a) { return g_mem.Load(a); }
"""
PRELUDE_MATH = """uint _mix(uint x) { x = (x ^ (x >> 16)) * 0x7FEB352Du; x = (x ^ (x >> 15)) * 0x846CA68Bu; return x ^ (x >> 16); }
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
PRELUDE = "\n".join([PRELUDE_HEAD, PRELUDE_MATH, PRELUDE_IMAGE, PRELUDE_LERP, PRELUDE_IMAGE_MEM])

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


class Lifter(object):
    def __init__(self, stage, sig=None, bindings=None):
        self.stage = stage
        self.gpu = bindings
        if bindings is not None and stage != "cs":
            raise Unsupported("gpu_bindings_stage_%s" % stage, 0)
        self.table = {}
        self.sgpr_written = set()
        self.image_dims = {}
        self.cbv_extent = {}
        self.sig = sig or {}
        self.sig_in = [e for e in self.sig.get("in") or [] if not e["system"]]
        self.sig_regs = []
        for _e in self.sig_in:
            _group = next((g for g in self.sig_regs if g["register"] == _e["register"]), None)
            if _group is None:
                _group = {"register": _e["register"], "mask": 0, "rows": []}
                self.sig_regs.append(_group)
            _group["mask"] |= _e["mask"]
            _group["rows"].append(_e)
        self.sig_out = self.sig.get("out") or []
        self.body = []
        self.exports = {}
        self.defined = set()
        self.inputs = []
        self.read_unwritten = []
        self.snapshots = 0
        self.scc_known = True
        self.temps = 0
        self.branch_open = {}
        self.branch_close = {}
        self.mode = "structured"
        self.limit = 0
        self.extra = set()
        self.blocks = []
        self.chunks = {}
        self.block_tail = {}
        self.block_of = {}
        self.interp_attrs = set()
        self.key = "vid" if stage in ("vs", "ms") else "0u"
        self.cs_returned = False
        self.numthreads = tuple(self.sig.get("numthreads") or (8, 8, 1))
        self.user_sgpr, self.group_regs, self.tidig = cs_layout(self.sig.get("rsrc2")) if stage == "cs" else (0, (), 0)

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
            return "0x%08Xu" % ((192 - raw) & 0xFFFFFFFF)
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

    def plan_control_flow(self, ins):
        offsets = {i.offset for i in ins}
        limit = self.limit = ins[-1].offset + ins[-1].size
        spans = []
        blocks = False
        for i in ins:
            if i.format != "sopp" or i.name not in SCALAR_BRANCHES:
                continue
            target = i.offset + 4 + i.fields["simm16_signed"] * 4
            if target != limit and target not in offsets:
                raise Unsupported("branch_target", i.offset)
            if target <= i.offset or target == limit:
                blocks = True
            spans.append((i.offset, target))
            self.branch_open[i.offset] = SCALAR_BRANCHES[i.name]
        for a, (o1, c1) in enumerate(spans):
            for o2, c2 in spans[a + 1:]:
                if o1 < o2 < c1 < c2 or o2 < o1 < c2 < c1:
                    blocks = True
            self.branch_close[c1] = self.branch_close.get(c1, 0) + 1
        if blocks:
            self.mode = "blocks"
            self.branch_open = {}
            self.branch_close = {}
            self.plan_blocks(ins, offsets)
        return self.branch_open

    def plan_blocks(self, ins, offsets):
        targets = set()
        for i in ins:
            if i.format == "sopp" and i.name in SCALAR_BRANCHES:
                target = i.offset + 4 + i.fields["simm16_signed"] * 4
                if target in offsets:
                    targets.add(target)
        starts = []
        tail = False
        for i in ins:
            if not starts or tail or i.offset in targets:
                if not starts or starts[-1] != i.offset:
                    starts.append(i.offset)
            tail = i.format == "sopp" and i.name in SCALAR_BRANCHES
        self.blocks = starts
        self.block_tail = {}
        self.block_of = {}
        n = 0
        for i in ins:
            while n + 1 < len(starts) and i.offset >= starts[n + 1]:
                n += 1
            self.block_tail[starts[n]] = i
            self.block_of[i.offset] = starts[n]

    def close_blocks(self):
        for start in self.blocks:
            last = self.block_tail.get(start)
            if last is None or (last.format == "sopp" and (last.name in SCALAR_BRANCHES or last.name == "s_endpgm")):
                continue
            nxt = last.offset + last.size
            chunk = self.chunks.setdefault(start, [])
            chunk.append("pc = 0xFFFFFFFFu;" if nxt == self.limit else "pc = %du;" % nxt)
            chunk.append("continue;")

    def need(self, name):
        self.extra.add(name)

    def pair_src(self, raw, literal=None, literal_hi=None):
        if raw == 255:
            if literal is None:
                raise Unsupported("sop_src_255", self.offset)
            return "0x%08Xu" % (literal & 0xFFFFFFFF), "0x%08Xu" % ((literal_hi or 0) & 0xFFFFFFFF)
        if raw == 106:
            self.need("vcc_hi")
            return "vcc_lo", "vcc_hi"
        if raw == 126:
            self.need("exec_hi")
            return "exec_lo", "exec_hi"
        if raw in (107, 124, 127):
            raise Unsupported("sop_src_%d" % raw, self.offset)
        if raw >= 128:
            return self.sop_src(raw), "0u"
        return self.s(raw), self.s(raw + 1)

    def pair_dst(self, dst):
        if dst == 124:
            raise Unsupported("sop_dst_m0", self.offset)
        return "s%d" % dst, "s%d" % (dst + 1)

    def store_pair(self, dst, lo, hi):
        dlo, dhi = self.pair_dst(dst)
        self.body.append("%s = %s;" % (dlo, lo))
        self.body.append("%s = %s;" % (dhi, hi))

    def sop2_b64(self, name, f):
        a_lo, a_hi = self.pair_src(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
        b_lo, b_hi = self.pair_src(f["ssrc1"], f.get("literal"), f.get("literal_hi"))
        dlo, dhi = self.pair_dst(f["sdst"])
        if name == "s_cselect_b64":
            self.store_pair(f["sdst"], "scc ? %s : %s" % (a_lo, b_lo), "scc ? %s : %s" % (a_hi, b_hi))
            return
        if name in ("s_lshl_b64", "s_lshr_b64"):
            self.temps += 1
            k = "k%d" % self.temps
            self.body.append("uint %s = %s & 63u;" % (k, b_lo))
            self.body.append("uint %sl = 0u; uint %sh = 0u;" % (k, k))
            self.body.append("if (%s == 0u) {" % k)
            self.body.append("    %sl = %s; %sh = %s;" % (k, a_lo, k, a_hi))
            self.body.append("} else {")
            self.body.append("    if (%s < 32u) {" % k)
            if name == "s_lshl_b64":
                self.body.append("        %sl = %s << %s;" % (k, a_lo, k))
                self.body.append("        %sh = (%s << %s) | (%s >> (32u - %s));" % (k, a_hi, k, a_lo, k))
            else:
                self.body.append("        %sl = (%s >> %s) | (%s << (32u - %s));" % (k, a_lo, k, a_hi, k))
                self.body.append("        %sh = %s >> %s;" % (k, a_hi, k))
            self.body.append("    } else {")
            if name == "s_lshl_b64":
                self.body.append("        %sl = 0u;" % k)
                self.body.append("        %sh = %s << (%s - 32u);" % (k, a_lo, k))
            else:
                self.body.append("        %sl = %s >> (%s - 32u);" % (k, a_hi, k))
                self.body.append("        %sh = 0u;" % k)
            self.body.append("    }")
            self.body.append("}")
            self.body.append("%s = %sl;" % (dlo, k))
            self.body.append("%s = %sh;" % (dhi, k))
            self.scc_known = False
            return
        expr = {"s_and_b64": ("%s & %s", "%s & %s"), "s_or_b64": ("%s | %s", "%s | %s"),
                "s_xor_b64": ("%s ^ %s", "%s ^ %s"), "s_andn2_b64": ("%s & ~%s", "%s & ~%s"),
                "s_orn2_b64": ("%s | ~%s", "%s | ~%s"), "s_nand_b64": ("~(%s & %s)", "~(%s & %s)"),
                "s_nor_b64": ("~(%s | %s)", "~(%s | %s)"), "s_xnor_b64": ("~(%s ^ %s)", "~(%s ^ %s)")}.get(name)
        if expr is None:
            raise Unsupported(name, self.offset)
        self.temps += 1
        tlo, thi = "p%da" % self.temps, "p%db" % self.temps
        self.body.append("uint %s = %s; uint %s = %s;" % (tlo, expr[0] % (a_lo, b_lo), thi, expr[1] % (a_hi, b_hi)))
        self.body.append("%s = %s;" % (dlo, tlo))
        self.body.append("%s = %s;" % (dhi, thi))
        self.body.append("scc = ((%s | %s) != 0u) ? 1u : 0u;" % (tlo, thi))
        self.scc_known = True

    def sop1_b64(self, name, f):
        lo, hi = self.pair_src(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
        dst = f["sdst"]
        if name == "s_wqm_b64":
            self.store_pair(dst, lo, hi)
            return
        if name == "s_not_b64":
            self.store_pair(dst, "~%s" % lo, "~%s" % hi)
            self.scc_known = False
            return
        if name in ("s_and_saveexec_b64", "s_or_saveexec_b64"):
            self.need("exec_hi")
            self.store_pair(dst, "exec_lo", "exec_hi")
            op = "&" if name == "s_and_saveexec_b64" else "|"
            self.body.append("exec_lo = exec_lo %s %s;" % (op, lo))
            self.body.append("exec_hi = exec_hi %s %s;" % (op, hi))
            self.scc_known = False
            return
        if name == "s_bcnt1_i32_b64":
            self.body.append("s%d = countbits(%s) + countbits(%s);" % (dst, lo, hi))
            self.scc_known = False
            return
        if name == "s_ff1_i32_b64":
            self.temps += 1
            k = "k%d" % self.temps
            self.body.append("uint %s = 0u;" % k)
            self.body.append("if (%s != 0u) {" % lo)
            self.body.append("    %s = firstbitlow(%s);" % (k, lo))
            self.body.append("} else {")
            self.body.append("    if (%s != 0u) {" % hi)
            self.body.append("        %s = firstbitlow(%s) + 32u;" % (k, hi))
            self.body.append("    } else {")
            self.body.append("        %s = 0xFFFFFFFFu;" % k)
            self.body.append("    }")
            self.body.append("}")
            self.body.append("s%d = %s;" % (dst, k))
            self.scc_known = False
            return
        raise Unsupported(name, self.offset)

    def mov_b64(self, f):
        dst = f["sdst"]
        if dst == 124:
            raise Unsupported("s_mov_b64_m0", self.offset)
        raw = f["ssrc0"]
        if raw == 255:
            if f.get("literal") is None:
                raise Unsupported("sop_src_255", self.offset)
            self.body.append("s%d = 0x%08Xu;" % (dst, f["literal"] & 0xFFFFFFFF))
            self.body.append("s%d = 0x%08Xu;" % (dst + 1, (f.get("literal_hi") or 0) & 0xFFFFFFFF))
            return
        if raw == 106:
            self.need("vcc_hi")
            self.body.append("s%d = vcc_lo;" % dst)
            self.body.append("s%d = vcc_hi;" % (dst + 1))
            return
        if raw == 126:
            self.need("exec_hi")
            self.body.append("s%d = exec_lo;" % dst)
            self.body.append("s%d = exec_hi;" % (dst + 1))
            return
        if raw >= 128:
            self.body.append("s%d = %s;" % (dst, self.sop_src(raw)))
            self.body.append("s%d = 0u;" % (dst + 1))
            return
        self.temps += 1
        self.body.append("uint c%da = s%d; uint c%db = s%d;" % (self.temps, raw, self.temps, raw + 1))
        self.body.append("s%d = c%da;" % (dst, self.temps))
        self.body.append("s%d = c%db;" % (dst + 1, self.temps))

    def branch_block(self, ins):
        target = ins.offset + 4 + ins.fields["simm16_signed"] * 4
        if ins.name == "s_branch":
            self.body.append("pc = %du;" % target if target != self.limit else "pc = 0xFFFFFFFFu;")
            self.body.append("continue;")
            return
        if target == self.limit:
            self.body.append("if (%s) {" % TAKEN[ins.name])
            self.body.append("    break;")
            self.body.append("}")
        else:
            self.body.append("if (%s) {" % TAKEN[ins.name])
            self.body.append("    pc = %du;" % target)
            self.body.append("    continue;")
            self.body.append("}")
        self.body.append("pc = %du; continue;" % (ins.offset + ins.size))

    def load_words(self, targets, addr):
        self.temps += 1
        t = "a%d" % self.temps
        self.body.append("uint %s = %s;" % (t, addr))
        for k, dst in enumerate(targets):
            self.body.append("%s = _ld(%s + %du);" % (dst, t, 4 * k))
            if dst[0] == "v":
                self.defined.add(int(dst[1:]))

    def lift(self, ins):
        name = ins.name
        f = ins.fields
        self.offset = ins.offset
        if self.mode == "blocks":
            self.body = self.chunks.setdefault(self.block_of.get(ins.offset, ins.offset), [])
        else:
            for _ in range(self.branch_close.get(ins.offset, 0)):
                self.body.append("}")
            if self.branch_open.get(ins.offset):
                self.body.append("if (%s) {" % self.branch_open[ins.offset])
                return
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
            if "vdst" not in f:
                raise Unsupported(name, ins.offset)
            self.emit(f["vdst"], self.template(ALU1, name), {"a": self.operand(f["src0"])})
            return
        if ins.format == "vop3":
            if name == "v_readlane_b32":
                if self.stage != "cs":
                    raise Unsupported(name, ins.offset)
                self.readlane(ins)
                return
            if f["clamp"] or f["omod"] or any(f["neg"]) or any(f["abs"]) or any(f["op_sel"]):
                raise Unsupported("vop3_modifier", ins.offset, "clamp=%s omod=%s neg=%s abs=%s op_sel=%s" % (f["clamp"], f["omod"], f["neg"], f["abs"], f["op_sel"]))
            if name == "v_cndmask_b32":
                self.emit(f["vdst"], ("((c & 1u) != 0u) ? b : a", U), {"a": self.operand(f["src0"]), "b": self.operand(f["src1"]), "c": self.operand(f["src2"])})
                return
            self.emit(f["vdst"], self.template(ALU3, name), {"a": self.operand(f["src0"]), "b": self.operand(f["src1"]), "c": self.operand(f["src2"]), "d": "v%d" % f["vdst"]})
            return
        if ins.format == "vopc":
            if name.startswith("v_cmpx"):
                if self.stage != "cs":
                    raise Unsupported(name, ins.offset)
                if self.cs_returned:
                    raise Unsupported("cs_cmpx_after_return", ins.offset)
                cond = self.subst(self.template(CMP, name.replace("v_cmpx_", "v_cmp_", 1))[0], {"a": self.operand(f["src0"]), "b": self.operand(f["src1"])})
                self.body.append("    if (!(%s)) {" % cond)
                self.body.append("        return;")
                self.body.append("    }")
                self.cs_returned = True
                return
            cond = self.subst(self.template(CMP, name)[0], {"a": self.operand(f["src0"]), "b": self.operand(f["src1"])})
            self.body.append("    vcc_lo = (%s) ? 0xFFFFFFFFu : 0u;" % cond)
            return
        if ins.format == "sop2":
            if "b64" in name:
                self.sop2_b64(name, f)
                return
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
            if name == "s_mov_b64":
                self.mov_b64(f)
                return
            if name in ("s_wqm_b64", "s_and_saveexec_b64", "s_or_saveexec_b64", "s_bcnt1_i32_b64",
                        "s_ff1_i32_b64", "s_not_b64"):
                self.sop1_b64(name, f)
                return
            src = self.sop_src(f["ssrc0"], f["literal"])
            dst = "m0" if f["sdst"] == 124 else "s%d" % f["sdst"]
            self.body.append("%s = %s;" % (dst, self.subst(self.template(SOP1, name)[0], {"a": src})))
            if name not in ("s_mov_b32", "s_mov_b64"):
                self.scc_known = False
            return
        if ins.format == "sopc":
            self.body.append("    scc = (%s) ? 1u : 0u;" % self.subst(self.template(SOPC, name)[0], {"a": self.sop_src(f["ssrc0"], f["literal"] if f["ssrc0"] == 255 else None), "b": self.sop_src(f["ssrc1"], f["literal"] if f["ssrc1"] == 255 else None)}))
            self.scc_known = True
            return
        if ins.format == "sopk":
            if name in ("s_setreg_imm32_b32", "s_waitcnt_vscnt"):
                return
            if name == "s_movk_i32":
                self.body.append("    s%d = 0x%08Xu;" % (f["sdst"], f["simm16_signed"] & 0xFFFFFFFF))
                return
            raise Unsupported(name, ins.offset)
        if ins.format == "sopp":
            if name in SCALAR_BRANCHES:
                self.branch_block(ins)
                return
            if name in NOP_SOPP or name == "s_endpgm":
                if name == "s_endpgm" and self.mode == "blocks":
                    self.body.append("break;")
                elif name == "s_barrier" and self.stage == "cs":
                    if self.cs_returned:
                        raise Unsupported("cs_barrier_after_return", ins.offset)
                    self.body.append("    _bar();")
                return
            raise Unsupported(name, ins.offset)
        if ins.format == "exp":
            tgt = EXP_TARGETS.get(f["target"])
            if tgt is None:
                raise Unsupported("exp_target_%d" % f["target"], ins.offset)
            comps = [None] * 4
            if f["compr"]:
                picks = {}
                for k in range(4):
                    if not f["en"][k]:
                        comps[k] = "0.0"
                        continue
                    slot = f["src"][k // 2]
                    if slot not in picks:
                        self.snapshots += 1
                        tmp = "e%d" % self.snapshots
                        self.body.append("uint %s = %s;" % (tmp, self.v(slot)))
                        picks[slot] = tmp
                    comps[k] = ("f16tof32(%s & 0xFFFFu)" if k % 2 == 0 else "f16tof32(%s >> 16)") % picks[slot]
            else:
                for k in range(4):
                    if f["en"][k]:
                        self.snapshots += 1
                        tmp = "e%d" % self.snapshots
                        self.body.append("uint %s = %s;" % (tmp, self.v(f["src"][k])))
                        comps[k] = "asfloat(%s)" % tmp
                    else:
                        comps[k] = "0.0"
            if self.mode == "blocks":
                names = ["o_%s_%d" % (tgt, k) for k in range(4)]
                for k in range(4):
                    self.body.append("%s = asuint(%s);" % (names[k], comps[k]))
                self.exports[tgt] = names
                return
            self.exports[tgt] = comps
            return
        if ins.format == "vintrp":
            if name == "v_interp_mov_f32":
                if f["op"] != 2 or f["vaddr"] != 2:
                    raise Unsupported("vintrp_%s_%d" % (str(name), f["vaddr"]), ins.offset)
            elif name not in ("v_interp_p1_f32", "v_interp_p2_f32"):
                raise Unsupported("vintrp_%s_%d" % (str(name), f["vaddr"]), ins.offset)
            if self.stage != "ps":
                raise Unsupported("vintrp_in_%s" % self.stage, ins.offset)
            if self.sig_regs:
                if f["attr"] >= len(self.sig_regs):
                    raise Unsupported("interp_attr_%d_not_in_ISG1" % f["attr"], ins.offset)
                if not (1 << f["attrchan"]) & self.sig_regs[f["attr"]]["mask"]:
                    raise Unsupported("interp_chan_outside_ISG1_mask", ins.offset)
            self.interp_attrs.add(f["attr"])
            if name == "v_interp_p1_f32":
                self.body.append("v%d = 0u;" % f["vdst"])
            else:
                self.body.append("v%d = asuint(in%d.%s);" % (f["vdst"], f["attr"], "xyzw"[f["attrchan"]]))
            self.defined.add(f["vdst"])
            return
        if ins.format == "smem":
            count = SMEM_DWORD_LOADS.get(name)
            if count is None:
                raise Unsupported(name, ins.offset)
            soff = "s%d" % (f["soffset"] >> 1) if f["soffset"] != SMEM_NULL_SOFFSET else "0u"
            if self.gpu is not None:
                self.gpu_smem(name, f, count, soff, ins)
                return
            self.load_words(["s%d" % (f["sdst"] + k) for k in range(count)],
                            "s%d + %s + 0x%Xu" % (f["sbase"], soff, f["offset"]))
            return
        if ins.format == "mubuf":
            count = MUBUF_DWORD_LOADS.get(name)
            if count is None:
                raise Unsupported(name, ins.offset)
            if f["idxen"] or f["tfe"]:
                raise Unsupported("mubuf_%s" % ("idxen" if f["idxen"] else "tfe"), ins.offset)
            soff = "s%d" % f["soffset"] if f["soffset"] != MUBUF_NULL_SOFFSET else "0u"
            self.load_words(["v%d" % (f["vdst"] + k) for k in range(count)],
                            "s%d + %s + v%d + 0x%Xu" % (f["srsrc"], soff, f["vaddr"], f["offset"]))
            return
        if ins.format == "mimg":
            self.image(ins)
            return
        if ins.format == "ds":
            self.ds(ins)
            return
        raise Unsupported("%s_%s" % (ins.format, name), ins.offset)

    def image_coords(self, f, count):
        if f["nsa"]:
            regs = [f["vaddr"]] + list(f["vaddr_hi"][:count - 1])
        else:
            regs = [f["vaddr"] + k for k in range(count)]
        out = []
        for idx in regs:
            self.temps += 1
            name = "k%d" % self.temps
            self.body.append("    uint %s = %s;" % (name, self.v(idx)))
            out.append(name)
        return out

    def image(self, ins):
        f = ins.fields
        if ins.name == IMAGE_STORE:
            self.image_store(ins)
            return
        if self.gpu is not None:
            self.gpu_image(ins)
            return
        kind = IMAGE_OPS.get(ins.name)
        if kind is None:
            raise Unsupported(ins.name, ins.offset)
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if kind == "gather":
            if bin(f["dmask"]).count("1") != 1:
                raise Unsupported("image_gather_dmask", ins.offset)
        elif f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        sbase = f["srsrc"]
        width = "(s%d & 0x3FFFu) + 1u" % (sbase + 2)
        height = "((s%d >> 16) & 0x3FFFu) + 1u" % (sbase + 2)
        if f["a16"]:
            if f["dim"] != IMAGE_DIM_2D:
                raise Unsupported("image_a16_array", ins.offset)
            self.temps += 1
            packed = "k%d" % self.temps
            self.body.append("    uint %s = %s;" % (packed, self.v(f["vaddr"])))
            coords = ["f16tof32(%s & 0xFFFFu)" % packed, "f16tof32(%s >> 16)" % packed]
            suffix = "2"
        else:
            regs = self.image_coords(f, 3 if f["dim"] == IMAGE_DIM_2D_ARRAY else 2)
            coords = ["f(%s)" % regs[0], "f(%s)" % regs[1]]
            if f["dim"] == IMAGE_DIM_2D_ARRAY:
                coords = ["img_int(f(%s))" % regs[2]] + coords
            suffix = "3" if f["dim"] == IMAGE_DIM_2D_ARRAY else "2"
        call = "img_%s%s(s%d, %s, %s, %s" % (kind, suffix, sbase, width, height, ", ".join(coords))
        if kind == "gather":
            chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
            for k in range(4):
                self.body.append("    v%d = %s, %du, %du);" % (f["vdst"] + k, call, chan, k))
                self.defined.add(f["vdst"] + k)
            return
        for k in range(4):
            if not (f["dmask"] >> k) & 1:
                continue
            self.body.append("    v%d = %s, %du);" % (f["vdst"] + k, call, k))
            self.defined.add(f["vdst"] + k)

    def image_store(self, ins):
        f = ins.fields
        if self.gpu is not None:
            self.gpu_image_store(ins)
            return
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        if f["a16"]:
            raise Unsupported("image_a16_array", ins.offset)
        sbase = f["srsrc"]
        width = "(s%d & 0x3FFFu) + 1u" % (sbase + 2)
        height = "((s%d >> 16) & 0x3FFFu) + 1u" % (sbase + 2)
        regs = self.image_coords(f, 3 if f["dim"] == IMAGE_DIM_2D_ARRAY else 2)
        if f["dim"] == IMAGE_DIM_2D_ARRAY:
            call = "img_addr3(s%d, %s, %s, %s, %s, %s" % (sbase, width, height, regs[2], regs[0], regs[1])
        else:
            call = "img_addr2(s%d, %s, %s, %s, %s" % (sbase, width, height, regs[0], regs[1])
        for k in range(4):
            if not (f["dmask"] >> k) & 1:
                continue
            self.body.append("    _st(%s, %du), %s);" % (call, k, self.v(f["vdst"] + k)))

    def gpu_require(self, reg, ins):
        slot = self.table.get(reg)
        if slot is None:
            raise Unsupported("gpu_s%d_unbound" % reg, ins.offset)
        return self.gpu["slots"][slot]

    def gpu_dims(self, entry, array, tag, ins):
        dim = "arr" if array else "2d"
        known = self.image_dims.setdefault(entry["slot"], dim)
        if known != dim:
            raise Unsupported("gpu_slot_%d_mixed_dim" % entry["slot"], ins.offset)
        name = gpu_bindings.resource_name(entry)
        w, h = "gw%d" % tag, "gh%d" % tag
        if array:
            self.body.append("    uint %s, %s, %s;" % (w, h, "ge%d" % tag))
            self.body.append("    %s.GetDimensions(%s, %s, %s);" % (name, w, h, "ge%d" % tag))
        else:
            self.body.append("    uint %s, %s;" % (w, h))
            self.body.append("    %s.GetDimensions(%s, %s);" % (name, w, h))
        return w, h

    def gpu_texel(self, entry, array, x, y, z):
        name = gpu_bindings.resource_name(entry)
        if entry["kind"] == "uav":
            return "%s[%s]" % (name, "int3(%s, %s, %s)" % (x, y, z) if array else "int2(%s, %s)" % (x, y))
        return "%s.Load(%s)" % (name, "int4(%s, %s, %s, 0)" % (x, y, z) if array else "int3(%s, %s, 0)" % (x, y))

    def gpu_smem(self, name, f, count, soff, ins):
        if name.startswith("s_buffer_load"):
            entry = self.gpu_require(f["sbase"], ins)
            if entry["kind"] != "cbv":
                raise Unsupported("gpu_sbuffer_%s" % entry["kind"], ins.offset)
            if soff != "0u":
                raise Unsupported("gpu_sbuffer_soffset", ins.offset)
            base = f["offset"] >> 2
            self.cbv_extent[entry["slot"]] = max(self.cbv_extent.get(entry["slot"], 0), base + count)
            for k in range(count):
                self.body.append("    s%d = _pick(%s[%du], %du);"
                                 % (f["sdst"] + k, gpu_bindings.buffer_name(entry), (base + k) >> 2, (base + k) & 3))
                self.sgpr_written.add(f["sdst"] + k)
            return
        if f["sbase"] != self.gpu["table_sgpr"]:
            raise Unsupported("gpu_sload_s%d" % f["sbase"], ins.offset)
        if soff != "0u":
            raise Unsupported("gpu_sload_soffset", ins.offset)
        if f["offset"] % gpu_bindings.SLOT_BYTES:
            raise Unsupported("gpu_sload_unaligned", ins.offset)
        slot = f["offset"] // gpu_bindings.SLOT_BYTES
        if slot not in self.gpu["slots"]:
            raise Unsupported("gpu_slot_%d_unplanned" % slot, ins.offset)
        self.table[f["sdst"]] = slot

    def gpu_coords(self, f, array):
        if f["a16"]:
            if array:
                raise Unsupported("image_a16_array", self.offset)
            self.temps += 1
            packed = "k%d" % self.temps
            self.body.append("    uint %s = %s;" % (packed, self.v(f["vaddr"])))
            return "f16tof32(%s & 0xFFFFu)" % packed, "f16tof32(%s >> 16)" % packed, None
        regs = self.image_coords(f, 3 if array else 2)
        return "f(%s)" % regs[0], "f(%s)" % regs[1], ("img_int(f(%s))" % regs[2]) if array else None

    def gpu_image(self, ins):
        f = ins.fields
        kind = IMAGE_OPS.get(ins.name)
        if kind is None:
            raise Unsupported(ins.name, ins.offset)
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        array = f["dim"] == IMAGE_DIM_2D_ARRAY
        entry = self.gpu_require(f["srsrc"], ins)
        if entry["kind"] == "cbv":
            raise Unsupported("image_on_cbv_slot", ins.offset)
        self.temps += 1
        n = self.temps
        w, h = self.gpu_dims(entry, array, n, ins)
        s, t, z = self.gpu_coords(f, array)
        load = lambda x, y: self.gpu_texel(entry, array, x, y, z if z is not None else "0")
        self.body.append("    float gu%d = %s * f(%s) - 0.5;" % (n, s, w))
        self.body.append("    float gv%d = %s * f(%s) - 0.5;" % (n, t, h))
        if kind == "gather":
            if bin(f["dmask"]).count("1") != 1:
                raise Unsupported("image_gather_dmask", ins.offset)
            chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
            for k in range(4):
                self.body.append("    int xi%d_%d = img_int(img_floor(gu%d)) + (int)(%du & 1u);" % (n, k, n, k))
                self.body.append("    int yi%d_%d = img_int(img_floor(gv%d)) + (int)(%du >> 1);" % (n, k, n, k))
                self.body.append("    uint4 g%d_%d = %s;" % (n, k, load("img_clamp(xi%d_%d, %s)" % (n, k, w), "img_clamp(yi%d_%d, %s)" % (n, k, h))))
                self.body.append("    v%d = _pick(g%d_%d, %du);" % (f["vdst"] + k, n, k, chan))
                self.defined.add(f["vdst"] + k)
            return
        self.body.append("    float gfu%d = img_floor(gu%d);" % (n, n))
        self.body.append("    float gfv%d = img_floor(gv%d);" % (n, n))
        if kind == "sample":
            taps = (("00", "img_clamp(img_int(gfu%d), %s)" % (n, w), "img_clamp(img_int(gfv%d), %s)" % (n, h)),
                    ("10", "img_clamp(img_int(gfu%d + 1.0), %s)" % (n, w), "img_clamp(img_int(gfv%d), %s)" % (n, h)),
                    ("01", "img_clamp(img_int(gfu%d), %s)" % (n, w), "img_clamp(img_int(gfv%d + 1.0), %s)" % (n, h)),
                    ("11", "img_clamp(img_int(gfu%d + 1.0), %s)" % (n, w), "img_clamp(img_int(gfv%d + 1.0), %s)" % (n, h)))
            for tag, xe, ye in taps:
                self.body.append("    uint4 t%s%d = %s;" % (tag, n, load(xe, ye)))
            for k in range(4):
                if not (f["dmask"] >> k) & 1:
                    continue
                self.body.append("    v%d = img_sample4(t00%d, t10%d, t01%d, t11%d, gu%d - gfu%d, gv%d - gfv%d, %du);"
                                 % (f["vdst"] + k, n, n, n, n, n, n, n, n, k))
                self.defined.add(f["vdst"] + k)
            return
        self.body.append("    uint4 l%d = %s;" % (n, load("img_clamp(img_int(%s), %s)" % (s, w), "img_clamp(img_int(%s), %s)" % (t, h))))
        for k in range(4):
            if not (f["dmask"] >> k) & 1:
                continue
            self.body.append("    v%d = _pick(l%d, %du);" % (f["vdst"] + k, n, k))
            self.defined.add(f["vdst"] + k)

    def gpu_image_store(self, ins):
        f = ins.fields
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        if f["a16"]:
            raise Unsupported("image_a16_array", ins.offset)
        array = f["dim"] == IMAGE_DIM_2D_ARRAY
        entry = self.gpu_require(f["srsrc"], ins)
        if entry["kind"] != "uav":
            raise Unsupported("image_store_on_%s" % entry["kind"], ins.offset)
        dim = "arr" if array else "2d"
        if self.image_dims.setdefault(entry["slot"], dim) != dim:
            raise Unsupported("gpu_slot_%d_mixed_dim" % entry["slot"], ins.offset)
        self.temps += 1
        n = self.temps
        regs = self.image_coords(f, 3 if array else 2)
        index = "int3(%s, %s, %s)" % (regs[0], regs[1], ("int(%s)" % regs[2]) if array else "0") if array \
            else "int2(int(%s), int(%s))" % (regs[0], regs[1])
        name = gpu_bindings.resource_name(entry)
        self.body.append("    uint4 gt%d = %s[%s];" % (n, name, index))
        for k in range(4):
            if not (f["dmask"] >> k) & 1:
                continue
            self.body.append("    gt%d = _set(gt%d, %du, v%d);" % (n, n, k, f["vdst"] + k))
        self.body.append("    %s[%s] = gt%d;" % (name, index, n))

    def ds(self, ins):
        f = ins.fields
        n = ins.name
        if f["gds"]:
            raise Unsupported("ds_gds", ins.offset)
        addr = self.v(f["vaddr"])
        if n == "ds_write_b32":
            self.body.append("    _sts(%s + 0x%Xu, %s);" % (addr, f["offset0"], self.v(f["data0"])))
            return
        if n == "ds_read_b32":
            self.body.append("    v%d = _lds(%s + 0x%Xu);" % (f["vdst"], addr, f["offset0"]))
            self.defined.add(f["vdst"])
            return
        if n == "ds_swizzle_b32":
            self.swizzle(ins)
            return
        if n == "ds_read2_b32":
            self.body.append("    v%d = _lds(%s + 0x%Xu); v%d = _lds(%s + 0x%Xu);"
                             % (f["vdst"], addr, 4 * f["offset0"], f["vdst"] + 1, addr, 4 * f["offset1"]))
            self.defined.add(f["vdst"])
            self.defined.add(f["vdst"] + 1)
            return
        raise Unsupported("%s_%s" % (ins.format, n), ins.offset)

    def lane_index(self):
        if self.numthreads[2] != 1:
            raise Unsupported("cs_lane_index_3d", self.offset)
        self.temps += 1
        lin = "k%d" % self.temps
        self.body.append("    uint %s = (tid.y * %du) + tid.x;" % (lin, self.numthreads[0]))
        return lin

    def swizzle(self, ins):
        f = ins.fields
        if self.cs_returned:
            raise Unsupported("cs_swizzle_after_return", ins.offset)
        imm = f["offset0"] | (f["offset1"] << 8)
        if imm & 0x8000:
            raise Unsupported("ds_swizzle_qdmode", ins.offset)
        and_mask = imm & 0x1F
        or_mask = (imm >> 5) & 0x1F
        xor_mask = (imm >> 10) & 0x1F
        lin = self.lane_index()
        self.temps += 1
        peer = "k%d" % self.temps
        self.body.append("    uint %s = (%s & 0xFFFFFFE0u) | (((%s & 0x%Xu) | 0x%Xu) ^ 0x%Xu);"
                         % (peer, lin, lin, and_mask, or_mask, xor_mask))
        self.body.append("    _sput(%s, %s);" % (lin, self.v(f["vaddr"])))
        self.body.append("    _bar();")
        self.body.append("    v%d = _sget(%s);" % (f["vdst"], peer))
        self.body.append("    _bar();")
        self.defined.add(f["vdst"])

    def readlane(self, ins):
        f = ins.fields
        if self.cs_returned:
            raise Unsupported("cs_readlane_after_return", ins.offset)
        lin = self.lane_index()
        self.body.append("    _sput(%s, %s);" % (lin, self.operand(f["src0"])))
        self.body.append("    _bar();")
        self.body.append("    s%d = _sget((%s & 0xFFFFFFC0u) | (%s & 63u));" % (f["vdst"], lin, self.operand(f["src1"])))
        self.body.append("    _bar();")

    def targets(self):
        outs = []
        for tgt in sorted(self.exports, key=lambda t: (t.startswith("param"), t)):
            if tgt.startswith("mrt"):
                sem = "SV_Target%d" % int(tgt[3:])
                if self.sig_out:
                    slots = [e for e in self.sig_out if e["semantic"] == "SV_Target" and e["index"] == int(tgt[3:])]
                    if not slots:
                        raise Unsupported("exp_%s_not_in_OSG1" % tgt, 0)
            elif tgt == "pos0":
                sem = "SV_Position"
            elif tgt.startswith("param"):
                sem = "TEXCOORD%d" % int(tgt[5:])
            elif tgt.startswith("pos"):
                raise Unsupported("exp_%s_needs_OSG1" % tgt, 0)
            else:
                sem = "SEM_%s" % tgt.upper()
            outs.append((tgt, sem))
        return outs

    def render(self, entry_name="main"):
        cs = self.stage == "cs"
        out_struct = "PSOut" if self.stage == "ps" else "VSOut"
        outs = [] if cs else self.targets()
        struct = "struct %s { %s };" % (out_struct, " ".join("float4 %s : %s;" % (t, s) for t, s in outs))
        used_s = set()
        body_lines = self.body if self.mode != "blocks" else [l for s in self.blocks for l in self.chunks.get(s, [])]
        for line in body_lines:
            used_s.update(int(k) for k in re.findall(r"\bs(\d+)\b", line))
        if cs:
            params = ["uint3 tid : SV_GroupThreadID", "uint3 gid : SV_GroupID"]
            if self.gpu is None:
                lines = [PRELUDE, PRELUDE_CS]
            else:
                sizes = {slot: (extent + 3) // 4 for slot, extent in self.cbv_extent.items()}
                lines = [PRELUDE_GPU, PRELUDE_CS_SHARED] + gpu_bindings.declarations(self.gpu, self.image_dims, sizes)
        else:
            if self.stage == "ps":
                if self.sig_regs:
                    params = ["float4 in%d : %s%d" % (idx, self.sig_regs[idx]["rows"][0]["semantic"], self.sig_regs[idx]["rows"][0]["index"])
                              for idx in sorted(self.interp_attrs)]
                else:
                    params = ["float4 in%d : TEXCOORD%d" % (idx, idx) for idx in sorted(self.interp_attrs)]
            else:
                params = ["uint vid : SV_VertexID"]
            lines = [PRELUDE, struct]
        if cs:
            lines.append("[numthreads(%d, %d, %d)]" % tuple(self.numthreads))
            lines.append("void %s(%s) {" % (entry_name, ", ".join(params)))
        else:
            lines.append("%s %s(%s) {" % (out_struct, entry_name, ", ".join(params)))
        lines.append("    uint vcc_lo = 0u; uint exec_lo = 0xFFFFFFFFu; uint scc = 0u; uint m0 = 0u;")
        for name in sorted(self.extra):
            lines.append("    uint %s = 0u;" % name)
        for idx in sorted(self.defined | set(self.read_unwritten)):
            if cs and idx < 3:
                continue
            lines.append("    uint v%d = 0u;" % idx)
        if cs:
            for idx in (0, 1, 2):
                if idx not in self.defined and idx not in self.read_unwritten:
                    continue
                if idx < self.tidig:
                    lines.append("    uint v%d = tid.%s;" % (idx, "xyz"[idx]))
                else:
                    lines.append("    uint v%d = 0u;" % idx)
        assigned_s = set()
        for line in body_lines:
            match = re.match(r"\s*s(\d+)\s*=", line)
            if match:
                assigned_s.add(int(match.group(1)))
        for idx in sorted(used_s | assigned_s):
            if cs and idx in self.group_regs:
                lines.append("    uint s%d = gid.%s;" % (idx, "xyz"[self.group_regs.index(idx)]))
            elif self.gpu is not None:
                if idx in self.sgpr_written or idx in assigned_s:
                    lines.append("    uint s%d = 0u;" % idx)
                elif self.gpu["constant_sgpr"] is not None and idx >= self.gpu["constant_sgpr"] \
                        and idx < self.gpu["constant_sgpr"] + self.gpu["constants"]:
                    lines.append("    uint s%d = _pick(g_rc[%du], %du);"
                                 % (idx, (idx - self.gpu["constant_sgpr"]) >> 2, (idx - self.gpu["constant_sgpr"]) & 3))
                else:
                    raise Unsupported("gpu_sgpr_s%d" % idx, 0)
            else:
                lines.append("    uint s%d = _rc(%s, %du);" % (idx, self.key, idx))
        if not cs and self.stage != "ps":
            lines.append("    v0 = vid;")
        if self.mode == "blocks":
            for tgt, names in sorted(self.exports.items()):
                for name in names:
                    lines.append("    uint %s = 0u;" % name)
            lines.append("    uint pc = 0u;")
            lines.append("    while (true) {")
            for n, start in enumerate(self.blocks):
                lines.append("        %s (pc == %du) {" % ("if" if n == 0 else "} else if", start))
                for line in self.chunks.get(start, []):
                    lines.append("            " + line.strip())
            lines.append("        } else {")
            lines.append("            break;")
            lines.append("        }")
            lines.append("    }")
        else:
            depth = 0
            for line in self.body:
                if line == "}":
                    depth -= 1
                lines.append("    " * max(depth, 0) + line.strip())
                if line.rstrip().endswith("{"):
                    depth += 1
        if not cs:
            lines.append("    %s o;" % out_struct)
            for tgt, sem in outs:
                comps = ["asfloat(%s)" % name for name in self.exports[tgt]] if self.mode == "blocks" else self.exports[tgt]
                lines.append("    o.%s = float4(%s);" % (tgt, ", ".join(comps)))
            lines.append("    return o;")
        lines.append("}")
        return "\n".join(lines)

def stage_signature(dxbc_bytes):
    import rpf9_shaders
    return {"in": rpf9_shaders.dxbc_signature(dxbc_bytes, b"ISG1"),
            "out": rpf9_shaders.dxbc_signature(dxbc_bytes, b"OSG1")}


def render_record(dxbc_bytes, stage="vs", bindings=None):
    import rpf9_shaders
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    lifter, _ = lift_function(stages[0]["code"], (stage or rpf9_shaders.STAGE_ID.get(stage_id, "vs")).lower(),
                              stage_signature(dxbc_bytes), bindings=bindings)
    return lifter.render()


def lift_function(code, stage="vs", sig=None, ins=None, bindings=None):
    if ins is None:
        body, tail = amdgcn.split_stream(code)
        body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
        ins = amdgcn.decode(struct.pack("<%dI" % len(body), *body))
    lifter = Lifter(stage, sig, bindings)
    lifter.plan_control_flow(ins)
    for i in ins:
        lifter.lift(i)
    if lifter.mode == "blocks":
        lifter.close_blocks()
    return lifter, ins
