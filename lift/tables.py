"""Shared GFX10 tables: opcode names, operand roles and the unsupported error."""

S_ENDPGM = 1
EXP_TARGETS = {12: "pos0", 13: "pos1", 14: "pos2", 15: "pos3", 8: "mrtz", 9: "null", 0: "mrt0", 1: "mrt1", 2: "mrt2",
               3: "mrt3", 4: "mrt4", 5: "mrt5", 6: "mrt6", 7: "mrt7"}
for _i in range(32):
    EXP_TARGETS[32 + _i] = "param%d" % _i
EXP_TARGETS[20] = "prim"


class Unsupported(Exception):
    def __init__(self, op, offset, detail=""):
        Exception.__init__(self, "%s at byte %d %s" % (op, offset, detail))
        self.op = op
        self.offset = offset
        self.detail = detail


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
    "v_rcp_f32": ("rcp(f(a))", F), "v_rcp_iflag_f32": ("rcp_iflag(f(a))", F), "v_rsq_f32": ("rsqrt(f(a))", F),
    "v_sqrt_f32": ("sqrt(f(a))", F), "v_rsq_clamp_f32": ("saturate(rsqrt(f(a)))", F),
    "v_rcp_clamp_f32": ("saturate(rcp(f(a)))", F),
    "v_floor_f32": ("floor(f(a))", F), "v_ceil_f32": ("ceil(f(a))", F),
    "v_trunc_f32": ("trunc(f(a))", F), "v_rndne_f32": ("round(f(a))", F),
    "v_fract_f32": ("frac(f(a))", F), "v_exp_f32": ("exp2(f(a))", F),
    "v_log_f32": ("log2(f(a))", F), "v_sin_f32": ("sin(f(a) * 6.283185307179586)", F),
    "v_cos_f32": ("cos(f(a) * 6.283185307179586)", F), "v_not_b32": ("~a", U),
    "v_cvt_f16_f32": ("f16_rne(f(a))", U), "v_cvt_f32_f16": ("f16tof32(a & 0xFFFFu)", F),
    "v_bfrev_b32": ("reversebits(a)", U), "v_ffbh_u32": ("firstbithigh(a)", U),
    "v_ffbl_b32": ("firstbitlow(a)", U), "v_ffbh_i32": ("firstbithigh(asint(a))", U),
}
ALU3 = {
    "v_fma_f32": ("mad(f(a), f(b), f(c))", F),
    "v_mad_u32_u24": ("mul_u24(a, b) + c", U), "v_mad_i32_i24": ("mul_i24(a, b) + c", U),
    "v_bfe_u32": ("bfe(c, b, a)", U), "v_bfi_b32": ("bfi(c, a, b)", U),
    "v_alignbit_b32": ("funnelshift_r(a, b, c)", U), "v_alignbyte_b32": ("funnelshift_r(a, b, (c & 3u) * 8u)", U),
    "v_min3_f32": ("min(min(f(a), f(b)), f(c))", F), "v_max3_f32": ("max(max(f(a), f(b)), f(c))", F),
    "v_med3_f32": ("med3(f(a), f(b), f(c))", F), "v_med3_i32": ("med3_i32(a, b, c)", U),
    "v_med3_u32": ("max(min(a, b), min(max(a, b), c))", U), "v_lshl_or_b32": ("(a << (b & 31u)) | c", U),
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
    "v_xad_u32": ("a + (b << (c & 31u))", U), "v_perm_b32": ("perm_b32(a, b, c)", U), "v_lshl_add_u32": ("(a << (b & 31u)) + c", U),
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
    "v_cmp_class_f32": ("(class_f32(a, b) != 0u)", U),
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
        "s_bitset1_b32": ("d | (1u << (a & 31u))", U), "s_abs_i32": ("abs(asint(a))", U), "s_sext_i32_i8": ("asuint((int)(int)(a << 24) >> 24)", U),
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
SENDMSG_NO_EFFECT = {9}
SMEM_DWORD_LOADS = {"s_buffer_load_dword": 1, "s_buffer_load_dwordx2": 2, "s_buffer_load_dwordx4": 4,
                    "s_buffer_load_dwordx8": 8, "s_buffer_load_dwordx16": 16,
                    "s_load_dword": 1, "s_load_dwordx2": 2, "s_load_dwordx4": 4,
                    "s_load_dwordx8": 8, "s_load_dwordx16": 16}
MUBUF_DWORD_LOADS = {"buffer_load_dword": 1, "buffer_load_dwordx2": 2, "buffer_load_dwordx3": 3,
                     "buffer_load_dwordx4": 4}
MUBUF_DWORD_STORES = {"buffer_store_dword": 1, "buffer_store_dwordx2": 2, "buffer_store_dwordx3": 3,
                      "buffer_store_dwordx4": 4}
SMEM_NULL_SOFFSET = 0xFA
MUBUF_NULL_SOFFSET = 0x80
IMAGE_OPS = {"image_load": "load", "image_sample": "sample", "image_sample_l": "sample", "image_sample_lz": "sample",
             "image_sample_d": "sample",
             "image_sample_b": "sample", "image_gather4_lz": "gather"}
IMAGE_VADDR_LEAD = {"image_sample_b": 1, "image_sample_d": 4}
IMAGE_DIM_2D = 1
IMAGE_DIM_2D_ARRAY = 5
IMAGE_STORE = "image_store"
SCALAR_BRANCHES = {"s_cbranch_scc1": "scc != 1u", "s_cbranch_scc0": "scc != 0u", "s_branch": "1u == 0u",
                   "s_cbranch_execnz": "(exec_lo | exec_hi) == 0u", "s_cbranch_execz": "(exec_lo | exec_hi) != 0u",
                   "s_cbranch_vccnz": "(vcc_lo | vcc_hi) == 0u", "s_cbranch_vccz": "(vcc_lo | vcc_hi) != 0u"}
TAKEN = {"s_cbranch_scc1": "scc == 1u", "s_cbranch_scc0": "scc == 0u", "s_branch": "1u != 0u",
         "s_cbranch_execnz": "(exec_lo | exec_hi) != 0u", "s_cbranch_execz": "(exec_lo | exec_hi) == 0u",
         "s_cbranch_vccnz": "(vcc_lo | vcc_hi) != 0u", "s_cbranch_vccz": "(vcc_lo | vcc_hi) == 0u"}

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
    "v_xor_b32", "v_perm_b32", "v_rcp_iflag_f32", "s_bitset1_b32", "v_cvt_f16_f32", "v_cmp_class_f32", "v_lshl_or_b32",
    "v_med3_i32", "v_med3_u32"}
