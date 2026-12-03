"""AMD GFX10 (RDNA2) instruction decoder for the FSSM code sections of shaders.rpf.
Opcode name tables were generated from LLVM (llvm-mc --disassemble/--assemble, gfx1030 union gfx1010); opcode names are facts, not copied code."""
import struct

S_ENDPGM = 0xBF810000
S_CODE_END = 0xBF9F0000
FORMAT = {
    0x00: "sop2", 0x01: "sop1", 0x02: "sopk", 0x03: "sopc", 0x04: "sopp",
    0x05: "vop2", 0x06: "vop1", 0x07: "vopc", 0x08: "vop3", 0x09: "vop3p",
    0x0A: "exp", 0x0B: "mubuf", 0x0C: "mtbuf", 0x0D: "smem", 0x0E: "ds",
    0x0F: "flat", 0x10: "mimg",
}

OPCODES = {}
def _op(fmt, code, name):
    OPCODES[(fmt, code)] = name

for code, name in {
       0x00: "v_nop", 0x01: "v_mov_b32", 0x02: "v_readfirstlane_b32", 0x03: "v_cvt_i32_f64", 0x04: "v_cvt_f64_i32",
       0x05: "v_cvt_f32_i32", 0x06: "v_cvt_f32_u32", 0x07: "v_cvt_u32_f32", 0x08: "v_cvt_i32_f32",
       0x0A: "v_cvt_f16_f32", 0x0B: "v_cvt_f32_f16", 0x0C: "v_cvt_rpi_i32_f32", 0x0D: "v_cvt_flr_i32_f32",
       0x0E: "v_cvt_off_f32_i4", 0x0F: "v_cvt_f32_f64", 0x10: "v_cvt_f64_f32", 0x11: "v_cvt_f32_ubyte0",
       0x12: "v_cvt_f32_ubyte1", 0x13: "v_cvt_f32_ubyte2", 0x14: "v_cvt_f32_ubyte3", 0x15: "v_cvt_u32_f64",
       0x16: "v_cvt_f64_u32", 0x17: "v_trunc_f64", 0x18: "v_ceil_f64", 0x19: "v_rndne_f64", 0x1A: "v_floor_f64",
       0x20: "v_fract_f32", 0x21: "v_trunc_f32", 0x22: "v_ceil_f32", 0x23: "v_rndne_f32", 0x24: "v_floor_f32",
       0x25: "v_exp_f32", 0x27: "v_log_f32", 0x2A: "v_rcp_f32", 0x2B: "v_rcp_iflag_f32", 0x2E: "v_rsq_f32",
       0x2F: "v_rcp_f64", 0x31: "v_rsq_f64", 0x33: "v_sqrt_f32", 0x34: "v_sqrt_f64", 0x35: "v_sin_f32",
       0x36: "v_cos_f32", 0x37: "v_not_b32", 0x38: "v_bfrev_b32", 0x39: "v_ffbh_u32", 0x3A: "v_ffbl_b32",
       0x3B: "v_ffbh_i32", 0x3C: "v_frexp_exp_i32_f64", 0x3D: "v_frexp_mant_f64", 0x3E: "v_fract_f64",
       0x3F: "v_frexp_exp_i32_f32", 0x40: "v_frexp_mant_f32", 0x42: "v_movreld_b32", 0x43: "v_movrels_b32",
       0x44: "v_movrelsd_b32", 0x48: "v_movrelsd_2_b32", 0x50: "v_cvt_f16_u16", 0x51: "v_cvt_f16_i16",
       0x52: "v_cvt_u16_f16", 0x53: "v_cvt_i16_f16", 0x54: "v_rcp_f16", 0x55: "v_sqrt_f16", 0x56: "v_rsq_f16",
       0x57: "v_log_f16", 0x58: "v_exp_f16", 0x59: "v_frexp_mant_f16", 0x5A: "v_frexp_exp_i16_f16",
       0x5B: "v_floor_f16", 0x5C: "v_ceil_f16", 0x5D: "v_trunc_f16", 0x5E: "v_rndne_f16", 0x5F: "v_fract_f16",
       0x60: "v_sin_f16", 0x61: "v_cos_f16", 0x62: "v_sat_pk_u8_i16", 0x63: "v_cvt_norm_i16_f16",
       0x64: "v_cvt_norm_u16_f16", 0x65: "v_swap_b32", 0x68: "v_swaprel_b32",
    }.items():
    _op("vop1", code, name)

for code, name in {
       0x01: "v_cndmask_b32", 0x02: "v_dot2c_f32_f16", 0x03: "v_add_f32", 0x04: "v_sub_f32", 0x05: "v_subrev_f32",
       0x06: "v_fmac_legacy_f32", 0x07: "v_mul_legacy_f32", 0x08: "v_mul_f32", 0x09: "v_mul_i32_i24",
       0x0A: "v_mul_hi_i32_i24", 0x0B: "v_mul_u32_u24", 0x0C: "v_mul_hi_u32_u24", 0x0D: "v_dot4c_i32_i8",
       0x0F: "v_min_f32", 0x10: "v_max_f32", 0x11: "v_min_i32", 0x12: "v_max_i32", 0x13: "v_min_u32",
       0x14: "v_max_u32", 0x16: "v_lshrrev_b32", 0x18: "v_ashrrev_i32", 0x1A: "v_lshlrev_b32", 0x1B: "v_and_b32",
       0x1C: "v_or_b32", 0x1D: "v_xor_b32", 0x1E: "v_xnor_b32", 0x1F: "v_mac_f32", 0x20: "v_madmk_f32",
       0x21: "v_madak_f32", 0x25: "v_add_nc_u32", 0x26: "v_sub_nc_u32", 0x27: "v_subrev_nc_u32",
       0x28: "v_add_co_ci_u32", 0x29: "v_sub_co_ci_u32", 0x2A: "v_subrev_co_ci_u32", 0x2B: "v_fmac_f32", 0x2C: "v_fmamk_f32",
       0x2D: "v_fmaak_f32", 0x2F: "v_cvt_pkrtz_f16_f32", 0x32: "v_add_f16", 0x33: "v_sub_f16", 0x34: "v_subrev_f16",
       0x35: "v_mul_f16", 0x36: "v_fmac_f16", 0x39: "v_max_f16", 0x3A: "v_min_f16", 0x3B: "v_ldexp_f16",
       0x3C: "v_pk_fmac_f16", 0x3E: "v_cmp_eq_f32",
    }.items():
    _op("vop2", code, name)

for code, name in {
       0x00: "v_cmp_f_f32", 0x01: "v_cmp_lt_f32", 0x02: "v_cmp_eq_f32", 0x03: "v_cmp_le_f32", 0x04: "v_cmp_gt_f32",
       0x05: "v_cmp_lg_f32", 0x06: "v_cmp_ge_f32", 0x07: "v_cmp_o_f32", 0x08: "v_cmp_u_f32", 0x09: "v_cmp_nge_f32",
       0x0A: "v_cmp_nlg_f32", 0x0B: "v_cmp_ngt_f32", 0x0C: "v_cmp_nle_f32", 0x0D: "v_cmp_neq_f32",
       0x0E: "v_cmp_nlt_f32", 0x0F: "v_cmp_tru_f32", 0x10: "v_cmpx_f_f32", 0x11: "v_cmpx_lt_f32",
       0x12: "v_cmpx_eq_f32", 0x13: "v_cmpx_le_f32", 0x14: "v_cmpx_gt_f32", 0x15: "v_cmpx_lg_f32",
       0x16: "v_cmpx_ge_f32", 0x17: "v_cmpx_o_f32", 0x18: "v_cmpx_u_f32", 0x19: "v_cmpx_nge_f32",
       0x1A: "v_cmpx_nlg_f32", 0x1B: "v_cmpx_ngt_f32", 0x1C: "v_cmpx_nle_f32", 0x1D: "v_cmpx_neq_f32",
       0x1E: "v_cmpx_nlt_f32", 0x1F: "v_cmpx_tru_f32", 0x20: "v_cmp_f_f64", 0x21: "v_cmp_lt_f64",
       0x22: "v_cmp_eq_f64", 0x23: "v_cmp_le_f64", 0x24: "v_cmp_gt_f64", 0x25: "v_cmp_lg_f64", 0x26: "v_cmp_ge_f64",
       0x27: "v_cmp_o_f64", 0x28: "v_cmp_u_f64", 0x29: "v_cmp_nge_f64", 0x2A: "v_cmp_nlg_f64", 0x2B: "v_cmp_ngt_f64",
       0x2C: "v_cmp_nle_f64", 0x2D: "v_cmp_neq_f64", 0x2E: "v_cmp_nlt_f64", 0x2F: "v_cmp_tru_f64",
       0x30: "v_cmpx_f_f64", 0x31: "v_cmpx_lt_f64", 0x32: "v_cmpx_eq_f64", 0x33: "v_cmpx_le_f64",
       0x34: "v_cmpx_gt_f64", 0x35: "v_cmpx_lg_f64", 0x36: "v_cmpx_ge_f64", 0x37: "v_cmpx_o_f64",
       0x38: "v_cmpx_u_f64", 0x39: "v_cmpx_nge_f64", 0x3A: "v_cmpx_nlg_f64", 0x3B: "v_cmpx_ngt_f64",
       0x3C: "v_cmpx_nle_f64", 0x3D: "v_cmpx_neq_f64", 0x3E: "v_cmpx_nlt_f64", 0x3F: "v_cmpx_tru_f64",
       0x80: "v_cmp_f_i32", 0x81: "v_cmp_lt_i32", 0x82: "v_cmp_eq_i32", 0x83: "v_cmp_le_i32", 0x84: "v_cmp_gt_i32",
       0x85: "v_cmp_ne_i32", 0x86: "v_cmp_ge_i32", 0x87: "v_cmp_t_i32", 0x88: "v_cmp_class_f32",
       0x89: "v_cmp_lt_i16", 0x8A: "v_cmp_eq_i16", 0x8B: "v_cmp_le_i16", 0x8C: "v_cmp_gt_i16", 0x8D: "v_cmp_ne_i16",
       0x8E: "v_cmp_ge_i16", 0x8F: "v_cmp_class_f16", 0x90: "v_cmpx_f_i32", 0x91: "v_cmpx_lt_i32",
       0x92: "v_cmpx_eq_i32", 0x93: "v_cmpx_le_i32", 0x94: "v_cmpx_gt_i32", 0x95: "v_cmpx_ne_i32",
       0x96: "v_cmpx_ge_i32", 0x97: "v_cmpx_t_i32", 0x98: "v_cmpx_class_f32", 0x99: "v_cmpx_lt_i16",
       0x9A: "v_cmpx_eq_i16", 0x9B: "v_cmpx_le_i16", 0x9C: "v_cmpx_gt_i16", 0x9D: "v_cmpx_ne_i16",
       0x9E: "v_cmpx_ge_i16", 0x9F: "v_cmpx_class_f16", 0xA0: "v_cmp_f_i64", 0xA1: "v_cmp_lt_i64",
       0xA2: "v_cmp_eq_i64", 0xA3: "v_cmp_le_i64", 0xA4: "v_cmp_gt_i64", 0xA5: "v_cmp_ne_i64", 0xA6: "v_cmp_ge_i64",
       0xA7: "v_cmp_t_i64", 0xA8: "v_cmp_class_f64", 0xA9: "v_cmp_lt_u16", 0xAA: "v_cmp_eq_u16",
       0xAB: "v_cmp_le_u16", 0xAC: "v_cmp_gt_u16", 0xAD: "v_cmp_ne_u16", 0xAE: "v_cmp_ge_u16", 0xB0: "v_cmpx_f_i64",
       0xB1: "v_cmpx_lt_i64", 0xB2: "v_cmpx_eq_i64", 0xB3: "v_cmpx_le_i64", 0xB4: "v_cmpx_gt_i64",
       0xB5: "v_cmpx_ne_i64", 0xB6: "v_cmpx_ge_i64", 0xB7: "v_cmpx_t_i64", 0xB8: "v_cmpx_class_f64",
       0xB9: "v_cmpx_lt_u16", 0xBA: "v_cmpx_eq_u16", 0xBB: "v_cmpx_le_u16", 0xBC: "v_cmpx_gt_u16",
       0xBD: "v_cmpx_ne_u16", 0xBE: "v_cmpx_ge_u16", 0xC0: "v_cmp_f_u32", 0xC1: "v_cmp_lt_u32", 0xC2: "v_cmp_eq_u32",
       0xC3: "v_cmp_le_u32", 0xC4: "v_cmp_gt_u32", 0xC5: "v_cmp_ne_u32", 0xC6: "v_cmp_ge_u32", 0xC7: "v_cmp_t_u32",
       0xC8: "v_cmp_f_f16", 0xC9: "v_cmp_lt_f16", 0xCA: "v_cmp_eq_f16", 0xCB: "v_cmp_le_f16", 0xCC: "v_cmp_gt_f16",
       0xCD: "v_cmp_lg_f16", 0xCE: "v_cmp_ge_f16", 0xCF: "v_cmp_o_f16", 0xD0: "v_cmpx_f_u32", 0xD1: "v_cmpx_lt_u32",
       0xD2: "v_cmpx_eq_u32", 0xD3: "v_cmpx_le_u32", 0xD4: "v_cmpx_gt_u32", 0xD5: "v_cmpx_ne_u32",
       0xD6: "v_cmpx_ge_u32", 0xD7: "v_cmpx_t_u32", 0xD8: "v_cmpx_f_f16", 0xD9: "v_cmpx_lt_f16",
       0xDA: "v_cmpx_eq_f16", 0xDB: "v_cmpx_le_f16", 0xDC: "v_cmpx_gt_f16", 0xDD: "v_cmpx_lg_f16",
       0xDE: "v_cmpx_ge_f16", 0xDF: "v_cmpx_o_f16", 0xE0: "v_cmp_f_u64", 0xE1: "v_cmp_lt_u64", 0xE2: "v_cmp_eq_u64",
       0xE3: "v_cmp_le_u64", 0xE4: "v_cmp_gt_u64", 0xE5: "v_cmp_ne_u64", 0xE6: "v_cmp_ge_u64", 0xE7: "v_cmp_t_u64",
       0xE8: "v_cmp_u_f16", 0xE9: "v_cmp_nge_f16", 0xEA: "v_cmp_nlg_f16", 0xEB: "v_cmp_ngt_f16",
       0xEC: "v_cmp_nle_f16", 0xED: "v_cmp_neq_f16", 0xEE: "v_cmp_nlt_f16", 0xEF: "v_cmp_tru_f16",
       0xF0: "v_cmpx_f_u64", 0xF1: "v_cmpx_lt_u64", 0xF2: "v_cmpx_eq_u64", 0xF3: "v_cmpx_le_u64",
       0xF4: "v_cmpx_gt_u64", 0xF5: "v_cmpx_ne_u64", 0xF6: "v_cmpx_ge_u64", 0xF7: "v_cmpx_t_u64",
       0xF8: "v_cmpx_u_f16", 0xF9: "v_cmpx_nge_f16", 0xFA: "v_cmpx_nlg_f16", 0xFB: "v_cmpx_ngt_f16",
       0xFC: "v_cmpx_nle_f16", 0xFD: "v_cmpx_neq_f16", 0xFE: "v_cmpx_nlt_f16", 0xFF: "v_cmpx_tru_f16",
    }.items():
    _op("vopc", code, name)

for code, name in {
       0x742: "v_interp_p1ll_f16", 0x75A: "v_interp_p2_f16", 0x760: "v_readlane_b32", 0x761: "v_writelane_b32", 0x764: "v_bcnt_u32_b32", 0x765: "v_mbcnt_lo_u32_b32", 0x766: "v_mbcnt_hi_u32_b32", 0x778: "v_permlanex16_b32", 0x763: "v_bfm_b32", 0x707: "v_lshrrev_b16", 0x708: "v_ashrrev_i16", 0x714: "v_lshlrev_b16", 0x4E2: "v_cmp_eq_u64", 0x4E5: "v_cmp_ne_u64", 0x400: "v_cmp_f_f32",
       0x401: "v_cmp_lt_f32", 0x402: "v_cmp_eq_f32", 0x403: "v_cmp_le_f32", 0x404: "v_cmp_gt_f32",
       0x405: "v_cmp_lg_f32", 0x406: "v_cmp_ge_f32", 0x407: "v_cmp_o_f32", 0x408: "v_cmp_u_f32",
       0x409: "v_cmp_nge_f32", 0x40A: "v_cmp_nlg_f32", 0x40B: "v_cmp_ngt_f32", 0x40C: "v_cmp_nle_f32",
       0x40D: "v_cmp_neq_f32", 0x40E: "v_cmp_nlt_f32", 0x40F: "v_cmp_tru_f32", 0x410: "v_cmpx_f_f32",
       0x411: "v_cmpx_lt_f32", 0x412: "v_cmpx_eq_f32", 0x413: "v_cmpx_le_f32", 0x414: "v_cmpx_gt_f32",
       0x415: "v_cmpx_lg_f32", 0x416: "v_cmpx_ge_f32", 0x417: "v_cmpx_o_f32", 0x418: "v_cmpx_u_f32",
       0x419: "v_cmpx_nge_f32", 0x41A: "v_cmpx_nlg_f32", 0x41B: "v_cmpx_ngt_f32", 0x41C: "v_cmpx_nle_f32",
       0x41D: "v_cmpx_neq_f32", 0x41E: "v_cmpx_nlt_f32", 0x41F: "v_cmpx_tru_f32", 0x420: "v_cmp_f_f64",
       0x421: "v_cmp_lt_f64", 0x422: "v_cmp_eq_f64", 0x423: "v_cmp_le_f64", 0x424: "v_cmp_gt_f64",
       0x425: "v_cmp_lg_f64", 0x426: "v_cmp_ge_f64", 0x427: "v_cmp_o_f64", 0x428: "v_cmp_u_f64",
       0x429: "v_cmp_nge_f64", 0x42A: "v_cmp_nlg_f64", 0x42B: "v_cmp_ngt_f64", 0x42C: "v_cmp_nle_f64",
       0x42D: "v_cmp_neq_f64", 0x42E: "v_cmp_nlt_f64", 0x42F: "v_cmp_tru_f64", 0x480: "v_cmp_f_i32",
       0x481: "v_cmp_lt_i32", 0x482: "v_cmp_eq_i32", 0x483: "v_cmp_le_i32", 0x484: "v_cmp_gt_i32",
       0x485: "v_cmp_ne_i32", 0x486: "v_cmp_ge_i32", 0x487: "v_cmp_t_i32", 0x488: "v_cmp_class_f32",
       0x48F: "v_cmp_class_f16", 0x4A8: "v_cmp_class_f64", 0x4C0: "v_cmp_f_u32", 0x4C1: "v_cmp_lt_u32",
       0x4C2: "v_cmp_eq_u32", 0x4C3: "v_cmp_le_u32", 0x4C4: "v_cmp_gt_u32", 0x4C5: "v_cmp_ne_u32",
       0x4C6: "v_cmp_ge_u32", 0x4C7: "v_cmp_t_u32", 0x4C8: "v_cmp_f_f16", 0x4C9: "v_cmp_lt_f16",
       0x4CA: "v_cmp_eq_f16", 0x4CB: "v_cmp_le_f16", 0x4CC: "v_cmp_gt_f16", 0x4CD: "v_cmp_lg_f16",
       0x4CE: "v_cmp_ge_f16", 0x4CF: "v_cmp_o_f16", 0x4E8: "v_cmp_u_f16", 0x4E9: "v_cmp_nge_f16",
       0x4EA: "v_cmp_nlg_f16", 0x4EB: "v_cmp_ngt_f16", 0x4EC: "v_cmp_nle_f16", 0x4ED: "v_cmp_neq_f16",
       0x4EE: "v_cmp_nlt_f16", 0x4EF: "v_cmp_tru_f16", 0x501: "v_cndmask_b32", 0x503: "v_add_f32",
       0x504: "v_sub_f32", 0x505: "v_subrev_f32", 0x506: "v_fmac_legacy_f32", 0x507: "v_mul_legacy_f32",
       0x508: "v_mul_f32", 0x509: "v_mul_i32_i24", 0x50A: "v_mul_hi_i32_i24", 0x50B: "v_mul_u32_u24",
       0x50C: "v_mul_hi_u32_u24", 0x50F: "v_min_f32", 0x510: "v_max_f32", 0x511: "v_min_i32", 0x512: "v_max_i32",
       0x513: "v_min_u32", 0x514: "v_max_u32", 0x516: "v_lshrrev_b32", 0x518: "v_ashrrev_i32",
       0x51A: "v_lshlrev_b32", 0x51B: "v_and_b32", 0x51C: "v_or_b32", 0x51D: "v_xor_b32", 0x51E: "v_xnor_b32",
       0x51F: "v_mac_f32", 0x525: "v_add_nc_u32", 0x526: "v_sub_nc_u32", 0x527: "v_subrev_nc_u32",
       0x528: "v_add_co_ci_u32", 0x529: "v_sub_co_ci_u32", 0x52A: "v_subrev_co_ci_u32", 0x52B: "v_fmac_f32",
       0x52F: "v_cvt_pkrtz_f16_f32", 0x532: "v_add_f16", 0x533: "v_sub_f16", 0x534: "v_subrev_f16",
       0x535: "v_mul_f16", 0x536: "v_fmac_f16", 0x539: "v_max_f16", 0x53A: "v_min_f16", 0x53B: "v_ldexp_f16",
       0x540: "v_fma_legacy_f32", 0x541: "v_mad_f32", 0x542: "v_mad_i32_i24", 0x543: "v_mad_u32_u24",
       0x544: "v_cubeid_f32", 0x545: "v_cubesc_f32", 0x546: "v_cubetc_f32", 0x547: "v_cubema_f32",
       0x548: "v_bfe_u32", 0x549: "v_bfe_i32", 0x54A: "v_bfi_b32", 0x54B: "v_fma_f32", 0x54C: "v_fma_f64", 0x54D: "v_lerp_u8",
       0x54E: "v_alignbit_b32", 0x54F: "v_alignbyte_b32", 0x550: "v_mullit_f32", 0x551: "v_min3_f32",
       0x552: "v_min3_i32", 0x553: "v_min3_u32", 0x554: "v_max3_f32", 0x555: "v_max3_i32", 0x556: "v_max3_u32",
       0x557: "v_med3_f32", 0x558: "v_med3_i32", 0x559: "v_med3_u32", 0x55E: "v_cvt_pk_u8_f32",
       0x55F: "v_div_fixup_f32", 0x560: "v_div_fixup_f64", 0x564: "v_add_f64", 0x565: "v_mul_f64",
       0x566: "v_min_f64", 0x567: "v_max_f64", 0x568: "v_ldexp_f64", 0x569: "v_mul_lo_u32", 0x56A: "v_mul_hi_u32",
       0x56C: "v_mul_hi_i32", 0x56D: "v_div_scale_f32", 0x56E: "v_div_scale_f64", 0x56F: "v_div_fmas_f32",
       0x570: "v_div_fmas_f64", 0x574: "v_trig_preop_f64", 0x576: "v_mad_u64_u32", 0x577: "v_mad_i64_i32",
       0x578: "v_xor3_b32", 0x581: "v_mov_b32", 0x583: "v_cvt_i32_f64", 0x585: "v_cvt_f32_i32",
       0x586: "v_cvt_f32_u32", 0x587: "v_cvt_u32_f32", 0x588: "v_cvt_i32_f32", 0x58A: "v_cvt_f16_f32",
       0x58B: "v_cvt_f32_f16", 0x58C: "v_cvt_rpi_i32_f32", 0x58D: "v_cvt_flr_i32_f32", 0x58E: "v_cvt_off_f32_i4",
       0x58F: "v_cvt_f32_f64", 0x590: "v_cvt_f64_f32", 0x591: "v_cvt_f32_ubyte0", 0x592: "v_cvt_f32_ubyte1",
       0x593: "v_cvt_f32_ubyte2", 0x594: "v_cvt_f32_ubyte3", 0x595: "v_cvt_u32_f64", 0x597: "v_trunc_f64",
       0x598: "v_ceil_f64", 0x599: "v_rndne_f64", 0x59A: "v_floor_f64", 0x5A0: "v_fract_f32", 0x5A1: "v_trunc_f32",
       0x5A2: "v_ceil_f32", 0x5A3: "v_rndne_f32", 0x5A4: "v_floor_f32", 0x5A5: "v_exp_f32", 0x5A7: "v_log_f32",
       0x5AA: "v_rcp_f32", 0x5AB: "v_rcp_iflag_f32", 0x5AE: "v_rsq_f32", 0x5AF: "v_rcp_f64", 0x5B1: "v_rsq_f64",
       0x5B3: "v_sqrt_f32", 0x5B4: "v_sqrt_f64", 0x5B5: "v_sin_f32", 0x5B6: "v_cos_f32", 0x5B7: "v_not_b32",
       0x5B8: "v_bfrev_b32", 0x5B9: "v_ffbh_u32", 0x5BA: "v_ffbl_b32", 0x5BB: "v_ffbh_i32",
       0x5BC: "v_frexp_exp_i32_f64", 0x5BD: "v_frexp_mant_f64", 0x5BE: "v_fract_f64", 0x5BF: "v_frexp_exp_i32_f32",
       0x5C0: "v_frexp_mant_f32", 0x5C8: "v_movrelsd_2_b32", 0x5D0: "v_cvt_f16_u16", 0x5D1: "v_cvt_f16_i16",
       0x5D2: "v_cvt_u16_f16", 0x5D3: "v_cvt_i16_f16", 0x5D4: "v_rcp_f16", 0x5D5: "v_sqrt_f16", 0x5D6: "v_rsq_f16",
       0x5D7: "v_log_f16", 0x5D8: "v_exp_f16", 0x5D9: "v_frexp_mant_f16", 0x5DA: "v_frexp_exp_i16_f16",
       0x5DB: "v_floor_f16", 0x5DC: "v_ceil_f16", 0x5DD: "v_trunc_f16", 0x5DE: "v_rndne_f16", 0x5DF: "v_fract_f16",
       0x5E0: "v_sin_f16", 0x5E1: "v_cos_f16", 0x5E2: "v_sat_pk_u8_i16", 0x5E3: "v_cvt_norm_i16_f16",
       0x5E4: "v_cvt_norm_u16_f16", 0x6FF: "v_lshlrev_b64", 0x70F: "v_add_co_u32", 0x710: "v_sub_co_u32",
       0x711: "v_pack_b32_f16", 0x712: "v_cvt_pknorm_i16_f16", 0x713: "v_cvt_pknorm_u16_f16",
       0x719: "v_subrev_co_u32", 0x744: "v_perm_b32", 0x745: "v_xad_u32", 0x746: "v_lshl_add_u32",
       0x747: "v_add_lshl_u32", 0x74B: "v_fma_f16", 0x751: "v_min3_f16", 0x754: "v_max3_f16", 0x757: "v_med3_f16",
       0x75F: "v_div_fixup_f16", 0x762: "v_ldexp_f32", 0x765: "v_mbcnt_lo_u32_b32", 0x766: "v_mbcnt_hi_u32_b32",
       0x768: "v_cvt_pknorm_i16_f32", 0x769: "v_cvt_pknorm_u16_f32", 0x76B: "v_cvt_pk_i16_i32", 0x76D: "v_add3_u32",
       0x76F: "v_lshl_or_b32", 0x771: "v_and_or_b32", 0x772: "v_or3_b32",
    }.items():
    _op("vop3", code, name)

for code, name in {
       0x00: "v_pk_mad_i16", 0x01: "v_pk_mul_lo_u16", 0x09: "v_pk_mad_u16", 0x0E: "v_pk_fma_f16",
       0x0F: "v_pk_add_f16", 0x10: "v_pk_mul_f16", 0x11: "v_pk_min_f16", 0x12: "v_pk_max_f16",
       0x13: "v_dot2_f32_f16", 0x14: "v_dot2_i32_i16", 0x15: "v_dot2_u32_u16", 0x16: "v_dot4_i32_i8",
       0x17: "v_dot4_u32_u8", 0x18: "v_dot8_i32_i4", 0x19: "v_dot8_u32_u4", 0x20: "v_fma_mix_f32",
       0x21: "v_fma_mixlo_f16", 0x22: "v_fma_mixhi_f16",
    }.items():
    _op("vop3p", code, name)

for code, name in {
    0x00: "s_add_u32", 0x01: "s_sub_u32", 0x02: "s_add_i32", 0x03: "s_sub_i32", 0x04: "s_addc_u32",
    0x05: "s_subb_u32", 0x06: "s_min_i32", 0x07: "s_min_u32", 0x08: "s_max_i32", 0x09: "s_max_u32",
    0x0A: "s_cselect_b32", 0x0B: "s_cselect_b64", 0x0E: "s_and_b32", 0x0F: "s_and_b64", 0x10: "s_or_b32",
    0x11: "s_or_b64", 0x12: "s_xor_b32", 0x13: "s_xor_b64", 0x14: "s_andn2_b32", 0x15: "s_andn2_b64",
    0x16: "s_orn2_b32", 0x17: "s_orn2_b64", 0x18: "s_nand_b32", 0x19: "s_nand_b64", 0x1A: "s_nor_b32",
    0x1B: "s_nor_b64", 0x1C: "s_xnor_b32", 0x1D: "s_xnor_b64", 0x1E: "s_lshl_b32", 0x1F: "s_lshl_b64",
    0x20: "s_lshr_b32", 0x21: "s_lshr_b64", 0x22: "s_ashr_i32", 0x23: "s_ashr_i64", 0x24: "s_bfm_b32",
    0x25: "s_bfm_b64", 0x26: "s_mul_i32", 0x27: "s_bfe_u32", 0x28: "s_bfe_i32", 0x2E: "s_lshl1_add_u32",
    0x2F: "s_lshl2_add_u32", 0x30: "s_lshl3_add_u32", 0x31: "s_lshl4_add_u32", 0x32: "s_pack_ll_b32_b16",
    0x33: "s_pack_lh_b32_b16", 0x34: "s_pack_hh_b32_b16", 0x35: "s_mul_hi_u32", 0x36: "s_mul_hi_i32",
    0x7D: "s_brev_b32",}.items():
    _op("sop2", code, name)

for code, name in {
    0x00: "s_movk_i32", 0x03: "s_cmpk_eq_i32", 0x04: "s_cmpk_lg_i32", 0x05: "s_cmpk_gt_i32", 0x06: "s_cmpk_ge_i32",
    0x07: "s_cmpk_lt_i32", 0x08: "s_cmpk_le_i32", 0x09: "s_cmpk_eq_u32", 0x0A: "s_cmpk_lg_u32",
    0x0B: "s_cmpk_gt_u32", 0x0C: "s_cmpk_ge_u32", 0x0D: "s_cmpk_lt_u32", 0x0E: "s_cmpk_le_u32", 0x0F: "s_addk_i32",
    0x10: "s_mulk_i32", 0x17: "s_waitcnt_vscnt", 0x12: "s_getreg_b32", 0x13: "s_setreg_b32", 0x15: "s_setreg_imm32_b32", 0x16: "s_call_b64",
    0x1B: "s_subvector_loop_begin", 0x1C: "s_subvector_loop_end",}.items():
    _op("sopk", code, name)

for code, name in {
    0x00: "s_cmp_eq_i32", 0x01: "s_cmp_lg_i32", 0x02: "s_cmp_gt_i32", 0x03: "s_cmp_ge_i32", 0x04: "s_cmp_lt_i32",
    0x05: "s_cmp_le_i32", 0x06: "s_cmp_eq_u32", 0x07: "s_cmp_lg_u32", 0x08: "s_cmp_gt_u32", 0x09: "s_cmp_ge_u32",
    0x0A: "s_cmp_lt_u32", 0x0B: "s_cmp_le_u32", 0x12: "s_cmp_eq_u64", 0x13: "s_cmp_lg_u64",}.items():
    _op("sopc", code, name)

for code, name in {
    0x80: "s_nop", 0x81: "s_endpgm", 0x82: "s_branch", 0x83: "s_wakeup", 0x84: "s_cbranch_scc0",
    0x85: "s_cbranch_scc1", 0x86: "s_cbranch_vccz", 0x87: "s_cbranch_vccnz", 0x88: "s_cbranch_execz",
    0x89: "s_cbranch_execnz", 0x8A: "s_barrier", 0x8C: "s_waitcnt", 0x8D: "s_sethalt", 0x8E: "s_sleep",
    0x8F: "s_setprio", 0x90: "s_sendmsg", 0x92: "s_trap", 0x93: "s_icache_inv", 0x94: "s_incperflevel",
    0x95: "s_decperflevel", 0x96: "s_ttracedata", 0x9B: "s_endpgm_saved", 0x9F: "s_code_end",
    0xA0: "s_inst_prefetch", 0xA1: "s_clause", 0xA5: "s_denorm_mode",}.items():
    _op("sopp", code, name)

SOP1_OPS = {
       0x03: "s_mov_b32", 0x04: "s_mov_b64", 0x07: "s_not_b32", 0x08: "s_not_b64", 0x09: "s_wqm_b32",
       0x0A: "s_wqm_b64", 0x0B: "s_brev_b32", 0x0C: "s_brev_b64", 0x0E: "s_bcnt0_i32_b64", 0x10: "s_bcnt1_i32_b64",
       0x0F: "s_bcnt1_i32_b32", 0x0D: "s_bcnt0_i32_b32", 0x10: "s_bcnt1_i32_b64", 0x11: "s_ff0_i32_b32", 0x13: "s_ff1_i32_b32", 0x14: "s_ff1_i32_b64", 0x15: "s_flbit_i32_b32", 0x16: "s_flbit_i32_b64",
       0x19: "s_sext_i32_i8", 0x1A: "s_sext_i32_i16", 0x1B: "s_bitset0_b32", 0x1D: "s_bitset1_b32",
       0x1F: "s_getpc_b64", 0x20: "s_setpc_b64", 0x21: "s_swappc_b64", 0x22: "s_rfe_b64",
       0x24: "s_and_saveexec_b64", 0x25: "s_or_saveexec_b64", 0x26: "s_xor_saveexec_b64",
       0x27: "s_andn2_saveexec_b64", 0x28: "s_orn2_saveexec_b64", 0x29: "s_nand_saveexec_b64",
       0x2A: "s_nor_saveexec_b64", 0x2B: "s_xnor_saveexec_b64", 0x2C: "s_quadmask_b32", 0x2D: "s_quadmask_b64",
       0x2E: "s_movrels_b32", 0x2F: "s_movrels_b64", 0x30: "s_movreld_b32", 0x31: "s_movreld_b64",
       0x34: "s_abs_i32", 0x3A: "s_andn2_wrexec_b64", 0x3C: "s_and_saveexec_b32", 0x3D: "s_or_saveexec_b32",
       0x3E: "s_xor_saveexec_b32", 0x3F: "s_andn2_saveexec_b32", 0x40: "s_orn2_saveexec_b32",
       0x41: "s_nand_saveexec_b32", 0x42: "s_nor_saveexec_b32", 0x43: "s_xnor_saveexec_b32",
       0x47: "s_andn2_wrexec_b32",}
for code, name in SOP1_OPS.items():
    _op("sop1", code, name)


def format_of(w):
    b3 = w >> 24
    if 0xD4 <= b3 <= 0xD7:
        return "vop3"
    if b3 in (0xCC, 0xCD):
        return "vop3p"
    if 0xD8 <= b3 <= 0xDB:
        return "ds"
    if 0xDC <= b3 <= 0xDF:
        return "flat"
    if 0xE0 <= b3 <= 0xE7:
        return "mubuf"
    if 0xE8 <= b3 <= 0xEF:
        return "mtbuf"
    if 0xF0 <= b3 <= 0xF3:
        return "mimg"
    if 0xF4 <= b3 <= 0xF7:
        return "smem"
    if 0xF8 <= b3 <= 0xFB:
        return "exp"
    if 0x80 <= b3 <= 0x9F:
        return "sop2"
    if 0xB0 <= b3 <= 0xBD or (b3 == 0xBE and not w & 0x800000):
        return "sopk"

    if 0xC8 <= b3 <= 0xCB:
        return "vintrp"
    if b3 == 0xBE:
        return "sop1"
    if b3 == 0xBF:
        return "sopp" if ((w >> 23) & 1) else "sopc"
    if b3 == 0x7E or b3 == 0x7F:
        return "vop1"
    if b3 == 0x7C or b3 == 0x7D:
        return "vopc"
    return "vop2"


LONG_FORMATS = {"vop3", "vop3p", "exp", "mubuf", "mtbuf", "smem", "ds", "flat", "mimg"}
VOP3_INTRP = {0x742, 0x75A}

def MIMG_NSA(w):
    return (w >> 1) & 3


VINTRP_OPS = {0: "v_interp_p1_f32", 1: "v_interp_p2_f32", 2: "v_interp_mov_f32"}

SMEM_OPS = {0: "s_load_dword", 1: "s_load_dwordx2", 2: "s_load_dwordx4", 3: "s_load_dwordx8",
            4: "s_load_dwordx16", 5: "s_load_dwordx16_hi", 8: "s_buffer_load_dword", 9: "s_buffer_load_dwordx2",
            10: "s_buffer_load_dwordx4", 11: "s_buffer_load_dwordx8", 12: "s_buffer_load_dwordx16",
            16: "s_dcache_inv", 17: "s_dcache_wb", 18: "s_dcache_inv_vol", 32: "s_store_dword",
            33: "s_store_dwordx2", 34: "s_store_dwordx4", 48: "s_buffer_store_dword",
            49: "s_buffer_store_dwordx2", 50: "s_buffer_store_dwordx4", 64: "s_atomic_add",
            65: "s_atomic_sub", 66: "s_atomic_smin", 96: "s_atomic_swap", 192: "s_dcache_inv2"}
MUBUF_OPS = {
            0x00: "buffer_load_format_x", 0x01: "buffer_load_format_xy", 0x02: "buffer_load_format_xyz", 0x03: "buffer_load_format_xyzw",
            0x04: "buffer_store_format_x", 0x05: "buffer_store_format_xy", 0x06: "buffer_store_format_xyz", 0x07: "buffer_store_format_xyzw",
            0x08: "buffer_load_ubyte", 0x09: "buffer_load_sbyte", 0x0A: "buffer_load_ushort", 0x0B: "buffer_load_sshort", 0x0C: "buffer_load_dword",
            0x0D: "buffer_load_dwordx2", 0x0E: "buffer_load_dwordx4", 0x0F: "buffer_load_dwordx3", 0x18: "buffer_store_byte",
            0x19: "buffer_store_byte_d16_hi", 0x1A: "buffer_store_short", 0x1B: "buffer_store_short_d16_hi", 0x1C: "buffer_store_dword",
            0x1D: "buffer_store_dwordx2", 0x1E: "buffer_store_dwordx4", 0x1F: "buffer_store_dwordx3", 0x20: "buffer_load_ubyte_d16",
            0x21: "buffer_load_ubyte_d16_hi", 0x22: "buffer_load_sbyte_d16", 0x23: "buffer_load_sbyte_d16_hi", 0x24: "buffer_load_short_d16",
            0x25: "buffer_load_short_d16_hi", 0x26: "buffer_load_format_d16_hi_x", 0x27: "buffer_store_format_d16_hi_x", 0x30: "buffer_atomic_swap",
            0x31: "buffer_atomic_cmpswap", 0x32: "buffer_atomic_add", 0x33: "buffer_atomic_sub", 0x34: "buffer_atomic_csub",
            0x35: "buffer_atomic_smin", 0x36: "buffer_atomic_umin", 0x37: "buffer_atomic_smax", 0x38: "buffer_atomic_umax",
            0x39: "buffer_atomic_and", 0x3A: "buffer_atomic_or", 0x3B: "buffer_atomic_xor", 0x3C: "buffer_atomic_inc", 0x3D: "buffer_atomic_dec",
            0x3E: "buffer_atomic_fcmpswap", 0x3F: "buffer_atomic_fmin", 0x40: "buffer_atomic_fmax", 0x80: "buffer_load_format_d16_x",
            0x82: "buffer_load_format_d16_xyz", 0x83: "buffer_load_format_d16_xyzw", 0x84: "buffer_store_format_d16_x",
            0x86: "buffer_store_format_d16_xyz", 0x87: "buffer_store_format_d16_xyzw",}
DS_OPS = {
            0x00: "ds_add_u32", 0x03: "ds_inc_u32", 0x04: "ds_dec_u32", 0x07: "ds_min_u32", 0x08: "ds_max_u32", 0x0A: "ds_or_b32",
            0x0D: "ds_write_b32", 0x0E: "ds_write2_b32", 0x0F: "ds_write2st64_b32", 0x1F: "ds_write_b16", 0x20: "ds_add_rtn_u32",
            0x35: "ds_swizzle_b32", 0x36: "ds_read_b32", 0x37: "ds_read2_b32", 0x38: "ds_read2st64_b32", 0x39: "ds_read_i8", 0x3A: "ds_read_u8",
            0x3B: "ds_read_i16", 0x3C: "ds_read_u16", 0x4D: "ds_write_b64", 0x4E: "ds_write2_b64", 0x4F: "ds_write2st64_b64", 0x76: "ds_read_b64",
            0x77: "ds_read2_b64", 0x78: "ds_read2st64_b64", 0xA1: "ds_write_b16_d16_hi", 0xA7: "ds_read_u16_d16_hi", 0xB3: "ds_bpermute_b32",}
FLAT_OPS = {
            0x08: "flat_load_ubyte", 0x09: "flat_load_sbyte", 0x0A: "flat_load_ushort", 0x0B: "flat_load_sshort", 0x0C: "flat_load_dword",
            0x0D: "flat_load_dwordx2", 0x0E: "flat_load_dwordx4", 0x0F: "flat_load_dwordx3", 0x1C: "flat_store_dword", 0x1D: "flat_store_dwordx2",
            0x1E: "flat_store_dwordx4", 0x1F: "flat_store_dwordx3",}
MTBUF_OPS = {
            0x00: "tbuffer_load_format_x", 0x01: "tbuffer_load_format_xy", 0x02: "tbuffer_load_format_xyz", 0x03: "tbuffer_load_format_xyzw",
            0x04: "tbuffer_store_format_x", 0x05: "tbuffer_store_format_xy", 0x06: "tbuffer_store_format_xyz", 0x07: "tbuffer_store_format_xyzw",
            0x08: "tbuffer_load_format_d16_x", 0x09: "tbuffer_load_format_d16_xy", 0x0A: "tbuffer_load_format_d16_xyz",
            0x0B: "tbuffer_load_format_d16_xyzw", 0x0C: "tbuffer_store_format_d16_x", 0x0D: "tbuffer_store_format_d16_xy",
            0x0E: "tbuffer_store_format_d16_xyz", 0x0F: "tbuffer_store_format_d16_xyzw",}
MTBUF_FORMATS = dict(enumerate((
            "8_UNORM 8_SNORM 8_USCALED 8_SSCALED 8_UINT 8_SINT 16_UNORM 16_SNORM 16_USCALED 16_SSCALED 16_UINT 16_SINT 16_FLOAT "
            "8_8_UNORM 8_8_SNORM 8_8_USCALED 8_8_SSCALED 8_8_UINT 8_8_SINT 32_UINT 32_SINT 32_FLOAT 16_16_UNORM 16_16_SNORM "
            "16_16_USCALED 16_16_SSCALED 16_16_UINT 16_16_SINT 16_16_FLOAT 10_11_11_UNORM 10_11_11_SNORM 10_11_11_USCALED "
            "10_11_11_SSCALED 10_11_11_UINT 10_11_11_SINT 10_11_11_FLOAT 11_11_10_UNORM 11_11_10_SNORM 11_11_10_USCALED "
            "11_11_10_SSCALED 11_11_10_UINT 11_11_10_SINT 11_11_10_FLOAT 10_10_10_2_UNORM 10_10_10_2_SNORM 10_10_10_2_USCALED "
            "10_10_10_2_SSCALED 10_10_10_2_UINT 10_10_10_2_SINT 2_10_10_10_UNORM 2_10_10_10_SNORM 2_10_10_10_USCALED "
            "2_10_10_10_SSCALED 2_10_10_10_UINT 2_10_10_10_SINT 8_8_8_8_UNORM 8_8_8_8_SNORM 8_8_8_8_USCALED 8_8_8_8_SSCALED "
            "8_8_8_8_UINT 8_8_8_8_SINT 32_32_UINT 32_32_SINT 32_32_FLOAT 16_16_16_16_UNORM 16_16_16_16_SNORM 16_16_16_16_USCALED "
            "16_16_16_16_SSCALED 16_16_16_16_UINT 16_16_16_16_SINT 16_16_16_16_FLOAT 32_32_32_UINT 32_32_32_SINT 32_32_32_FLOAT "
            "32_32_32_32_UINT 32_32_32_32_SINT 32_32_32_32_FLOAT").split(), 1))
MTBUF_NUM_FMTS = ("UNORM", "SNORM", "USCALED", "SSCALED", "UINT", "SINT", "FLOAT")
MTBUF_LAYOUTS = {(8,), (16,), (32,), (8, 8), (16, 16), (32, 32), (10, 10, 10, 2), (2, 10, 10, 10),
                 (8, 8, 8, 8), (16, 16, 16, 16), (32, 32, 32, 32)}


def mtbuf_spec(fmt):
    """Name, channel widths from the lowest bits, and number format of an MTBUF data format id."""
    name = MTBUF_FORMATS.get(fmt)
    if name is None:
        return None, None, None
    parts = name.split("_")
    return name, tuple(int(x) for x in reversed(parts[:-1])), parts[-1]


def mtbuf_supported(name, widths, numfmt):
    return widths in MTBUF_LAYOUTS and numfmt in MTBUF_NUM_FMTS


BUFFER_STRIDE_MASK = 0x3FFF


def buffer_addr(base, stride, vaddr, soffset, offset, idxen, offen, vaddr_hi=0):
    off = soffset + offset
    if idxen:
        off += vaddr * (stride & BUFFER_STRIDE_MASK)
    if offen:
        off += vaddr_hi if idxen else vaddr
    return base + off


def buffer_addr_expr(base, stride, vaddr, soffset, offset, idxen, offen, vaddr_hi="0u"):
    terms = [base, soffset, "0x%Xu" % (offset & 0xFFFFFFFF)]
    if idxen:
        terms.append("((%s) * (%s))" % (stride, vaddr))
    if offen:
        terms.append(vaddr_hi if idxen else vaddr)
    return "(" + " + ".join(terms) + ")"


MIMG_OPS = {
            0x00: "image_load", 0x01: "image_load_mip", 0x02: "image_load_pck", 0x03: "image_load_pck_sgn", 0x04: "image_load_mip_pck",
            0x05: "image_load_mip_pck_sgn", 0x08: "image_store", 0x09: "image_store_mip", 0x0A: "image_store_pck", 0x0B: "image_store_mip_pck",
            0x0E: "image_get_resinfo", 0x0F: "image_atomic_swap", 0x10: "image_atomic_cmpswap", 0x11: "image_atomic_add", 0x12: "image_atomic_sub",
            0x14: "image_atomic_smin", 0x15: "image_atomic_umin", 0x16: "image_atomic_smax", 0x17: "image_atomic_umax", 0x18: "image_atomic_and",
            0x19: "image_atomic_or", 0x1A: "image_atomic_xor", 0x1B: "image_atomic_inc", 0x1C: "image_atomic_dec", 0x1D: "image_atomic_fcmpswap",
            0x1E: "image_atomic_fmin", 0x1F: "image_atomic_fmax", 0x20: "image_sample", 0x21: "image_sample_cl", 0x22: "image_sample_d",
            0x23: "image_sample_d_cl", 0x24: "image_sample_l", 0x25: "image_sample_b", 0x26: "image_sample_b_cl", 0x27: "image_sample_lz",
            0x28: "image_sample_c", 0x29: "image_sample_c_cl", 0x2A: "image_sample_c_d", 0x2B: "image_sample_c_d_cl", 0x2C: "image_sample_c_l",
            0x2D: "image_sample_c_b", 0x2E: "image_sample_c_b_cl", 0x2F: "image_sample_c_lz", 0x30: "image_sample_o", 0x31: "image_sample_cl_o",
            0x32: "image_sample_d_o", 0x33: "image_sample_d_cl_o", 0x34: "image_sample_l_o", 0x35: "image_sample_b_o", 0x36: "image_sample_b_cl_o",
            0x37: "image_sample_lz_o", 0x38: "image_sample_c_o", 0x39: "image_sample_c_cl_o", 0x3A: "image_sample_c_d_o",
            0x3B: "image_sample_c_d_cl_o", 0x3C: "image_sample_c_l_o", 0x3D: "image_sample_c_b_o", 0x3E: "image_sample_c_b_cl_o",
            0x3F: "image_sample_c_lz_o", 0x40: "image_gather4", 0x47: "image_gather4_lz", 0x50: "image_gather4_o", 0x57: "image_gather4_lz_o",
            0x60: "image_get_lod", 0x66: "image_bvh_intersect_ray",}

class Decoded(object):
    __slots__ = ("offset", "size", "format", "opcode", "name", "words", "fields")

    def __init__(self, offset, fmt, opcode, name, words, fields):
        self.offset = offset
        self.size = len(words) * 4
        self.format = fmt
        self.opcode = opcode
        self.name = name
        self.words = words
        self.fields = fields


VOP2_ALWAYS_LITERAL = {32, 33, 44, 45}
def vop_modifier(w, fmt):
    if fmt not in ("vop1", "vop2", "vopc") or (w >> 8) & 1:
        return None
    b0 = w & 0xFF
    if b0 == 0xF9:
        return "sdwa"
    if b0 == 0xFA:
        return "dpp16"
    if b0 == 0xE9:
        return "dpp8"
    return None
    b0 = w & 0xFF
    bit8 = (w >> 8) & 1
    bit9 = (w >> 9) & 1
    if b0 == 0xF9 and not bit9:
        return "sdwa"
    if b0 in (0xFA, 0xFB) and not bit8 and not bit9:
        return "dpp16"
    if b0 == 0xE9 and bit9:
        return "dpp8"
    return None


def size_of(w, w1):
    fmt = format_of(w)
    if fmt in ("vop3", "vop3p"):
        lit = (w1 & 0x1FF) == 0xFF or ((w1 >> 9) & 0x1FF) == 0xFF or ((w1 >> 18) & 0x1FF) == 0xFF
        return 12 if lit else 8
    if fmt == "mimg":
        return 8 + 4 * MIMG_NSA(w)
    if fmt in LONG_FORMATS:
        return 8
    if fmt == "sop2":
        if (w & 0xFF) == 0xFF or ((w >> 8) & 0xFF) == 0xFF:
            name = OPCODES.get(("sop2", (w >> 23) & 0x3F))
            return 12 if name and name.endswith("_b64") else 8
        return 4
    if fmt == "sopc":
        return 8 if (w & 0xFF) == 0xFF or ((w >> 8) & 0xFF) == 0xFF else 4
    if fmt == "sopk":
        return 8 if (w >> 24) == 0xBA and (w >> 23) & 1 else 4
    if fmt == "sop1":
        if (w & 0xFF) == 0xFF:
            return 12 if OPCODES.get(("sop1", (w >> 8) & 0xFF)) in SOP1_64_LITERAL else 8
        return 4
    if fmt == "sopp":
        return 4
    if fmt in ("vop1", "vop2", "vopc"):
        if vop_modifier(w, fmt):
            return 8
        if (w & 0xFF) == 0xFF and not (w >> 8) & 1:
            return 8
        if fmt == "vop2" and (w >> 25) in VOP2_ALWAYS_LITERAL:
            return 8
        return 4
    return 4


F32_CONST = {
    240: 0.5, 241: -0.5, 242: 1.0, 243: -1.0, 244: 2.0, 245: -2.0, 246: 4.0,
    247: -4.0, 248: 0.15915494309189535,
}

F64_CONST = {
    240: (0x00000000, 0x3FE00000), 241: (0x00000000, 0xBFE00000), 242: (0x00000000, 0x3FF00000),
    243: (0x00000000, 0xBFF00000), 244: (0x00000000, 0x40000000), 245: (0x00000000, 0xC0000000),
    246: (0x00000000, 0x40100000), 247: (0x00000000, 0xC0100000), 248: (0x6DC9C882, 0x3FC45F30),
}
SPECIAL = {106: "vcc_lo", 107: "vcc_hi", 124: "m0", 126: "exec_lo", 127: "exec_hi",
           251: "src_vccz", 252: "src_execz", 253: "src_scc", 239: "src_pops_exiting_wave_id",
           254: "src_lds_direct"}


def inline_const(code):
    return F32_CONST.get(code)


def int_const(code):
    if 128 <= code <= 192:
        return code - 128
    if 193 <= code <= 208:
        return -(code - 192)
    return None


class Operand(object):
    __slots__ = ("kind", "value", "literal")

    def __init__(self, kind, value, literal=None):
        self.kind = kind
        self.value = value
        self.literal = literal


def src8(raw, vgpr_flag, literal):
    if vgpr_flag:
        return Operand("vgpr", raw)
    if raw <= 105 or 108 <= raw <= 123:
        return Operand("sgpr", raw)
    if raw == 255:
        return Operand("literal", literal)
    if raw in SPECIAL:
        return Operand(SPECIAL[raw], raw)
    if raw in F32_CONST:
        return Operand("fconst", F32_CONST[raw])
    if int_const(raw) is not None:
        return Operand("iconst", int_const(raw))
    return Operand("unknown", raw)


def src9(raw, literal):
    if raw >= 256:
        return Operand("vgpr", raw - 256)
    return src8(raw, False, literal)


SOP1_64_LITERAL = {"s_mov_b64", "s_swappc_b64", "s_getpc_b64", "s_setpc_b64"}


def decode_at(words, pos):
    w = words[pos]
    w1 = words[pos + 1] if pos + 1 < len(words) else 0
    w2 = words[pos + 2] if pos + 2 < len(words) else 0
    n = size_of(w, w1) // 4
    chunk = words[pos:pos + n]
    fmt = format_of(w)
    fields = {}
    name = None
    opcode = None
    modifier = vop_modifier(w, fmt)
    if modifier == "sdwa":
        bits19, bits20, bits21 = (w1 >> 19) & 1, (w1 >> 20) & 1, (w1 >> 21) & 1
        bits27, bits28, bits29 = (w1 >> 27) & 1, (w1 >> 28) & 1, (w1 >> 29) & 1
        if fmt == "vop1":
            fields = {"modifier": "sdwa", "op": (w >> 9) & 0xFF, "vdst": (w >> 17) & 0xFF,
                      "src0": Operand("vgpr", w1 & 0xFF), "dst_sel": (w1 >> 8) & 7,
                      "dst_unused": (w1 >> 11) & 3, "src0_sel": (w1 >> 16) & 7,
                      "src0_sext": bits19, "src0_neg": bits20, "src0_abs": bits21, "words": list(chunk)}
        elif fmt == "vopc":
            fields = {"modifier": "sdwa", "op": ((w >> 17) & 0x7F) | (0x80 if (w >> 24) & 1 else 0),
                      "sdst": (w1 >> 8) & 0x7F,
                      "src0": Operand("sgpr" if (w1 >> 23) & 1 else "vgpr", w1 & 0xFF),
                      "src1": Operand("sgpr" if (w1 >> 31) & 1 else "vgpr", (w >> 9) & 0xFF),
                      "src0_sel": (w1 >> 16) & 7, "src1_sel": (w1 >> 24) & 7,
                      "src0_sext": bits19, "src0_neg": bits20, "src0_abs": bits21,
                      "src1_sext": bits27, "src1_neg": bits28, "src1_abs": bits29, "words": list(chunk)}
        else:
            fields = {"modifier": "sdwa", "op": w >> 25, "vdst": (w >> 17) & 0xFF,
                      "src1": Operand("vgpr", (w >> 9) & 0xFF), "src0": Operand("vgpr", w1 & 0xFF),
                      "dst_sel": (w1 >> 8) & 7, "dst_unused": (w1 >> 11) & 3,
                      "src0_sel": (w1 >> 16) & 7, "src1_sel": (w1 >> 24) & 7,
                      "src0_sext": bits19, "src0_neg": bits20, "src0_abs": bits21,
                      "src1_sext": bits27, "src1_neg": bits28, "src1_abs": bits29, "words": list(chunk)}
        return Decoded(pos * 4, fmt, fields["op"], OPCODES.get((fmt, fields["op"])), list(chunk), fields)
    if modifier:
        fields = {"modifier": modifier, "op": ((w >> 25) if fmt == "vop2" else (w >> 9) & 0xFF), "words": list(chunk)}
        return Decoded(pos * 4, fmt, fields["op"], None, list(chunk), fields)
    if fmt == "sop2":
        opcode = (w >> 23) & 0x3F
        fields = {"op": opcode, "sdst": (w >> 16) & 0x7F, "ssrc0": w & 0xFF, "op_byte3": w >> 24,
                  "ssrc1": (w >> 8) & 0xFF, "literal": w1 if n >= 2 else None,
                  "literal_hi": w2 if n == 3 else None}
        name = OPCODES.get((fmt, opcode))
    elif fmt == "sop1":
        opcode = (w >> 8) & 0xFF
        fields = {"op": opcode, "sdst": (w >> 16) & 0x7F, "ssrc0": w & 0xFF,
                  "literal": w1 if n >= 2 else None,
                  "literal_hi": w2 if n == 3 else None}
        name = OPCODES.get((fmt, opcode))
    elif fmt == "sopk":
        base = (w >> 24) - 0xB0
        opcode = (base << 1) | ((w >> 23) & 1)
        fields = {"op": opcode, "simm16": w & 0xFFFF, "simm16_signed": struct.unpack("<h", struct.pack("<H", w & 0xFFFF))[0],
                  "literal": w1 if n == 2 else None}
        fields["sdst"] = (w >> 16) & 0x7F
        name = OPCODES.get((fmt, opcode))
    elif fmt == "sopc":
        opcode = (w >> 16) & 0xFF
        fields = {"op": opcode, "ssrc0": w & 0xFF, "ssrc1": (w >> 8) & 0xFF,
                  "literal": w1 if n == 2 else None}
        name = OPCODES.get((fmt, opcode))
    elif fmt == "sopp":
        opcode = (w >> 16) & 0xFF
        fields = {"op": opcode, "simm16": w & 0xFFFF, "simm16_signed": struct.unpack("<h", struct.pack("<H", w & 0xFFFF))[0]}
        name = OPCODES.get((fmt, opcode))
    elif fmt == "vop2":
        opcode = w >> 25
        fields = {"op": opcode, "vdst": (w >> 17) & 0xFF, "src0": Operand("literal", w1) if (w & 0xFF) == 0xFF and not (w >> 8) & 1 else src8(w & 0xFF, bool((w >> 8) & 1), w1 if n == 2 else None),
                  "src1": Operand("vgpr", (w >> 9) & 0xFF), "literal": w1 if n == 2 else None}
        name = OPCODES.get((fmt, opcode))
    elif fmt == "vop1":
        opcode = (w >> 9) & 0xFF
        fields = {"op": opcode, "vdst": (w >> 17) & 0xFF, "src0": src8(w & 0xFF, bool((w >> 8) & 1), w1 if n == 2 else None)}
        if opcode == 0x02:
            fields = {"op": opcode, "sdst": (w >> 17) & 0xFF, "src0": Operand("vgpr", w & 0xFF)}
        name = OPCODES.get((fmt, opcode))
    elif fmt == "vopc":
        opcode = ((w >> 17) & 0x7F) | (0x80 if (w >> 24) & 1 else 0)
        fields = {"op": opcode, "src0": src8(w & 0xFF, bool((w >> 8) & 1), w1 if n == 2 else None),
                  "src1": Operand("vgpr", (w >> 9) & 0xFF)}
        name = OPCODES.get((fmt, opcode))
    elif fmt in ("vop3", "vop3p"):
        opcode = ((w >> 16) & 0xFF) | (((w >> 24) & 0x7) << 8)
        if fmt == "vop3p":
            opcode = (w >> 16) & 0xFF
        fields = {"op": opcode, "vdst": w & 0xFF, "clamp": bool((w >> 15) & 1), "omod": (w1 >> 27) & 3,
                  "neg": ((w1 >> 29) & 1, (w1 >> 30) & 1, (w1 >> 31) & 1),
                  "abs": ((w >> 8) & 1, (w >> 9) & 1, (w >> 10) & 1),
                  "op_sel": ((w >> 11) & 1, (w >> 12) & 1, (w >> 13) & 1, (w >> 14) & 1),
                  "src0": src9(w1 & 0x1FF, w2 if n == 3 else None),
                  "src1": src9((w1 >> 9) & 0x1FF, w2 if n == 3 else None),
                  "src2": src9((w1 >> 18) & 0x1FF, w2 if n == 3 else None)}
        if fmt == "vop3p":
            fields["hi"] = (bool((w1 >> 27) & 1), bool((w1 >> 28) & 1), bool((w >> 14) & 1))
            fields["omod"] = 0
        if fmt == "vop3" and opcode in VOP3_INTRP:
            field = w1 & 0xFF
            fields["attr"] = field & 0x3F
            fields["attrchan"] = (field >> 6) & 3
            fields["high"] = bool((w1 >> 8) & 1)
            del fields["src0"]
        name = OPCODES.get((fmt, opcode))
    elif fmt == "exp":
        fields = {"target": (w >> 4) & 0x3F, "en": tuple(bool((w >> k) & 1) for k in range(4)),
                  "done": bool((w >> 11) & 1), "compr": bool((w >> 10) & 1), "vm": bool((w >> 12) & 1),
                  "src": [w1 & 0xFF, (w1 >> 8) & 0xFF, (w1 >> 16) & 0xFF, (w1 >> 24) & 0xFF]}
        name = "exp"
        opcode = fields["target"]
    elif fmt == "smem":
        opcode = (w >> 18) & 0x7F
        fields = {"op": opcode, "sdst": (w >> 6) & 0x7F, "sbase": ((w >> 1) & 0x1F) * 4,
                  "soffset": (w1 >> 24) & 0xFF, "offset": w1 & 0xFFFFF,
                  "glc": bool((w >> 16) & 1), "dlc": bool((w >> 14) & 1)}
        name = SMEM_OPS.get(opcode, "smem_op_%d" % opcode)
    elif fmt == "mubuf":
        opcode = (w >> 18) & 0xFF
        fields = {"op": opcode, "vdst": (w1 >> 8) & 0xFF, "vaddr": w1 & 0xFF,
                  "srsrc": ((w1 >> 16) & 0x1F) * 4, "soffset": (w1 >> 24) & 0xFF,
                  "idxen": bool((w >> 13) & 1), "offen": bool((w >> 12) & 1),
                  "offset": w & 0xFFF, "glc": bool((w >> 14) & 1), "dlc": bool((w >> 15) & 1),
                  "slc": bool((w1 >> 22) & 1), "tfe": bool((w1 >> 23) & 1)}
        name = MUBUF_OPS.get(opcode)
    elif fmt == "mtbuf":
        opcode = ((w >> 16) & 0x7) | (((w1 >> 21) & 1) << 3)
        fields = {"op": opcode, "vdst": (w1 >> 8) & 0xFF, "vaddr": w1 & 0xFF,
                  "srsrc": ((w1 >> 16) & 0x1F) * 4, "soffset": (w1 >> 24) & 0xFF,
                  "idxen": bool((w >> 13) & 1), "offen": bool((w >> 12) & 1),
                  "offset": w & 0xFFF, "fmt": (w >> 19) & 0x7F,
                  "glc": bool((w >> 14) & 1), "dlc": bool((w >> 15) & 1),
                  "slc": bool((w1 >> 22) & 1), "tfe": bool((w1 >> 23) & 1)}
        name = MTBUF_OPS.get(opcode)
    elif fmt == "mimg":
        opcode = (((w >> 16) & 0xFC) >> 2) | (((w >> 24) & 7) << 6)
        nsa = MIMG_NSA(w)
        extra = []
        for _w in chunk[2:]:
            extra.extend([_w & 0xFF, (_w >> 8) & 0xFF, (_w >> 16) & 0xFF])
        fields = {"op": opcode, "nsa": nsa, "dim": (w >> 3) & 7, "slc": bool((w >> 25) & 1), "glc": bool((w >> 13) & 1),
                  "unorm": bool((w >> 12) & 1), "tfe": bool((w >> 16) & 1), "lwe": bool((w >> 17) & 1),
                  "vdst": (w1 >> 8) & 0xFF, "vaddr": w1 & 0xFF, "srsrc": ((w1 >> 16) & 0x1F) * 4,
                  "ssamp": ((w1 >> 21) & 0x1F) * 4, "dmask": (w >> 8) & 0xF, "a16": bool((w1 >> 30) & 1),
                  "vaddr_hi": extra if nsa else [],
                  "words": list(chunk)}
        name = MIMG_OPS.get(opcode)
    elif fmt == "flat":
        opcode = (w >> 18) & 0x7F
        fields = {"op": opcode, "vdst": (w >> 4) & 0xFF, "vaddr": w1 & 0xFF, "seg": bool((w >> 15) & 1), "words": list(chunk)}
        nm = FLAT_OPS.get(opcode)
        name = (nm.replace("flat_", "global_", 1) if (w >> 15) & 1 else nm) if nm else None
    elif fmt == "ds":
        opcode = (w >> 18) & 0xFF
        fields = {"op": opcode, "offset0": w & 0xFF, "offset1": (w >> 8) & 0xFF, "gds": bool((w >> 16) & 1),
                  "vaddr": w1 & 0xFF, "data0": (w1 >> 8) & 0xFF, "data1": (w1 >> 16) & 0xFF, "vdst": (w1 >> 24) & 0xFF}
        name = DS_OPS.get(opcode)
    elif fmt == "vintrp":
        opcode = (w >> 16) & 3
        fields = {"op": opcode, "vdst": ((w >> 18) & 0x3F) | (((w >> 24) & 3) << 6), "vaddr": w & 0xFF, "attr": ((w >> 10) & 0x3F),
                  "attrchan": (w >> 8) & 3}
        name = VINTRP_OPS.get(opcode)
    else:
        fields = {"words": list(chunk)}
        name = fmt
        opcode = (w >> 18) & 0x7F
    return Decoded(pos * 4, fmt, opcode, name, list(chunk), fields)


def decode(code):
    words = list(struct.unpack("<%dI" % (len(code) // 4), code[:len(code) // 4 * 4]))
    out = []
    pos = 0
    while pos < len(words):
        ins = decode_at(words, pos)
        out.append(ins)
        if ins.size <= 0:
            break
        pos += ins.size // 4
    return out


def split_stream(code):
    words = list(struct.unpack("<%dI" % (len(code) // 4), code))
    prefix = ENTRY_HEADER_WORDS + ENTRY_PREFIX_WORDS
    end = None
    for i in range(prefix, len(words)):
        if words[i] == S_ENDPGM:
            end = i
            break
    if end is None:
        raise ValueError("code section has no S_ENDPGM")
    for _ in range(16):
        want = end
        pos = prefix
        while pos <= end:
            d = decode_at(words, pos)
            if d.name and (d.name == "s_branch" or d.name.startswith("s_cbranch")):
                target = pos + 1 + d.fields["simm16_signed"]
                if target > want:
                    want = target
            pos += d.size // 4
        if want <= end:
            break
        nxt = None
        for i in range(want, len(words)):
            if words[i] == S_ENDPGM and all(w in (S_CODE_END, 0) for w in words[i + 1:]):
                nxt = i
                break
        if nxt is None or nxt == end:
            raise ValueError("branch target beyond the last S_ENDPGM")
        end = nxt
    else:
        raise ValueError("code section does not settle")
    return words[:end + 1], words[end + 1:]


ENTRY_HEADER_WORDS = 4
ENTRY_PREFIX_WORDS = 6


def entry_offset(code):
    words = list(struct.unpack("<%dI" % (len(code) // 4), code))
    start = ENTRY_HEADER_WORDS + ENTRY_PREFIX_WORDS
    if start >= len(words):
        raise ValueError("code section shorter than entry header")
    return start * 4
