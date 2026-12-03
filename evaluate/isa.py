"""Reference semantics per op, driven by the decoder operands."""

import amdgcn
import lift

from .ops import f16_round, f16_to_f32, f32, f32bits, i32, u32
from .harness import (img_addr2, img_addr3, img_gather2, img_gather2m, img_gather3, img_gather3s, img_int,
                      img_load3s, img_sample3s,
                      img_load2, img_load2m, img_load3, img_sample2, img_sample2m, img_sample3,
                      interp_value, lane_regs, mem_word, mtb_conv, mtb_field, mtb_pad, ps_system_values, sdwa_dst,
                      sdwa_src, spec_args)


def branch_divergence(states):
    """Offsets where two live lanes take different sides of the same scalar branch."""
    seen = {}
    for lane, st in enumerate(states):
        for offset, taken, live in st.branches:
            seen.setdefault(offset, {})[lane] = (taken, live)
    return [offset for offset in sorted(seen)
            if len({taken for taken, live in seen[offset].values() if live}) > 1]


class Isa(object):
    """Reference semantics per op (vectors.REF, from the RDNA2 ISA) driven by the decoder's operands."""

    def __init__(self, ins, lane, key=None, regs=None, mem=None, lds=None, ps_ena=None, vs_fetch=None, stage=None,
                 wave32=None):
        self.lane = lane
        self.stage = stage
        self.wave = 32 if wave32 else 64
        self.vs_fetch = vs_fetch
        if regs is None:
            vid, self.v, self.s, self.vcc = lane_regs(lane, key)
            self.vcc_hi = 0
            self.v[0] = vid
            if ps_ena is not None:
                express = {k for k, name in lift.ps_input_vgprs(ps_ena).items() if name in lift.PS_INPUT_HLSL}
                self.v = {k: v for k, v in self.v.items() if k in express}
                ps_system_values(lane, ps_ena, self.v)
        else:
            self.v, self.s, self.vcc = regs
            self.vcc_hi = 0
        self.lid = 0 if stage == "ps" else (self.v.get(0, lane) & (self.wave - 1))
        self.wave32 = bool(wave32)
        self.branches = []
        self.mem = mem
        self.lds = lds
        self.ins = ins
        self.out = {}
        self.exec_lo = 0xFFFFFFFF
        self.exec_hi = 0 if wave32 else 0xFFFFFFFF
        self.vcc_hi = 0
        self.valid = 1

    def wr_s(self, dst, value):
        if dst == 106:
            self.vcc = u32(value)
        elif dst == 107:
            self.vcc_hi = u32(value)
        elif dst == 126:
            self.exec_lo = u32(value)
        elif dst == 127:
            self.exec_hi = u32(value)
        else:
            self.s[dst] = u32(value)

    def wr_pair(self, dst, lo, hi):
        if dst == 106:
            self.vcc = u32(lo)
            self.vcc_hi = u32(hi)
        elif dst == 107:
            raise lift.Unsupported("isa-vcc_hi_pair", 0)
        elif dst == 126:
            self.exec_lo = u32(lo)
            self.exec_hi = u32(hi)
        elif dst == 127:
            raise lift.Unsupported("isa-exec_hi_pair", 0)
        elif dst == 106:
            self.vcc = u32(lo)
            self.vcc_hi = u32(hi)
        else:
            self.s[dst] = u32(lo)
            self.s[dst + 1] = u32(hi)

    def exec_bit(self):
        if self.lid < 32:
            return (self.exec_lo >> self.lid) & 1
        return (self.exec_hi >> (self.lid - 32)) & 1

    def wr(self, idx, value):
        if self.exec_bit():
            self.v[idx] = u32(value)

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
        if op.kind == "vcc_hi":
            return self.vcc_hi
        if op.kind == "exec_lo":
            return self.exec_lo
        if op.kind == "exec_hi":
            return self.exec_hi
        raise lift.Unsupported("eval-" + op.kind, 0)

    def ssrc(self, raw, literal):
        if raw == 255:
            return u32(literal if literal is not None else 0)
        if raw == 106:
            return self.vcc
        if raw == 107:
            return self.vcc_hi
        if raw == 126:
            return self.exec_lo
        if raw == 127:
            return self.exec_hi
        if raw == 124:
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
            return self.vcc, self.vcc_hi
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
        self.wr_pair(dst, lo & 0xFFFFFFFF, hi & 0xFFFFFFFF)
        if n in ("s_and_b64", "s_or_b64", "s_xor_b64", "s_andn2_b64", "s_orn2_b64", "s_nand_b64", "s_nor_b64", "s_xnor_b64"):
            self.scc = 1 if ((lo | hi) & 0xFFFFFFFFFFFFFFFF) else 0

    def sop1_b64(self, n, f):
        lo, hi = self.ssrc64(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
        dst = f["sdst"]
        if n == "s_wqm_b64":
            self.wr_pair(dst, lo, hi)
        elif n == "s_not_b64":
            self.wr_pair(dst, ~lo & 0xFFFFFFFF, ~hi & 0xFFFFFFFF)
        elif n == "s_and_saveexec_b64":
            self.wr_pair(dst, self.exec_lo, self.exec_hi)
            self.exec_lo &= lo
            self.exec_hi &= hi
        elif n == "s_or_saveexec_b64":
            self.wr_pair(dst, self.exec_lo, self.exec_hi)
            self.exec_lo = (self.exec_lo | lo) & 0xFFFFFFFF
            self.exec_hi = (self.exec_hi | hi) & 0xFFFFFFFF
        elif n == "s_bcnt1_i32_b64":
            self.wr_s(dst, bin(lo).count("1") + bin(hi).count("1"))
        elif n == "s_ff1_i32_b64":
            value = (hi << 32) | lo
            self.wr_s(dst, 0xFFFFFFFF if value == 0 else (value & -value).bit_length() - 1)
        else:
            raise lift.Unsupported("isa-" + str(n), 0)

    def mix_val(self, op, high_half, is16):
        bits = self.val(op)
        if not is16:
            return bits
        if op.kind in ("fconst", "literal") or (op.kind == "iconst" and op.value != 0):
            raise lift.Unsupported("vop3p_mix_f16_const", 0)
        return f16_to_f32((bits >> 16) if high_half else (bits & 0xFFFF))

    def modified_src(self, i, k):
        f = i.fields
        op = (f["src0"], f["src1"], f["src2"])[k]
        neg, ab = f["neg"][k], f["abs"][k]
        if not (neg or ab):
            return self.val(op)
        if op.kind in ("literal", "iconst", "fconst"):
            raise lift.Unsupported("vop3_modifier_const", i.offset, "%s on %s" % ("neg" if neg else "abs", op.kind))
        return lift.modifiers.bits_source(self.val(op), neg, ab)

    def vop3_cmp(self, i):
        import vectors
        f = i.fields
        if f["vdst"] > 106:
            raise lift.Unsupported("vop3_cmp_sdst_%d" % f["vdst"], i.offset)
        ref = vectors.REF.get(i.name)
        if ref is None:
            raise lift.Unsupported("isa-" + str(i.name), i.offset)
        lift.modifiers.check(f, i.offset, "f", sources=(1, 1, 0), result=False)
        cond = bool(ref(self.modified_src(i, 0), self.modified_src(i, 1)))
        if f["vdst"] == 106:
            self.vcc = 0xFFFFFFFF if cond else 0
            self.vcc_hi = 0
        else:
            self.s[f["vdst"]] = 0xFFFFFFFF if cond else 0
            self.s[f["vdst"] + 1] = 0

    def interp(self, attr, chan):
        return interp_value(self.lane, attr, chan)

    def run(self):
        self.scc = 0
        self.run_to(0, frozenset())
        if self.stage == "ps" and not self.valid:
            self.out = {}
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
        if name == "s_branch":
            return True
        if name == "s_cbranch_vccnz":
            return (self.vcc | self.vcc_hi) != 0
        if name == "s_cbranch_vccz":
            return (self.vcc | self.vcc_hi) == 0
        if name == "s_cbranch_execnz":
            return (self.exec_lo | self.exec_hi) != 0
        if name == "s_cbranch_execz":
            return (self.exec_lo | self.exec_hi) == 0
        if name == "s_cbranch_scc1":
            return self.scc == 1
        if name == "s_cbranch_scc0":
            return self.scc == 0
        if name == "s_cbranch_vccnz":
            return self.vcc != 0
        if name == "s_cbranch_vccz":
            return self.vcc == 0
        raise lift.Unsupported("isa-" + name, 0)

    def jump(self, pc, ins):
        target = ins.offset + 4 + ins.fields["simm16_signed"] * 4
        for n, i in enumerate(self.ins):
            if i.offset == target:
                return n
        raise lift.Unsupported("isa_branch_target", ins.offset)

    def mtbuf(self, i):
        f = i.fields
        name, widths, numfmt = amdgcn.mtbuf_spec(f["fmt"])
        if name is None:
            raise lift.Unsupported("isa-mtbuf_format_%d" % f["fmt"], i.offset)
        if not amdgcn.mtbuf_supported(name, widths, numfmt):
            raise lift.Unsupported("isa-mtbuf_layout_%s" % name, i.offset)
        if i.opcode not in (0, 1, 2, 3) or f["idxen"] or f["tfe"] or not f["offen"]:
            detail = "d16 half-precision reads are not modelled" if i.opcode >= 8 else "stores are not modelled"
            raise lift.Unsupported("isa-" + str(i.name), i.offset, detail)
        soff = 0 if f["soffset"] == lift.MUBUF_NULL_SOFFSET else self.s.get(f["soffset"], 0)
        addr = self.desc_base(f["srsrc"]) + self.v.get(f["vaddr"], 0) + f["offset"] + soff
        count = i.opcode + 1
        bit = 0
        for k, width in enumerate(widths[:count]):
            self.v[f["vdst"] + k] = mtb_conv(numfmt, mtb_field(addr, bit, width), width)
            bit += width
        for k in range(len(widths), count):
            self.v[f["vdst"] + k] = mtb_pad(k, numfmt)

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
            lead = lift.IMAGE_VADDR_LEAD.get(i.name, 0)
            if f["nsa"]:
                regs = [f["vaddr"]] + list(f["vaddr_hi"])
                first, second = regs[lead], regs[lead + 1]
            else:
                first, second = f["vaddr"] + lead, f["vaddr"] + lead + 1
            s = f32(self.v.get(first, 0))
            t = f32(self.v.get(second, 0))
        if self.mem is None:
            if slices:
                third = regs[lead + 2] if f["nsa"] else f["vaddr"] + lead + 2
                z = img_int(f32(self.v.get(third, 0)))
                if kind == "gather":
                    chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
                    for k in range(4):
                        self.wr(f["vdst"] + k, img_gather3s(base, w, h, z, s, t, chan, k))
                    return
                fn3 = img_load3s if kind == "load" else img_sample3s
                for slot, k in enumerate(c for c in range(4) if (f["dmask"] >> c) & 1):
                    self.wr(f["vdst"] + slot, fn3(base, w, h, z, s, t, k))
                return
            if kind == "gather":
                chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
                for k in range(4):
                    self.wr(f["vdst"] + k, img_gather2(base, w, h, s, t, chan, k))
                return
            fn = img_load2 if kind == "load" else img_sample2
            for slot, k in enumerate(c for c in range(4) if (f["dmask"] >> c) & 1):
                self.wr(f["vdst"] + slot, fn(base, w, h, s, t, k))
            return
        if slices:
            third = f["vaddr_hi"][1] if f["nsa"] else f["vaddr"] + 2
            z = img_int(f32(self.v.get(third, 0)))
            if kind == "gather":
                chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
                for k in range(4):
                    self.wr(f["vdst"] + k, img_gather3(self.mem, base, w, h, z, s, t, chan, k))
                return
            fn = img_load3 if kind == "load" else img_sample3
            for slot, k in enumerate(c for c in range(4) if (f["dmask"] >> c) & 1):
                self.wr(f["vdst"] + slot, fn(self.mem, base, w, h, z, s, t, k))
            return
        if kind == "gather":
            chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
            for k in range(4):
                self.wr(f["vdst"] + k, img_gather2m(self.mem, base, w, h, s, t, chan, k))
            return
        fn = img_load2m if kind == "load" else img_sample2m
        for slot, k in enumerate(c for c in range(4) if (f["dmask"] >> c) & 1):
            self.wr(f["vdst"] + slot, fn(self.mem, base, w, h, s, t, k))

    def image_store(self, i):
        if not self.exec_bit():
            return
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
            for slot, k in enumerate(c for c in range(4) if (f["dmask"] >> c) & 1):
                self.mem.st(img_addr3(base, w, h, z, x, y, k), self.v.get(f["vdst"] + slot, 0))
            return
        for slot, k in enumerate(c for c in range(4) if (f["dmask"] >> c) & 1):
            self.mem.st(img_addr2(base, w, h, x, y, k), self.v.get(f["vdst"] + slot, 0))

    def ds(self, i):
        f = i.fields
        n = i.name
        if f["gds"]:
            raise lift.Unsupported("isa-ds_gds", i.offset)
        if self.lds is None:
            raise lift.Unsupported("isa-ds_no_lds", i.offset)
        addr = u32(self.v.get(f["vaddr"], 0))
        if n == "ds_write_b32":
            if self.exec_bit():
                self.lds.st(addr + f["offset0"], self.v.get(f["data0"], 0))
            return
        if n in ("ds_write2_b32", "ds_write2st64_b32"):
            scale = 4 if n == "ds_write2_b32" else 8
            if self.stage == "cs" or self.exec_bit():
                self.lds.st(addr + scale * f["offset0"], self.v.get(f["data0"], 0))
                self.lds.st(addr + scale * f["offset1"], self.v.get(f["data1"], 0))
            return
        if n in ("ds_add_u32", "ds_or_b32", "ds_add_rtn_u32"):
            if self.stage == "cs" or self.exec_bit():
                old = self.lds.ld(addr + f["offset0"])
                new = u32(old + self.v.get(f["data0"], 0)) if n.startswith("ds_add") else u32(old | self.v.get(f["data0"], 0))
                self.lds.st(addr + f["offset0"], new)
                if n == "ds_add_rtn_u32":
                    self.wr(f["vdst"], old)
            return
        if n == "ds_read_b32":
            self.wr(f["vdst"], self.lds.ld(addr + f["offset0"]))
            return
        if n == "ds_swizzle_b32":
            raise lift.Unsupported("isa-ds_swizzle_side_effects", i.offset)
        if n == "ds_read2_b32":
            self.wr(f["vdst"], self.lds.ld(addr + 4 * f["offset0"]))
            self.wr(f["vdst"] + 1, self.lds.ld(addr + 4 * f["offset1"]))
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
        if f.get("modifier") == "sdwa":
            if i.format == "vopc":
                for k in ("src0_sext", "src0_neg", "src0_abs", "src1_sext", "src1_neg", "src1_abs"):
                    if f.get(k):
                        raise lift.Unsupported("isa-sdwa_mod_%s" % k[5:], i.offset)
                cond_ref = vectors.REF.get((n or "").replace("v_cmpx_", "v_cmp_", 1))
                if cond_ref is None:
                    raise lift.Unsupported("isa-sdwa_" + str(n), i.offset)
                cond = bool(cond_ref(sdwa_src(self.val(f["src0"]), f["src0_sel"]),
                                     sdwa_src(self.val(f["src1"]), f["src1_sel"])))
                if (n or "").startswith("v_cmpx"):
                    if not cond:
                        if self.lid < 32:
                            self.exec_lo = (self.exec_lo & ~(1 << self.lid)) & 0xFFFFFFFF
                        else:
                            self.exec_hi = (self.exec_hi & ~(1 << (self.lid - 32))) & 0xFFFFFFFF
                    return None
                if f["sdst"] > 106:
                    raise lift.Unsupported("isa-sdwa_cmp_sdst_%d" % f["sdst"], i.offset)
                if f["sdst"] == 106:
                    self.vcc = 0xFFFFFFFF if cond else 0
                    self.vcc_hi = 0
                else:
                    self.s[f["sdst"]] = 0xFFFFFFFF if cond else 0
                    self.s[f["sdst"] + 1] = 0
                return None
            if i.format not in ("vop1", "vop2") or ref is None:
                raise lift.Unsupported("isa-sdwa_" + str(n), i.offset)
            args = [sdwa_src(self.val(f["src0"]), f["src0_sel"])]
            if i.format == "vop2":
                args.append(sdwa_src(self.val(f["src1"]), f["src1_sel"]))
            self.wr(f["vdst"], sdwa_dst(self.v.get(f["vdst"], 0), ref(*args), f["dst_sel"], f["dst_unused"]))
            return None
        if i.format == "vop1" and n == "v_readfirstlane_b32":
            self.wr_s(f["sdst"], self.val(f["src0"]))
            return None
        if i.format == "vop3" and n in ("v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"):
            mask, base = self.val(f["src0"]), self.val(f["src1"])
            if n.endswith("_lo_u32_b32"):
                m = 0xFFFFFFFF if self.lid >= 32 else ((1 << self.lid) - 1)
            else:
                m = 0 if self.lid < 32 else ((1 << (self.lid - 32)) - 1)
            self.wr(f["vdst"], base + bin(mask & m).count("1"))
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
            self.wr(f["vdst"], ref(*args))
        elif i.format == "vop3":
            if n in ("v_interp_p1ll_f16", "v_interp_p2_f16"):
                if f["high"]:
                    raise lift.Unsupported("isa-vintrp_high", i.offset)
                if n == "v_interp_p1ll_f16":
                    self.wr(f["vdst"], 0)
                else:
                    self.wr(f["vdst"], (self.v.get(f["vdst"], 0) & 0xFFFF0000)
                            | f16_round(f32(self.interp(f["attr"], f["attrchan"]))))
                return None
            if n and n.startswith("v_cmp") and not n.startswith("v_cmpx"):
                self.vop3_cmp(i)
                return None
            if n == "v_cndmask_b32":
                lift.modifiers.check(f, i.offset, "u", sources=(1, 1, 0), result=False)
                self.wr(f["vdst"], u32(self.modified_src(i, 1) if (self.val(f["src2"]) & 1) else self.modified_src(i, 0)))
                return None
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            spec = lift.ALU3[n]
            mods = lift.modifiers.check(f, i.offset, spec[1], sources=(1, 1, 1 if lift.modifiers.uses_c(spec) else 0))
            args = [self.modified_src(i, 0), self.modified_src(i, 1)]
            if lift.modifiers.uses_c(spec):
                args.append(self.modified_src(i, 2))
            if "f(d)" in spec[0]:
                args = args + [self.v.get(f["vdst"], 0)]
            self.wr(f["vdst"], u32(lift.modifiers.bits_result(ref(*args), mods[0], mods[1])))
        elif i.format == "vop3p":
            if n != "v_fma_mix_f32":
                raise lift.Unsupported("isa-" + str(n), i.offset)
            self.wr(f["vdst"], vectors.REF["v_fma_f32"](
                *[self.mix_val(f["src%d" % k], f["op_sel"][k], f["hi"][k]) for k in range(3)]))
        elif i.format == "vopc":
            if ref is None and n.startswith("v_cmpx"):
                ref = vectors.REF.get(n.replace("v_cmpx_", "v_cmp_", 1))
            if ref is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            cond = bool(ref(self.val(f["src0"]), self.val(f["src1"])))
            if n.startswith("v_cmpx"):
                if not cond:
                    if self.lid < 32:
                        self.exec_lo = (self.exec_lo & ~(1 << self.lid)) & 0xFFFFFFFF
                    else:
                        self.exec_hi = (self.exec_hi & ~(1 << (self.lid - 32))) & 0xFFFFFFFF
                return None
            mask = 0xFFFFFFFF if cond else 0
            self.vcc = mask
            self.vcc_hi = 0 if self.wave32 else mask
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
            self.wr_s(f["sdst"], result)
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
                self.wr_s(f["sdst"], u32(f["simm16_signed"]))
                return None
            raise lift.Unsupported("isa-" + str(n), i.offset)
        elif i.format == "sop1":
            if n == "s_swappc_b64":
                if self.vs_fetch is None:
                    raise lift.Unsupported("isa-s_swappc_b64_without_fetch_model", i.offset)
                self.wr_pair(f["sdst"], u32(i.offset + 4), 0)

                for vgpr, reg, chan in self.vs_fetch:
                    self.v[vgpr] = interp_value(self.lane, reg, chan)
            elif n == "s_mov_b32":
                self.wr_s(f["sdst"], self.ssrc(f["ssrc0"], f["literal"]))
            elif n == "s_mov_b64":
                lo, hi = self.ssrc64(f["ssrc0"], f.get("literal"), f.get("literal_hi"))
                self.wr_pair(f["sdst"], lo, hi)
            elif n in ("s_wqm_b64", "s_not_b64", "s_and_saveexec_b64", "s_or_saveexec_b64",
                       "s_bcnt1_i32_b64", "s_ff1_i32_b64"):
                self.sop1_b64(n, f)
            else:
                ref = vectors.REF.get(n)
                if ref is None:
                    raise lift.Unsupported("isa-" + str(n), i.offset)
                src = self.ssrc(f["ssrc0"], f["literal"])
                if n in ("s_bitset0_b32", "s_bitset1_b32"):
                    self.wr_s(f["sdst"], u32(ref(src, self.s.get(f["sdst"], 0))))
                else:
                    self.wr_s(f["sdst"], u32(ref(src)))
        elif i.format == "smem":
            count = lift.SMEM_DWORD_LOADS.get(n)
            if count is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            soff = 0 if f["soffset"] == lift.SMEM_NULL_SOFFSET else self.s.get(f["soffset"] >> 1, 0)
            addr = self.desc_base(f["sbase"]) + soff + f["offset"]
            for k in range(count):
                self.wr_s(f["sdst"] + k, mem_word(addr + 4 * k))
        elif i.format == "mubuf":
            store = lift.MUBUF_DWORD_STORES.get(n)
            if store is not None:
                if f["tfe"]:
                    raise lift.Unsupported("isa-mubuf_flags", i.offset)
                soff = 0 if f["soffset"] == lift.MUBUF_NULL_SOFFSET else self.s.get(f["soffset"], 0)
                vhi = self.v.get(f["vaddr"] + 1, 0) if f["idxen"] and f["offen"] else 0
                addr = amdgcn.buffer_addr(self.desc_base(f["srsrc"]), self.s.get(f["srsrc"] + 1, 0),
                                          self.v.get(f["vaddr"], 0), soff, f["offset"],
                                          f["idxen"], f["offen"], vhi)
                for k in range(store):
                    self.mem.st(addr + 4 * k, self.v.get(f["vdst"] + k, 0))
                return None
            count = lift.MUBUF_DWORD_LOADS.get(n)
            if count is None:
                raise lift.Unsupported("isa-" + str(n), i.offset)
            if f["tfe"]:
                raise lift.Unsupported("isa-mubuf_flags", i.offset)
            soff = 0 if f["soffset"] == lift.MUBUF_NULL_SOFFSET else self.s.get(f["soffset"], 0)
            vhi = self.v.get(f["vaddr"] + 1, 0) if f["idxen"] and f["offen"] else 0
            addr = amdgcn.buffer_addr(self.desc_base(f["srsrc"]), self.s.get(f["srsrc"] + 1, 0),
                                      self.v.get(f["vaddr"], 0), soff, f["offset"],
                                      f["idxen"], f["offen"], vhi)
            for k in range(count):
                self.wr(f["vdst"] + k, mem_word(addr + 4 * k))
        elif i.format == "mtbuf":
            self.mtbuf(i)
        elif i.format == "vintrp":
            if n == "v_interp_mov_f32":
                if f["op"] != 2 or f["vaddr"] != 2:
                    raise lift.Unsupported("isa-vintrp_%d" % f["vaddr"], i.offset)
                self.wr(f["vdst"], self.interp(f["attr"], f["attrchan"]))
            elif n == "v_interp_p1_f32":
                self.wr(f["vdst"], f32bits(0.0))
            elif n == "v_interp_p2_f32":
                self.wr(f["vdst"], self.interp(f["attr"], f["attrchan"]))
            else:
                raise lift.Unsupported("isa-vintrp_" + str(n), i.offset)
        elif i.format == "sopp":
            if n == "s_endpgm":
                return "end"
            if n in lift.SCALAR_BRANCHES:
                taken = self.branch_taken(n)
                self.branches.append((i.offset, taken, self.stage == "cs" or self.exec_bit() != 0))
                return self.jump(pc, i) if taken else None
            return None
        elif i.format == "mimg":
            self.image(i)
        elif i.format == "ds":
            self.ds(i)
        elif i.format == "exp":
            if f["vm"] and self.stage == "ps":
                self.valid = 1 if self.exec_bit() else 0
            if lift.EXP_TARGETS[f["target"]] == "null" or (self.stage != "cs" and not self.exec_bit()):
                return None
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
