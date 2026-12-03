"""The lifter core: operands, emission helpers, scalar control flow and the per-format dispatch."""

import struct

import amdgcn

from .tables import (ALU1, ALU2, ALU3, CMP, EXP_TARGETS, F, MUBUF_DWORD_LOADS, MUBUF_DWORD_STORES,
                     MUBUF_NULL_SOFFSET,
                     NOP_SOPP, SCALAR_BRANCHES, SCC_EXPR, SENDMSG_NO_EFFECT, SMEM_DWORD_LOADS,
                     SMEM_NULL_SOFFSET, SOP1, SOP2, SOPC, TAKEN, TESTED, U, Unsupported)
from . import modifiers
from .prelude import PS_INPUT_HLSL, cs_layout, ps_input_vgprs
from .lane import LaneOps
from .image import ImageOps
from .render import RenderOps
from .vertex import VertexOps
from .linkage import LinkageOps


def mtb_field_expr(addr, bit, n):
    first, count = bit >> 3, ((bit & 7) + n + 7) >> 3
    parts = ["_ldb(%s + %du)" % (addr, first + k) for k in range(count)]
    acc = parts[0]
    for k, part in enumerate(parts[1:], 1):
        acc = "(%s | (%s << %du))" % (acc, part, 8 * k)
    if bit & 7:
        acc = "(%s >> %du)" % (acc, bit & 7)
    if n < 32:
        acc = "(%s & 0x%Xu)" % (acc, (1 << n) - 1)
    return acc


def mtb_reciprocal(d):
    return (1 << 32) // d & 0xFFFFFFFF, (1 << 32) % d


def mtb_norm_expr(call, field, d):
    k, r = mtb_reciprocal(d)
    return "%s(%s, %du, %du, %du)" % (call, field, d, k, r)


def mtb_convert_expr(numfmt, field, n):
    if numfmt == "UNORM":
        return mtb_norm_expr("mtb_unorm", field, (1 << n) - 1)
    if numfmt == "SNORM":
        return mtb_norm_expr("mtb_snorm", "mtb_sx(%s, %du)" % (field, n), (1 << (n - 1)) - 1)
    if numfmt == "USCALED":
        return "mtb_uscale(%s)" % field
    if numfmt == "SSCALED":
        return "mtb_sscale(mtb_sx(%s, %du))" % (field, n)
    if numfmt == "UINT":
        return field
    if numfmt == "SINT":
        return "mtb_sx(%s, %du)" % (field, n)
    return field if n == 32 else "asuint(f16tof32(%s))" % field


def mtb_pad_expr(k, numfmt):
    if k != 3:
        return "0u"
    return "1u" if numfmt in ("UINT", "SINT") else "0x3F800000u"


class Lifter(LaneOps, ImageOps, RenderOps, VertexOps, LinkageOps):
    def __init__(self, stage, sig=None, bindings=None, predicated=None):
        self.stage = stage
        self.predicated_override = predicated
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
        self.ps_reads = {}
        self.late_reads = {}
        self.vs_instance = False
        self.vs_attrs = []
        self.fetch_return = None
        self.fetch_site = None
        self.branch_seen = False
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
        self.predicated = False
        self.valid_written = False
        self.wave = 32 if self.sig.get("wave32") else 64
        self.numthreads = tuple(self.sig.get("numthreads") or (8, 8, 1))
        self.user_sgpr, self.group_regs, self.tidig = cs_layout(self.sig.get("rsrc2")) if stage == "cs" else (0, (), 0)

    def v(self, index):
        if index not in self.defined:
            if self.stage == "ps":
                self.ps_input(index)
            elif self.stage == "vs":
                self.vs_input(index)
            self.read_unwritten.append(index)
        return "v%d" % index

    def ps_input(self, index):
        if self.sig.get("ps_input_ena") is None:
            raise Unsupported("ps_input_ena_missing", self.offset)
        field = ps_input_vgprs(self.sig["ps_input_ena"]).get(index)
        if field is None and self.mode == "blocks":
            self.late_reads.setdefault(index, self.offset)
            return
        if field not in PS_INPUT_HLSL:
            raise Unsupported("ps_input_%s" % (field or "uninitialized"), self.offset)
        self.ps_reads[index] = field

    def s(self, index):
        return "s%d" % index

    def sop_src(self, raw, literal=None):
        if raw == 255:
            return "0x%08Xu" % (literal if literal is not None else 0)
        if raw == 106:
            return "vcc_lo"
        if raw == 107:
            self.need("vcc_hi")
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
        if op.kind == "vcc_hi":
            self.need("vcc_hi")
            return "vcc_hi"
        if op.kind == "exec_lo":
            return "exec_lo"
        if op.kind == "exec_hi":
            self.need("exec_hi")
            return "exec_hi"
        raise Unsupported("operand-" + op.kind, self.offset, op.kind)

    def emit(self, dst, spec, values, mods=None):
        expr, kind = spec
        expr = self.subst(expr, values)
        if mods is not None:
            expr = modifiers.hlsl_result(expr, mods[0], mods[1])
        if kind == F:
            expr = "asuint(%s)" % expr
        if expr == "Unsupported":
            raise Unsupported("template_unverified", self.offset)
        self.vw(dst, expr)

    def vop3_src(self, f, k, bits=False):
        op = (f["src0"], f["src1"], f["src2"])[k]
        neg, ab = f["neg"][k], f["abs"][k]
        if not (neg or ab):
            return self.operand(op)
        if op.kind in ("literal", "iconst", "fconst"):
            raise Unsupported("vop3_modifier_const", self.offset, "%s on %s %r" % ("neg" if neg else "abs", op.kind, op.value))
        text = self.operand(op)
        if bits:
            if ab:
                text = "((%s) & 0x7FFFFFFFu)" % text
            if neg:
                text = "((%s) ^ 0x80000000u)" % text
            return text
        return modifiers.hlsl_source(text, neg, ab)

    def vop3_cmp(self, ins):
        f = ins.fields
        if f["vdst"] > 106:
            raise Unsupported("vop3_cmp_sdst_%d" % f["vdst"], ins.offset)
        modifiers.check(f, ins.offset, F, sources=(1, 1, 0), result=False)
        reads_bits = ins.name in ("v_cmp_class_f32", "v_cmpx_class_f32")
        cond = self.subst(self.template(CMP, ins.name)[0],
                          {"a": self.vop3_src(f, 0, reads_bits), "b": self.vop3_src(f, 1, reads_bits)})
        self.temps += 1
        mask = "p%d" % self.temps
        self.body.append("    uint %s = (%s) ? 0xFFFFFFFFu : 0u;" % (mask, cond))
        self.store_pair(f["vdst"], mask, "0u")

    def lane_expr(self):
        if self.stage == "cs":
            nx, ny = self.numthreads[0], self.numthreads[1]
            return "(tid.x + (tid.y * %du) + (tid.z * %du))" % (nx, nx * ny)
        if self.stage == "ps":
            return "0u"
        return "(vid & %du)" % (self.wave - 1)

    def exec_test(self):
        lane = self.lane_expr()
        self.need("exec_hi")
        return "((((%s) < 32u) ? exec_lo : exec_hi) >> ((%s) & 31u) & 1u) != 0u" % (lane, lane)

    def dst_read(self, index):
        if self.stage == "ps" and self.sig.get("ps_input_ena") is not None:
            if ps_input_vgprs(self.sig["ps_input_ena"]).get(index) in PS_INPUT_HLSL:
                return self.v(index)
        return "v%d" % index

    def open_export(self, tgt):
        if self.predicated:
            self.body.append("    if (%s) {" % self.exec_test())

    def close_export(self, tgt):
        if self.predicated:
            self.body.append("    }")

    def update_valid(self):
        if self.stage == "ps" and self.predicated:
            self.valid_written = True
            self.need("valid")
            self.body.append("    valid = %s;" % self.exec_test())

    def export_snapshot(self, name, value):
        if self.predicated:
            self.need(name)
            self.body.append("    %s = %s;" % (name, value))
        else:
            self.body.append("uint %s = %s;" % (name, value))

    def interp16(self, ins):
        f = ins.fields
        if f["high"]:
            raise Unsupported("vintrp_high", ins.offset)
        self.interp_check(f["attr"], f["attrchan"], ins)
        if ins.name == "v_interp_p1ll_f16":
            self.vw(f["vdst"], "0u")
            return
        self.vw(f["vdst"], "(%s & 0xFFFF0000u) | f32tof16(in%d.%s)"
                % (self.dst_read(f["vdst"]), f["attr"], "xyzw"[f["attrchan"]]))

    def interp_check(self, attr, chan, ins):
        if self.stage != "ps":
            raise Unsupported("vintrp_in_%s" % self.stage, ins.offset)
        if self.sig_regs:
            if attr >= len(self.sig_regs):
                raise Unsupported("interp_attr_%d_not_in_ISG1" % attr, ins.offset)
            if not (1 << chan) & self.sig_regs[attr]["mask"]:
                raise Unsupported("interp_chan_outside_ISG1_mask", ins.offset)
        self.interp_attrs.add(attr)

    def mix_operand(self, op, high_half, is16):
        if not is16:
            return "f(%s)" % self.operand(op)
        if op.kind in ("fconst", "literal") or (op.kind == "iconst" and op.value != 0):
            raise Unsupported("vop3p_mix_f16_const", self.offset)
        base = self.operand(op)
        return "f16tof32(%s >> 16)" % base if high_half else "f16tof32(%s & 0xFFFFu)" % base

    def vw(self, idx, expr):
        if self.predicated:
            self.body.append("    v%d = (%s) ? %s : v%d;" % (idx, self.exec_test(), expr, idx))
        else:
            self.body.append("    v%d = %s;" % (idx, expr))
        self.defined.add(idx)

    @staticmethod
    def masks_exec(i):
        if (i.name or "").startswith("v_cmpx"):
            return True
        if i.name in ("s_and_saveexec_b64", "s_or_saveexec_b64"):
            return True
        if i.format in ("sop1", "sop2", "sopk"):
            return i.fields.get("sdst") in (126, 127)
        return False

    def mbcnt(self, ins):
        f = ins.fields
        fn = "mbcnt_lo" if ins.name.endswith("_lo_u32_b32") else "mbcnt_hi"
        if self.stage != "cs" and self.key != "vid":
            raise Unsupported("mbcnt_lane_unknown", ins.offset)
        self.vw(f["vdst"], "%s(%s, %s, %s)" % (fn, self.operand(f["src0"]), self.operand(f["src1"]), self.lane_expr()))

    def vopc_sdwa(self, ins):
        f = ins.fields
        name = ins.name
        for k in ("src0_sext", "src0_neg", "src0_abs", "src1_sext", "src1_neg", "src1_abs"):
            if f.get(k):
                raise Unsupported("sdwa_mod_%s" % k[5:], ins.offset, name)
        if name is None:
            raise Unsupported("sdwa_op_0x%x" % f["op"], ins.offset)
        a = "sdwa_src(%s, %du)" % (self.operand(f["src0"]), f["src0_sel"])
        b = "sdwa_src(%s, %du)" % (self.operand(f["src1"]), f["src1_sel"])
        if name.startswith("v_cmpx"):
            cond = self.subst(self.template(CMP, name.replace("v_cmpx_", "v_cmp_", 1))[0], {"a": a, "b": b})
            if self.stage == "cs":
                self.body.append("    if (!(%s)) {" % cond)
                self.body.append("        return;")
                self.body.append("    }")
                self.cs_returned = True
                return
            lane = self.lane_expr()
            self.need("exec_hi")
            self.body.append("    if (!(%s)) {" % cond)
            self.body.append("        if ((%s) < 32u) {" % lane)
            self.body.append("            exec_lo = exec_lo & ~(1u << ((%s) & 31u));" % lane)
            self.body.append("        } else {")
            self.body.append("            exec_hi = exec_hi & ~(1u << ((%s) & 31u));" % lane)
            self.body.append("        }")
            self.body.append("    }")
            return
        if f["sdst"] > 104:
            raise Unsupported("sdwa_cmp_sdst_%d" % f["sdst"], ins.offset)
        cond = self.subst(self.template(CMP, name)[0], {"a": a, "b": b})
        self.temps += 1
        mask = "p%d" % self.temps
        self.body.append("    uint %s = (%s) ? 0xFFFFFFFFu : 0u;" % (mask, cond))
        self.store_pair(f["sdst"], mask, "0u")

    def sdwa(self, ins):
        f = ins.fields
        name = ins.name
        if ins.format == "vopc":
            self.vopc_sdwa(ins)
            return
        if name is None:
            raise Unsupported("sdwa_op_0x%x" % f["op"], ins.offset)
        if ins.format == "vop1":
            spec = self.template(ALU1, name)
            values = {"a": "sdwa_src(%s, %du)" % (self.operand(f["src0"]), f["src0_sel"])}
        elif ins.format == "vop2":
            spec = self.template(ALU2, name)
            values = {"a": "sdwa_src(%s, %du)" % (self.operand(f["src0"]), f["src0_sel"]),
                      "b": "sdwa_src(%s, %du)" % (self.operand(f["src1"]), f["src1_sel"])}
        else:
            raise Unsupported("sdwa_%s" % ins.format, ins.offset)
        try:
            expr = self.subst(spec[0], values)
        except KeyError:
            raise Unsupported("sdwa_" + name, ins.offset)
        if spec[1] == F:
            expr = "asuint(%s)" % expr
        self.temps += 1
        tmp = "t%d" % self.temps
        self.body.append("    uint %s = %s;" % (tmp, expr))
        self.vw(f["vdst"], "sdwa_dst(%s, %s, %du, %du)" % (self.dst_read(f["vdst"]), tmp, f["dst_sel"], f["dst_unused"]))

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

    def refuse_exec_restore(self, ins):
        masked = False
        for i in ins:
            name = i.name or ""
            if name.startswith("v_cmpx"):
                masked = True
                continue
            if not masked or i.format not in ("sop1", "sop2"):
                continue
            if i.fields.get("sdst") != 126 or name in ("s_and_b64", "s_and_saveexec_b64", "s_andn2_b64"):
                continue
            raise Unsupported("cs_cmpx_exec_restored", i.offset)

    def plan_control_flow(self, ins):
        self.predicated = self.predicated_override if self.predicated_override is not None else (self.stage != "cs" and any(self.masks_exec(i) for i in ins))
        if self.stage == "cs":
            self.refuse_exec_restore(ins)
        offsets = {i.offset for i in ins}
        limit = self.limit = ins[-1].offset + ins[-1].size
        spans = []
        blocks = any(i.name == "s_endpgm" for i in ins[:-1])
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
            tail = i.format == "sopp" and (i.name in SCALAR_BRANCHES or i.name == "s_endpgm")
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
        if dst == 106:
            self.need("vcc_hi")
            return "vcc_lo", "vcc_hi"
        if dst == 107:
            raise Unsupported("sop_dst_vcc_hi_pair", self.offset)
        if dst == 124:
            raise Unsupported("sop_dst_m0", self.offset)
        if dst == 106:
            self.need("vcc_hi")
            return "vcc_lo", "vcc_hi"
        if dst == 126:
            self.need("exec_hi")
            return "exec_lo", "exec_hi"
        if dst == 127:
            raise Unsupported("sop_dst_exec_hi", self.offset)
        return "s%d" % dst, "s%d" % (dst + 1)

    def s_dst(self, dst):
        if dst == 106:
            return "vcc_lo"
        if dst == 107:
            self.need("vcc_hi")
            return "vcc_hi"
        if dst == 126:
            return "exec_lo"
        if dst == 127:
            self.need("exec_hi")
            return "exec_hi"
        return "s%d" % dst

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
            self.temps += 1
            ta, tb = "c%da" % self.temps, "c%db" % self.temps
            self.body.append("uint %s = %s; uint %s = %s;" % (ta, lo, tb, hi))
            self.store_pair(dst, "exec_lo", "exec_hi")
            op = "&" if name == "s_and_saveexec_b64" else "|"
            self.body.append("exec_lo = exec_lo %s %s;" % (op, ta))
            self.body.append("exec_hi = exec_hi %s %s;" % (op, tb))
            self.scc_known = False
            return
        if name == "s_bcnt1_i32_b64":
            self.body.append("%s = countbits(%s) + countbits(%s);" % (self.s_dst(dst), lo, hi))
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
            self.body.append("%s = %s;" % (self.s_dst(dst), k))
            self.scc_known = False
            return
        raise Unsupported(name, self.offset)

    def sop1_exec32(self, name, f):
        src = self.sop_src(f["ssrc0"], f["literal"])
        if name == "s_wqm_b32":
            self.body.append("%s = %s;" % (self.s_dst(f["sdst"]), src))
            return
        if self.wave > 32:
            raise Unsupported("saveexec_b32_wave64", self.offset)
        self.need("exec_hi")
        self.temps += 1
        t = "c%da" % self.temps
        self.body.append("uint %s = %s;" % (t, src))
        self.body.append("%s = exec_lo;" % self.s_dst(f["sdst"]))
        self.body.append("exec_lo = exec_lo %s %s;" % ({"s_and_saveexec_b32": "&", "s_or_saveexec_b32": "|",
                                                         "s_xor_saveexec_b32": "^"}[name], t))
        self.body.append("exec_hi = 0u;")
        self.scc_known = False

    def mov_b64(self, f):
        dst = f["sdst"]
        if dst == 124:
            raise Unsupported("s_mov_b64_m0", self.offset)
        dlo, dhi = self.pair_dst(dst)
        raw = f["ssrc0"]
        if raw == 255:
            if f.get("literal") is None:
                raise Unsupported("sop_src_255", self.offset)
            self.body.append("%s = 0x%08Xu;" % (dlo, f["literal"] & 0xFFFFFFFF))
            self.body.append("%s = 0x%08Xu;" % (dhi, (f.get("literal_hi") or 0) & 0xFFFFFFFF))
            return
        if raw == 106:
            self.need("vcc_hi")
            self.body.append("%s = vcc_lo;" % dlo)
            self.body.append("%s = vcc_hi;" % dhi)
            return
        if raw == 126:
            self.need("exec_hi")
            self.body.append("%s = exec_lo;" % dlo)
            self.body.append("%s = exec_hi;" % dhi)
            return
        if raw >= 128:
            self.body.append("%s = %s;" % (dlo, self.sop_src(raw)))
            self.body.append("%s = 0u;" % dhi)
            return
        self.temps += 1
        self.body.append("uint c%da = s%d; uint c%db = s%d;" % (self.temps, raw, self.temps, raw + 1))
        self.body.append("%s = c%da;" % (dlo, self.temps))
        self.body.append("%s = c%db;" % (dhi, self.temps))

    def branch_registers(self, name):
        if name in ("s_cbranch_vccz", "s_cbranch_vccnz"):
            self.need("vcc_hi")
        elif name in ("s_cbranch_execz", "s_cbranch_execnz"):
            self.need("exec_hi")

    def branch_block(self, ins):
        self.branch_registers(ins.name)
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
            if dst[0] == "v":
                self.vw(int(dst[1:]), "_ld(%s + %du)" % (t, 4 * k))
            else:
                self.body.append("%s = _ld(%s + %du);" % (dst, t, 4 * k))

    def mtbuf(self, ins):
        f = ins.fields
        name, widths, numfmt = amdgcn.mtbuf_spec(f["fmt"])
        if name is None:
            raise Unsupported("mtbuf_format_%d" % f["fmt"], ins.offset)
        if not amdgcn.mtbuf_supported(name, widths, numfmt):
            op = "mtbuf_layout_%s" % name if widths not in amdgcn.MTBUF_LAYOUTS else "mtbuf_numfmt_%s" % name
            raise Unsupported(op, ins.offset, "the conversion of this format is not modelled")
        if ins.opcode not in (0, 1, 2, 3):
            detail = "d16 half-precision reads are not modelled" if ins.opcode >= 8 else "stores are not modelled"
            raise Unsupported(ins.name, ins.offset, detail)
        if f["idxen"] or f["tfe"] or not f["offen"]:
            raise Unsupported("mtbuf_%s" % ("idxen" if f["idxen"] else ("tfe" if f["tfe"] else "no_offen")), ins.offset)
        count = ins.opcode + 1
        soff = "s%d" % f["soffset"] if f["soffset"] != MUBUF_NULL_SOFFSET else "0u"
        self.temps += 1
        addr = "a%d" % self.temps
        self.body.append("uint %s = s%d + %s + %s + 0x%Xu;" % (addr, f["srsrc"], soff, self.v(f["vaddr"]), f["offset"]))
        bit = 0
        for k, width in enumerate(widths[:count]):
            self.vw(f["vdst"] + k, mtb_convert_expr(numfmt, mtb_field_expr(addr, bit, width), width))
            bit += width
        for k in range(len(widths), count):
            self.vw(f["vdst"] + k, mtb_pad_expr(k, numfmt))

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
                self.branch_registers(ins.name)
                self.body.append("if (%s) {" % self.branch_open[ins.offset])
                return
        if f.get("modifier"):
            if f["modifier"] == "sdwa":
                self.sdwa(ins)
                return
            raise Unsupported(f["modifier"], ins.offset, "%s op 0x%x" % (ins.format, ins.opcode or 0))
        if name is None:
            raise Unsupported("%s_op_0x%x" % (ins.format, ins.opcode or 0), ins.offset)
        if ins.format == "vop2":
            self.emit(f["vdst"], self.template(ALU2, name), {"a": self.operand(f["src0"]), "b": self.operand(f["src1"]), "d": self.dst_read(f["vdst"])})
            return
        if ins.format == "vop1":
            if name == "v_nop":
                return
            if name == "v_readfirstlane_b32":
                dst = "m0" if f["sdst"] == 124 else self.s_dst(f["sdst"])
                self.body.append("    %s = %s;" % (dst, self.operand(f["src0"])))
                return
            if "vdst" not in f:
                raise Unsupported(name, ins.offset)
            self.emit(f["vdst"], self.template(ALU1, name), {"a": self.operand(f["src0"])})
            return
        if ins.format == "vop3":
            if name == "v_readlane_b32":
                if self.stage != "cs":
                    raise Unsupported(name, ins.offset)
                if modifiers.any_set(f):
                    raise Unsupported("vop3_modifier", ins.offset, name)
                self.readlane(ins)
                return
            if name in ("v_interp_p1ll_f16", "v_interp_p2_f16"):
                if modifiers.any_set(f):
                    raise Unsupported("vop3_modifier", ins.offset, name)
                self.interp16(ins)
                return
            if name in ("v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"):
                if modifiers.any_set(f):
                    raise Unsupported("vop3_modifier", ins.offset, name)
                self.mbcnt(ins)
                return
            if name and name.startswith("v_cmp") and not name.startswith("v_cmpx"):
                self.vop3_cmp(ins)
                return
            if name == "v_cndmask_b32":
                modifiers.check(f, ins.offset, U, sources=(1, 1, 0), result=False)
                self.emit(f["vdst"], ("((c & 1u) != 0u) ? b : a", U),
                          {"a": self.vop3_src(f, 0), "b": self.vop3_src(f, 1), "c": self.operand(f["src2"])})
                return
            spec = self.template(ALU3 if name in ALU3 else (ALU2 if name in ALU2 else ALU1), name)
            mods = modifiers.check(f, ins.offset, spec[1], sources=(1, 1, 1 if modifiers.uses_c(spec) else 0))
            self.emit(f["vdst"], spec, {"a": self.vop3_src(f, 0), "b": self.vop3_src(f, 1),
                                        "c": self.vop3_src(f, 2), "d": self.dst_read(f["vdst"])}, mods)
            return
        if ins.format == "vopc":
            if name.startswith("v_cmpx"):
                if self.stage == "cs":
                    cond = self.subst(self.template(CMP, name.replace("v_cmpx_", "v_cmp_", 1))[0], {"a": self.operand(f["src0"]), "b": self.operand(f["src1"])})
                    self.body.append("    if (!(%s)) {" % cond)
                    self.body.append("        return;")
                    self.body.append("    }")
                    self.cs_returned = True
                    return
                cond = self.subst(self.template(CMP, name.replace("v_cmpx_", "v_cmp_", 1))[0], {"a": self.operand(f["src0"]), "b": self.operand(f["src1"])})
                lane = self.lane_expr()
                self.need("exec_hi")
                self.body.append("    if (!(%s)) {" % cond)
                self.body.append("        if ((%s) < 32u) {" % lane)
                self.body.append("            exec_lo = exec_lo & ~(1u << ((%s) & 31u));" % lane)
                self.body.append("        } else {")
                self.body.append("            exec_hi = exec_hi & ~(1u << ((%s) & 31u));" % lane)
                self.body.append("        }")
                self.body.append("    }")
                return
            cond = self.subst(self.template(CMP, name)[0], {"a": self.operand(f["src0"]), "b": self.operand(f["src1"])})
            self.need("vcc_hi")
            self.body.append("    vcc_lo = (%s) ? 0xFFFFFFFFu : 0u;" % cond)
            self.body.append("    vcc_hi = %s;" % ("0u" if self.wave <= 32 else "(%s) ? 0xFFFFFFFFu : 0u" % cond))
            return
        if ins.format == "sop2":
            if "b64" in name:
                self.sop2_b64(name, f)
                return
            if name in ("s_addc_u32", "s_subb_u32", "s_cselect_b32") and not self.scc_known:
                raise Unsupported("scc_source_unknown", ins.offset, name)
            a = self.sop_src(f["ssrc0"], f["literal"] if f["ssrc0"] == 255 else None)
            b = self.sop_src(f["ssrc1"], f["literal"] if f["ssrc1"] == 255 else None)
            sdst = self.s_dst(f["sdst"])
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
            if name == "s_swappc_b64":
                self.fetch_call(f)
                return
            if name == "s_mov_b64":
                self.mov_b64(f)
                return
            if name in ("s_wqm_b64", "s_and_saveexec_b64", "s_or_saveexec_b64", "s_bcnt1_i32_b64",
                        "s_ff1_i32_b64", "s_not_b64"):
                self.sop1_b64(name, f)
                return
            if name in ("s_wqm_b32", "s_and_saveexec_b32", "s_or_saveexec_b32", "s_xor_saveexec_b32"):
                self.sop1_exec32(name, f)
                return
            src = self.sop_src(f["ssrc0"], f["literal"])
            dst = "m0" if f["sdst"] == 124 else self.s_dst(f["sdst"])
            self.body.append("%s = %s;" % (dst, self.subst(self.template(SOP1, name)[0], {"a": src, "d": dst})))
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
                self.body.append("    %s = 0x%08Xu;" % (self.s_dst(f["sdst"]), f["simm16_signed"] & 0xFFFFFFFF))
                return
            if name in ("s_addk_i32", "s_mulk_i32"):
                self.temps += 1
                t = "c%da" % self.temps
                dst = self.s_dst(f["sdst"])
                self.body.append("    uint %s = %s;" % (t, dst))
                op = "+" if name == "s_addk_i32" else "*"
                self.body.append("    %s = asuint(asint(%s) %s %d);" % (dst, t, op, f["simm16_signed"]))
                self.scc_known = False
                return
            raise Unsupported(name, ins.offset)
        if ins.format == "sopp":
            if name in SCALAR_BRANCHES:
                self.branch_seen = True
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
            if name == "s_sendmsg":
                if f["simm16"] not in SENDMSG_NO_EFFECT:
                    raise Unsupported("sendmsg_%d" % f["simm16"], ins.offset)
                return
            raise Unsupported(name, ins.offset)
        if ins.format == "exp":
            tgt = EXP_TARGETS.get(f["target"])
            if tgt is None:
                raise Unsupported("exp_target_%d" % f["target"], ins.offset)
            if tgt == "null":
                if any(f["en"]):
                    raise Unsupported("exp_null_components", ins.offset)
                if f["vm"]:
                    self.update_valid()
                return
            if tgt == "mrtz":
                if f["compr"] or any(f["en"][1:]):
                    raise Unsupported("exp_mrtz_flags", ins.offset)
                if f["vm"]:
                    self.update_valid()
                if not f["en"][0]:
                    return
                self.snapshots += 1
                tmp = "mz%d" % self.snapshots
                self.open_export(tgt)
                self.export_snapshot(tmp, self.v(f["src"][0]))
                comp = "asfloat(%s)" % tmp
                if self.mode == "blocks":
                    names = ["o_%s_%d" % (tgt, k) for k in range(4)]
                    self.body.append("%s = asuint(%s);" % (names[0], comp))
                    self.exports[tgt] = names
                else:
                    self.exports[tgt] = [comp]
                self.close_export(tgt)
                return
            comps = [None] * 4
            if f["vm"]:
                self.update_valid()
            self.open_export(tgt)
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
                        self.export_snapshot(tmp, self.v(slot))
                        picks[slot] = tmp
                    comps[k] = ("f16tof32(%s & 0xFFFFu)" if k % 2 == 0 else "f16tof32(%s >> 16)") % picks[slot]
            else:
                for k in range(4):
                    if f["en"][k]:
                        self.snapshots += 1
                        tmp = "e%d" % self.snapshots
                        self.export_snapshot(tmp, self.v(f["src"][k]))
                        comps[k] = "asfloat(%s)" % tmp
                    else:
                        comps[k] = "0.0"
            if self.mode == "blocks":
                names = ["o_%s_%d" % (tgt, k) for k in range(4)]
                for k in range(4):
                    self.body.append("%s = asuint(%s);" % (names[k], comps[k]))
                self.exports[tgt] = names
                self.close_export(tgt)
                return
            self.exports[tgt] = comps
            self.close_export(tgt)
            return
        if ins.format == "vintrp":
            if name == "v_interp_mov_f32":
                if f["op"] != 2 or f["vaddr"] != 2:
                    raise Unsupported("vintrp_%s_%d" % (str(name), f["vaddr"]), ins.offset)
            elif name not in ("v_interp_p1_f32", "v_interp_p2_f32"):
                raise Unsupported("vintrp_%s_%d" % (str(name), f["vaddr"]), ins.offset)
            self.interp_check(f["attr"], f["attrchan"], ins)
            if name == "v_interp_p1_f32":
                self.vw(f["vdst"], "0u")
            else:
                self.vw(f["vdst"], "asuint(in%d.%s)" % (f["attr"], "xyzw"[f["attrchan"]]))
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
            if name and "load_format" in name:
                raise Unsupported("needs_descriptor", ins.offset,
                                  "%s takes its data format from the buffer resource descriptor, which the record does not carry" % name)
            if name and "store_format" in name:
                raise Unsupported("store_format_descriptor", ins.offset,
                                  "%s takes its data format from the buffer resource descriptor" % name)
            store = MUBUF_DWORD_STORES.get(name)
            if store is not None:
                if f["tfe"]:
                    raise Unsupported("mubuf_tfe", ins.offset)
                soff = "s%d" % f["soffset"] if f["soffset"] != MUBUF_NULL_SOFFSET else "0u"
                vhi = self.v(f["vaddr"] + 1) if f["idxen"] and f["offen"] else "0u"
                addr = amdgcn.buffer_addr_expr("s%d" % f["srsrc"], "(s%d & 0x3FFFu)" % (f["srsrc"] + 1),
                                               self.v(f["vaddr"]), soff, f["offset"], f["idxen"], f["offen"], vhi)
                for k in range(store):
                    self.body.append("    _st(%s + %du, %s);" % (addr, 4 * k, self.v(f["vdst"] + k)))
                return
            count = MUBUF_DWORD_LOADS.get(name)
            if count is None:
                raise Unsupported(name, ins.offset)
            if f["tfe"]:
                raise Unsupported("mubuf_tfe", ins.offset)
            soff = "s%d" % f["soffset"] if f["soffset"] != MUBUF_NULL_SOFFSET else "0u"
            vhi = self.v(f["vaddr"] + 1) if f["idxen"] and f["offen"] else "0u"
            self.load_words(["v%d" % (f["vdst"] + k) for k in range(count)],
                            amdgcn.buffer_addr_expr("s%d" % f["srsrc"], "(s%d & 0x3FFFu)" % (f["srsrc"] + 1),
                                                    self.v(f["vaddr"]), soff, f["offset"],
                                                    f["idxen"], f["offen"], vhi))
            return
        if ins.format == "mtbuf":
            self.mtbuf(ins)
            return
        if ins.format == "mimg":
            self.image(ins)
            return
        if ins.format == "ds":
            self.ds(ins)
            return
        if ins.format == "vop3p":
            if name != "v_fma_mix_f32":
                raise Unsupported("%s_%s" % (ins.format, name), ins.offset)
            if f["clamp"] or f["omod"] or any(f["neg"]) or any(f["abs"]):
                raise Unsupported("vop3p_modifier", ins.offset)
            self.vw(f["vdst"], "mad(%s, %s, %s)" % tuple(
                self.mix_operand(f["src%d" % k], f["op_sel"][k], f["hi"][k]) for k in range(3)))
            return
        raise Unsupported("%s_%s" % (ins.format, name), ins.offset)
