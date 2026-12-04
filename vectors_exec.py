"""Vectors for the per-lane EXEC model: predicated export, partial kill and the negative control."""

import amdgcn

import evaluate as ev
import lift
from evaluate import bits


def pixel_out(d):
    return {} if d.get("@discard") else {k: v for k, v in d.items() if not k.startswith("@")}


def exec_ops():
    def ins(offset, fmt, name, opcode, size, fields):
        fields = dict(fields)
        fields.setdefault("literal", None)
        fields.setdefault("literal_hi", None)
        return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)

    code = [
        ins(0, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 2, "ssrc0": 126}),
        ins(4, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(12, "vopc", "v_cmpx_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(16, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0x11111111)}),
        ins(20, "sop1", "s_or_saveexec_b64", 0x25, 4, {"sdst": 2, "ssrc0": 2}),
        ins(24, "exp", "exp", 0, 8, {"target": 8, "en": (True, False, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 0, 0, 0]}),
        ins(32, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    rows = []
    try:
        lifter, decoded = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code)
        text = lifter.render()
    except Exception as e:
        return [("exec ps lift", type(e).__name__ + ": " + str(e)[:60])]
    if "exec_hi" not in text:
        return [("exec ps declares exec_hi", "missing")]
    bad = checked = 0
    kept = []
    for lane in range(8):
        isa = ev.Isa(decoded, lane, 0, ps_ena=0, stage="ps").run()
        hl = ev.render_env(text, lane)
        for tgt in sorted(set(isa) | set(hl)):
            for k in range(4):
                want = isa.get(tgt, [None] * 4)[k]
                if want is None:
                    continue
                got = hl.get(tgt, [None] * 4)[k]
                got_bits = bits(got) if isinstance(got, float) else got
                checked += 1
                if not ev.same_bits(want, got_bits):
                    bad += 1
        if isa.get("mrtz", [None])[0] not in (None, 0):
            kept.append(lane)
    rows.append(("exec ps predicated export", "ok" if bad == 0 and checked == 8 else "mismatch=%d checked=%d" % (bad, checked)))
    rows.append(("exec ps mask is partial", "ok" if 0 < len(kept) < 8 else "kept=%s" % kept))
    off, _ = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code, predicated=False)
    control = 0
    for lane in range(8):
        isa = ev.Isa(decoded, lane, 0, ps_ena=0, stage="ps").run()
        hl = ev.render_env(off.render(), lane)
        for k in range(4):
            want = isa.get("mrtz", [None] * 4)[k]
            if want is None:
                continue
            got = hl.get("mrtz", [None] * 4)[k]
            got_bits = bits(got) if isinstance(got, float) else got
            if not ev.same_bits(want, got_bits):
                control += 1
    rows.append(("exec ps control fails", "ok" if control > 0 else "control=%d" % control))

    cs_restore = [
        ins(0, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 0, "ssrc0": 126}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0xAB)}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 1, "src0": amdgcn.Operand("literal", 1)}),
        ins(12, "vopc", "v_cmpx_eq_u32", 0x88, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("literal", 0), "sdst": 106}),
        ins(16, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 126, "ssrc0": 0}),
        ins(20, "vop2", "v_lshlrev_b32", 0x12, 4, {"vdst": 2, "src0": amdgcn.Operand("literal", 2), "src1": amdgcn.Operand("vgpr", 0)}),
        ins(24, "ds", "ds_write_b32", 0xD8, 8, {"vaddr": 2, "data0": 3, "offset0": 0, "gds": False}),
        ins(32, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    cs_sig = {"numthreads": (8, 1, 1), "rsrc2": 0x2}

    def cs_compare(program, predicated=None):
        isa_mem, isa_lds = ev.Mem(), ev.Lds()
        ev.cs_workgroup(program, cs_sig["numthreads"], (0, 0, 0), isa_mem, isa_lds, layout=lift.cs_layout(cs_sig["rsrc2"]))
        model, _ = lift.lift_function(None, "cs", cs_sig, ins=program, predicated=predicated)
        hl_mem, hl_lds = ev.Mem(), ev.Lds()
        ev.run_hlsl_cs(model.render(), cs_sig["numthreads"], (0, 0, 0), 0, hl_mem, hl_lds, layout=lift.cs_layout(cs_sig["rsrc2"]))
        return isa_mem, isa_lds, hl_mem, hl_lds

    isa_mem, isa_lds, hl_mem, hl_lds = cs_compare(cs_restore)
    wrote = len(isa_lds.w)
    rows.append(("exec cs restore keeps every lane", "ok" if wrote == 8 else "lanes=%d" % wrote))
    rows.append(("exec cs restore model equivalent",
                 "ok" if (hl_lds.w, hl_mem.w) == (isa_lds.w, isa_mem.w) else "lds=%d/%d mem=%d/%d"
                 % (len(hl_lds.w), len(isa_lds.w), len(hl_mem.w), len(isa_mem.w))))

    cs_kill = [
        ins(0, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 0, "ssrc0": 126}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 1, "src0": amdgcn.Operand("literal", 1)}),
        ins(8, "vopc", "v_cmpx_eq_u32", 0x88, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("literal", 0), "sdst": 106}),
        ins(12, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0xAB)}),
        ins(16, "vop2", "v_lshlrev_b32", 0x12, 4, {"vdst": 2, "src0": amdgcn.Operand("literal", 2), "src1": amdgcn.Operand("vgpr", 0)}),
        ins(20, "ds", "ds_write_b32", 0xD8, 8, {"vaddr": 2, "data0": 3, "offset0": 0, "gds": False}),
        ins(28, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 126, "ssrc0": 0}),
        ins(32, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 4, "src0": amdgcn.Operand("literal", 0xCD)}),
        ins(36, "vop2", "v_lshlrev_b32", 0x12, 4, {"vdst": 5, "src0": amdgcn.Operand("literal", 2), "src1": amdgcn.Operand("vgpr", 0)}),
        ins(40, "ds", "ds_write_b32", 0xD8, 8, {"vaddr": 5, "data0": 4, "offset0": 4, "gds": False}),
        ins(48, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    isa_mem, isa_lds, hl_mem, hl_lds = cs_compare(cs_kill)
    rows.append(("exec cs kill predicates writes",
                 "ok" if (hl_lds.w, hl_mem.w) == (isa_lds.w, isa_mem.w) and len(isa_lds.w) == 8
                 else "lds=%d/%d" % (len(hl_lds.w), len(isa_lds.w))))
    isa_mem, isa_lds, hl_mem, hl_lds = cs_compare(cs_kill, predicated=False)
    rows.append(("exec cs kill without a predicate differs",
                 "ok" if hl_lds.w != isa_lds.w else "control matched isa=%d" % len(isa_lds.w)))

    store = {"op": 8, "nsa": 0, "dim": 1, "slc": False, "glc": False, "unorm": False, "tfe": False, "lwe": False,
             "srsrc": 8, "ssamp": 0, "dmask": 1, "a16": False, "vaddr_hi": []}
    cs_table = [
        ins(0, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 8, "ssrc0": 128}),
        ins(4, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 10, "ssrc0": 128}),
        ins(8, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 0, "ssrc0": 128}),
        ins(12, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 1, "ssrc0": 128}),
        ins(16, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("literal", 0x12345678)}),
        ins(20, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0xCAFEBABE)}),
        ins(24, "mimg", "image_store", 8, 8, dict(store, vdst=2, vaddr=0)),
        ins(32, "smem", "s_load_dword", 0x00, 8, {"sdst": 0, "sbase": 0, "soffset": 0xFA, "offset": 0}),
        ins(40, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 8, "ssrc0": 0}),
        ins(44, "mimg", "image_store", 8, 8, dict(store, vdst=3, vaddr=0)),
        ins(52, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    isa_mem, isa_lds, hl_mem, hl_lds = cs_compare(cs_table)
    rows.append(("exec cs table load sees a store",
                 "ok" if (hl_mem.w, hl_lds.w) == (isa_mem.w, isa_lds.w) else "mem=%s/%s"
                 % (sorted(isa_mem.w)[:4], sorted(hl_mem.w)[:4])))
    rows.append(("exec cs table load uses the stored base",
                 "ok" if 0x12345678 in isa_mem.w and 0x12345678 in hl_mem.w else "isa=%d hlsl=%d"
                 % (0x12345678 in isa_mem.w, 0x12345678 in hl_mem.w)))
    cs_partial = [
        ins(0, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0xAB)}),
        ins(4, "vopc", "v_cmpx_eq_u32", 0x88, 4, {"src0": amdgcn.Operand("vgpr", 0), "src1": amdgcn.Operand("literal", 0), "sdst": 106}),
        ins(8, "vop2", "v_lshlrev_b32", 0x12, 4, {"vdst": 2, "src0": amdgcn.Operand("literal", 2), "src1": amdgcn.Operand("vgpr", 0)}),
        ins(12, "ds", "ds_write_b32", 0xD8, 8, {"vaddr": 2, "data0": 3, "offset0": 0, "gds": False}),
        ins(20, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    isa_mem, isa_lds, hl_mem, hl_lds = cs_compare(cs_partial)
    kept = len(isa_lds.w)
    rows.append(("exec cs partial kill keeps one lane",
                 "ok" if kept == 1 and hl_lds.w == isa_lds.w else "isa=%d hlsl=%d" % (kept, len(hl_lds.w))))

    code2 = [
        ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0x3F800000)}),
        ins(12, "vopc", "v_cmpx_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(16, "exp", "exp", 0, 8, {"target": 8, "en": (True, False, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 0, 0, 0]}),
        ins(24, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter2, decoded2 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code2)
    text2 = lifter2.render()
    isa_lanes, hl_lanes = set(), set()
    mismatch = 0
    for lane in range(8):
        isa = ev.Isa(decoded2, lane, 0, ps_ena=0, stage="ps").run()
        hl = ev.render_env(text2, lane)
        if "mrtz" in isa:
            isa_lanes.add(lane)
        if "mrtz" in pixel_out(hl):
            hl_lanes.add(lane)
        for k in range(4):
            want = isa.get("mrtz", [None] * 4)[k]
            if want is None:
                continue
            got = hl.get("mrtz", [None] * 4)[k]
            got_bits = bits(got) if isinstance(got, float) else got
            mismatch += 0 if ev.same_bits(want, got_bits) else 1
    rows.append(("exec ps export after kill is dropped",
                 "ok" if isa_lanes == hl_lanes and mismatch == 0 and 0 < len(isa_lanes) < 8
                 else "isa=%s hlsl=%s mismatch=%d" % (sorted(isa_lanes), sorted(hl_lanes), mismatch)))
    off2, _ = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code2, predicated=False)
    off_lanes = set()
    for lane in range(8):
        hl = ev.render_env(off2.render(), lane)
        if "mrtz" in pixel_out(hl):
            off_lanes.add(lane)
    rows.append(("exec ps export-after-kill control fails",
                 "ok" if off_lanes != isa_lanes else "isa=%s control=%s" % (sorted(isa_lanes), sorted(off_lanes))))

    code3 = [
        ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(8, "vopc", "v_cmpx_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(12, "exp", "exp", 0, 8, {"target": 9, "en": (False, False, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [0, 0, 0, 0]}),
        ins(20, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]

    lifter3, decoded3 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code3)
    text3 = lifter3.render()
    agree = mismatch = 0
    dead = []
    for lane in range(8):
        isa = ev.Isa(decoded3, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text3, lane)
        if isa.valid == 0:
            dead.append(lane)
        if bool(hl.get("@discard")) == (isa.valid == 0):
            agree += 1
        else:
            mismatch += 1
    rows.append(("exec ps null-only kill is discarded",
                 "ok" if mismatch == 0 and agree == 8 and 0 < len(dead) < 8
                 else "mismatch=%d dead=%s" % (mismatch, dead)))
    off3, _ = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code3, predicated=False)
    control = 0
    for lane in dead:
        hl = ev.render_env(off3.render(), lane)
        control += 0 if hl.get("@discard") else 1
    rows.append(("exec ps null-only kill control fails",
                 "ok" if control > 0 else "control=%d" % control))

    code4 = [
        ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0x3F800000)}),
        ins(12, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": False,
                                     "compr": False, "vm": False, "src": [3, 3, 0, 0]}),
        ins(20, "vopc", "v_cmpx_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(24, "exp", "exp", 0, 8, {"target": 8, "en": (True, False, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 0, 0, 0]}),
        ins(32, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter4, decoded4 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code4)
    text4 = lifter4.render()
    bad4 = 0
    killed = []
    for lane in range(8):
        isa = ev.Isa(decoded4, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text4, lane)
        if isa.valid == 0:
            killed.append(lane)
        got = pixel_out(hl)
        if set(got) != set(isa.out):
            bad4 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad4 += 1
    rows.append(("exec ps valid-mask export replaces the output",
                 "ok" if bad4 == 0 and 0 < len(killed) < 8
                 else "mismatch=%d killed=%s" % (bad4, killed)))
    off4, _ = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code4, predicated=False)
    control4 = 0
    for lane in killed:
        hl = ev.render_env(off4.render(), lane)
        control4 += 1 if pixel_out(hl) else 0
    rows.append(("exec ps valid-mask control fails",
                 "ok" if control4 > 0 else "control=%d" % control4))

    code5 = [
        ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(8, "vopc", "v_cmp_lt_f32", 0x01, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(12, "sop1", "s_and_saveexec_b64", 0x24, 4, {"sdst": 4, "ssrc0": 106}),
        ins(16, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
        ins(20, "sop2", "s_or_b64", 0x11, 4, {"sdst": 126, "ssrc0": 126, "ssrc1": 4}),
        ins(24, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(32, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter5, decoded5 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code5)
    text5 = lifter5.render()
    bad5 = 0
    live5 = 0
    for lane in range(8):
        isa = ev.Isa(decoded5, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text5, lane)
        got = pixel_out(hl)
        live5 += 1 if isa.valid else 0
        if set(got) != set(isa.out):
            bad5 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad5 += 1
    code6 = [
        ins(0, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 4, "ssrc0": 126}),
        ins(4, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(12, "vopc", "v_cmpx_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(16, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
        ins(20, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 126, "ssrc0": 4}),
        ins(24, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(32, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter6, decoded6 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code6)
    text6 = lifter6.render()
    bad6 = 0
    live6 = 0
    for lane in range(8):
        isa = ev.Isa(decoded6, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text6, lane)
        got = pixel_out(hl)
        live6 += 1 if isa.valid else 0
        if set(got) != set(isa.out):
            bad6 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad6 += 1
    code7 = [
        ins(0, "sop1", "s_mov_b32", 0x03, 8, {"sdst": 126, "ssrc0": 255, "literal": 0x0000000E}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
        ins(8, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                    "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(16, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter7, decoded7 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code7)
    text7 = lifter7.render()
    bad7 = 0
    live7 = 0
    for lane in range(8):
        isa = ev.Isa(decoded7, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text7, lane)
        got = pixel_out(hl)
        live7 += 1 if isa.valid else 0
        if set(got) != set(isa.out):
            bad7 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad7 += 1
    code8 = [
        ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(8, "vopc", "v_cmp_lt_f32", 0x01, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(12, "sop1", "s_and_saveexec_b64", 0x24, 4, {"sdst": 4, "ssrc0": 106}),
        ins(16, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
        ins(20, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(28, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter8, decoded8 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code8)
    text8 = lifter8.render()
    bad8 = 0
    dead8 = []
    for lane in range(8):
        isa = ev.Isa(decoded8, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text8, lane)
        got = pixel_out(hl)
        if isa.valid == 0:
            dead8.append(lane)
        if set(got) != set(isa.out):
            bad8 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad8 += 1
    rows.append(("exec saveexec alone predicates the export",
                 "ok" if bad8 == 0 and 0 < len(dead8) < 8
                 else "mismatch=%d dead=%s" % (bad8, dead8)))

    code9 = [
        ins(0, "sop1", "s_mov_b64", 0x04, 8, {"sdst": 126, "ssrc0": 255, "literal": 0x0000000E, "literal_hi": 0}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
        ins(12, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(20, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter9, decoded9 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code9)
    text9 = lifter9.render()
    bad9 = 0
    live9 = 0
    for lane in range(8):
        isa = ev.Isa(decoded9, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text9, lane)
        got = pixel_out(hl)
        live9 += 1 if isa.valid else 0
        if set(got) != set(isa.out):
            bad9 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad9 += 1
    rows.append(("exec masked by a 64-bit mov predicates the export",
                 "ok" if bad9 == 0 and live9 == 0
                 else "mismatch=%d live=%d/0" % (bad9, live9)))

    code10 = [
        ins(0, "sop1", "s_mov_b64", 0x04, 8, {"sdst": 126, "ssrc0": 255, "literal": 0x0000000F, "literal_hi": 0}),
        ins(8, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)}),
        ins(12, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(20, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter10, decoded10 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code10)
    text10 = lifter10.render()
    bad10 = 0
    live10 = 0
    for lane in range(8):
        isa = ev.Isa(decoded10, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text10, lane)
        got = pixel_out(hl)
        live10 += 1 if isa.valid else 0
        if set(got) != set(isa.out):
            bad10 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad10 += 1
    rows.append(("exec restored by a 64-bit mov reaches the export on every lane",
                 "ok" if bad10 == 0 and live10 == 8
                 else "mismatch=%d live=%d/%d" % (bad10, live10, 8)))

    code11 = [
        ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}),
        ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
        ins(8, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 10, "ssrc0": 126}),
        ins(12, "vopc", "v_cmpx_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1), "src1": amdgcn.Operand("vgpr", 2), "sdst": 106}),
        ins(16, "sop2", "s_andn2_b64", 0x15, 4, {"sdst": 10, "ssrc0": 10, "ssrc1": 126}),
        ins(20, "sopp", "s_cbranch_scc0", 0x84, 4, {"simm16": 6, "simm16_signed": 6}),
        ins(24, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 126, "ssrc0": 10}),
        ins(28, "sop1", "s_mov_b32", 0x03, 4, {"sdst": 10, "ssrc0": 128}),
        ins(32, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("literal", 0x3F800000)}),
        ins(36, "exp", "exp", 0, 8, {"target": 0, "en": (True, True, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [3, 3, 0, 0]}),
        ins(44, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
        ins(48, "sop1", "s_mov_b64", 0x04, 4, {"sdst": 126, "ssrc0": 10}),
        ins(52, "exp", "exp", 0, 8, {"target": 9, "en": (False, False, False, False), "done": True,
                                     "compr": False, "vm": True, "src": [0, 0, 0, 0]}),
        ins(60, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0}),
    ]
    lifter11, decoded11 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code11)
    text11 = lifter11.render()
    bad11 = 0
    live11 = 0
    for lane in range(8):
        isa = ev.Isa(decoded11, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text11, lane)
        got = pixel_out(hl)
        live11 += 1 if isa.valid else 0
        if bool(hl.get("@discard")) != (isa.valid == 0) or set(got) != set(isa.out):
            bad11 += 1
            continue
        for tgt in isa.out:
            for k in range(4):
                want = isa.out[tgt][k]
                if want is None:
                    continue
                value = got[tgt][k]
                bits_got = bits(value) if isinstance(value, float) else value
                if not ev.same_bits(want, bits_got):
                    bad11 += 1
    rows.append(("exec tail after s_endpgm runs only on the branch",
                 "ok" if bad11 == 0 and 0 < live11 < 8 and lifter11.mode == "blocks"
                 else "mismatch=%d live=%d/%d mode=%s" % (bad11, live11, 8, lifter11.mode)))
    mix16 = ins(8, "vop3p", "v_fma_mix_f32", 0x20, 8, {"vdst": 1, "clamp": False, "omod": 0,
                                                       "neg": (0, 0, 0), "abs": (0, 0, 0),
                                                       "op_sel": (0, 0, 0, 0), "hi": (False, False, True),
                                                       "src0": amdgcn.Operand("vgpr", 2),
                                                       "src1": amdgcn.Operand("vgpr", 3),
                                                       "src2": amdgcn.Operand("fconst", 1.0)})
    mix32 = ins(8, "vop3p", "v_fma_mix_f32", 0x20, 8, dict(mix16.fields, hi=(False, False, False)))
    move23 = [ins(0, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 2, "src0": amdgcn.Operand("fconst", 0.5)}),
              ins(4, "vop1", "v_mov_b32", 0x01, 4, {"vdst": 3, "src0": amdgcn.Operand("fconst", 2.0)})]
    export1 = ins(16, "exp", "exp", 0, 8, {"target": 0, "en": (True, False, False, False), "done": True,
                                           "compr": False, "vm": False, "src": [1, 0, 0, 0]})
    endpgm = ins(24, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})
    refused = ""
    try:
        lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=move23 + [mix16, export1, endpgm])
    except lift.Unsupported as e:
        refused = e.op
    isa_refused = ""
    try:
        ev.Isa(move23 + [mix16, export1, endpgm], 0, 0, ps_ena=0, stage="ps").run()
    except lift.Unsupported as e:
        isa_refused = e.op
    rows.append(("vop3p f16 inline constant is refused",
                 "ok" if refused == isa_refused == "vop3p_mix_f16_const"
                 else "lifter=%s isa=%s" % (refused, isa_refused)))

    code12 = move23 + [mix32, export1, endpgm]
    lifter12, decoded12 = lift.lift_function(None, "ps", {"ps_input_ena": 0}, ins=code12)
    text12 = lifter12.render()
    bad12 = 0
    for lane in range(8):
        isa = ev.Isa(decoded12, lane, 0, ps_ena=0, stage="ps")
        isa.run()
        hl = ev.render_env(text12, lane)
        for k in range(4):
            want = isa.out.get("mrt0", [None] * 4)[k]
            if want is None:
                continue
            got = hl.get("mrt0", [None] * 4)[k]
            got_bits = bits(got) if isinstance(got, float) else got
            if not ev.same_bits(want, got_bits):
                bad12 += 1
    rows.append(("vop3p 32-bit inline constant still matches",
                 "ok" if bad12 == 0 and "mad(" in text12
                 else "mismatch=%d" % bad12))

    rows.append(("exec masked by a scalar mov predicates the export",
                 "ok" if bad7 == 0 and live7 == 0
                 else "mismatch=%d live=%d/0" % (bad7, live7)))

    rows.append(("exec restored by a 32-bit mov reaches the export",
                 "ok" if bad6 == 0 and live6 == 8
                 else "mismatch=%d live=%d/%d" % (bad6, live6, 8)))

    rows.append(("exec restored by s_or_b64 reaches the export",
                 "ok" if bad5 == 0 and live5 == 8
                 else "mismatch=%d live=%d/%d text=%s" % (bad5, live5, 8, "s_or_b64" in text5)))
    return rows


def vcc_branch_ops():
    def ins(offset, fmt, name, opcode, size, fields):
        fields = dict(fields)
        fields.setdefault("literal", None)
        fields.setdefault("literal_hi", None)
        return amdgcn.Decoded(offset, fmt, opcode, name, [0] * (size // 4), fields)

    def branch(offset, name, target):
        simm = (target - offset - 4) // 4
        return ins(offset, "sopp", name, 0, 4, {"simm16": simm & 0xFFFF, "simm16_signed": simm})

    def mov(offset, dst, src):
        return ins(offset, "vop1", "v_mov_b32", 1, 4, {"vdst": dst, "src0": src})

    def export(offset, src):
        return ins(offset, "exp", "exp", 0, 8, {"target": 0, "en": (True, False, False, False), "done": True,
                                                "compr": False, "vm": True, "src": [src, 0, 0, 0]})

    def endpgm(offset):
        return ins(offset, "sopp", "s_endpgm", 129, 4, {"simm16": 0, "simm16_signed": 0})

    def vcc_from_scc(value):
        return [ins(0, "sop1", "s_mov_b32", 3, 4, {"sdst": 0, "ssrc0": 128 + value}),
                ins(4, "sopc", "s_cmp_eq_u32", 3, 4, {"ssrc0": 0, "ssrc1": 129}),
                ins(8, "sop2", "s_cselect_b64", 0xB, 4, {"sdst": 106, "ssrc0": 126, "ssrc1": 255, "literal": 0})]

    def two_way(head, branch_name, taken, other):
        return head + [branch(12, branch_name, 32), mov(16, 1, amdgcn.Operand("iconst", other)), export(20, 1),
                       branch(28, "s_branch", 44), mov(32, 1, amdgcn.Operand("iconst", taken)), export(36, 1), endpgm(44)]

    def compare(text, ins_list, sig, lanes=8):
        bad = checked = 0
        values = []
        for lane in range(lanes):
            isa = ev.Isa(ins_list, lane, 0, ps_ena=sig.get("ps_input_ena"), stage="ps").run()
            hl = ev.render_env(text, lane, ps_ena=sig.get("ps_input_ena"))
            for tgt in sorted(set(isa) | set(hl)):
                for k in range(4):
                    want = isa.get(tgt, [None] * 4)[k]
                    if want is None:
                        continue
                    got = hl.get(tgt, [None] * 4)[k]
                    got_bits = bits(got) if isinstance(got, float) else got
                    checked += 1
                    if not ev.same_bits(want, got_bits):
                        bad += 1
            values.append(isa.get("mrt0", [None])[0])
        return bad, checked, values

    rows = []

    def path_row(name, code, sig, want):
        try:
            lifter, ins_list = lift.lift_function(None, "ps", sig, ins=code)
            text = lifter.render()
        except Exception as e:
            rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
            return
        bad, checked, values = compare(text, ins_list, sig)
        rows.append((name, "ok" if bad == 0 and checked == 8 and values == [want] * 8
                     else "mismatch=%d checked=%d values=%s" % (bad, checked, [hex(v or 0) for v in values])))

    path_row("vcc branch vccnz taken", two_way(vcc_from_scc(1), "s_cbranch_vccnz", 0x22222222, 0x11111111), {}, 0x22222222)
    path_row("vcc branch vccnz falls through", two_way(vcc_from_scc(0), "s_cbranch_vccnz", 0x22222222, 0x11111111), {}, 0x11111111)
    path_row("vcc branch vccz taken", two_way(vcc_from_scc(0), "s_cbranch_vccz", 0x22222222, 0x11111111), {}, 0x22222222)
    path_row("vcc branch vccz falls through", two_way(vcc_from_scc(1), "s_cbranch_vccz", 0x22222222, 0x11111111), {}, 0x11111111)

    pair = [ins(0, "sop1", "s_mov_b32", 3, 4, {"sdst": 0, "ssrc0": 129}),
            ins(4, "sop1", "s_mov_b32", 3, 4, {"sdst": 1, "ssrc0": 128}),
            ins(8, "sop1", "s_mov_b64", 4, 4, {"sdst": 106, "ssrc0": 0})]
    path_row("vcc branch reads the pair write", two_way(pair, "s_cbranch_vccnz", 0xAAAA0002, 0xAAAA0001), {}, 0xAAAA0002)

    exec_zero = [ins(0, "sop1", "s_mov_b64", 4, 4, {"sdst": 0, "ssrc0": 126}),
                 ins(4, "sop1", "s_mov_b64", 4, 4, {"sdst": 126, "ssrc0": 128}),
                 branch(8, "s_cbranch_execz", 24),
                 ins(12, "sop1", "s_mov_b32", 3, 4, {"sdst": 2, "ssrc0": 129}),
                 ins(16, "sopp", "s_nop", 128, 4, {"simm16": 0, "simm16_signed": 0}),
                 ins(20, "sopp", "s_nop", 128, 4, {"simm16": 0, "simm16_signed": 0}),
                 ins(24, "sop1", "s_mov_b64", 4, 4, {"sdst": 126, "ssrc0": 0}),
                 mov(28, 1, amdgcn.Operand("sgpr", 2)),
                 export(32, 1),
                 endpgm(40)]
    path_row("exec branch execz takes a cleared mask", exec_zero, {}, ev.mix32((2 * 0x27D4EB2F) & 0xFFFFFFFF))

    def interp_branch(name, compare_code):
        code = [ins(0, "vintrp", "v_interp_p2_f32", 1, 4, {"vdst": 1, "vaddr": 2, "attr": 0, "attrchan": 0}), compare_code,
                branch(8, "s_cbranch_vccnz", 28), mov(12, 2, amdgcn.Operand("iconst", 0x11111111)),
                export(16, 2), branch(24, "s_branch", 40), mov(28, 2, amdgcn.Operand("iconst", 0x22222222)),
                export(32, 2), endpgm(40)]
        sig = {"ps_input_ena": 0}
        try:
            lifter, ins_list = lift.lift_function(None, "ps", sig, ins=code)
            text = lifter.render()
        except Exception as e:
            rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
            return
        states = []
        bad = 0
        for lane in range(8):
            st = ev.Isa(ins_list, lane, 0, ps_ena=0, stage="ps")
            isa = st.run()
            states.append(st)
            hl = ev.render_env(text, lane, ps_ena=0)
            want = isa.get("mrt0", [None])[0]
            got = hl.get("mrt0", [None])[0]
            got_bits = bits(got) if isinstance(got, float) else got
            bad += 0 if ev.same_bits(want, got_bits) else 1
        return states, bad

    states, bad = interp_branch("vcc branch per-lane mask is refused",
                                ins(4, "vopc", "v_cmp_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("vgpr", 1),
                                                                        "src1": amdgcn.Operand("fconst", 0.75), "sdst": 106}))
    divergent = ev.branch_divergence(states)
    rows.append(("vcc branch per-lane mask is refused",
                 "ok" if bad == 0 and divergent == [8] else "mismatch=%d divergent=%s" % (bad, divergent)))

    states, bad = interp_branch("vcc branch uniform mask is certified",
                                ins(4, "vopc", "v_cmp_lt_f32", 0x11, 4, {"src0": amdgcn.Operand("fconst", 0.25),
                                                                        "src1": amdgcn.Operand("fconst", 0.75), "sdst": 106}))
    divergent = ev.branch_divergence(states)
    rows.append(("vcc branch uniform mask is certified",
                 "ok" if bad == 0 and divergent == [] else "mismatch=%d divergent=%s" % (bad, divergent)))

    high = [ins(0, "sop1", "s_mov_b32", 3, 4, {"sdst": 0, "ssrc0": 128}),
            ins(4, "sop1", "s_mov_b32", 3, 4, {"sdst": 1, "ssrc0": 129}),
            ins(8, "sop1", "s_mov_b64", 4, 4, {"sdst": 106, "ssrc0": 0})]
    path_row("vcc branch reads the high word", two_way(high, "s_cbranch_vccnz", 0x22222222, 0x11111111), {}, 0x22222222)

    high_exec = [ins(0, "sop1", "s_mov_b64", 4, 4, {"sdst": 0, "ssrc0": 126}),
                 ins(4, "sop1", "s_mov_b32", 3, 4, {"sdst": 126, "ssrc0": 128}),
                 ins(8, "sop1", "s_mov_b32", 3, 4, {"sdst": 127, "ssrc0": 129}),
                 branch(12, "s_cbranch_execnz", 28),
                 ins(16, "sop1", "s_mov_b64", 4, 4, {"sdst": 126, "ssrc0": 0}),
                 mov(20, 1, amdgcn.Operand("iconst", 0x11111111)),
                 branch(24, "s_branch", 44),
                 ins(28, "sop1", "s_mov_b64", 4, 4, {"sdst": 126, "ssrc0": 0}),
                 mov(32, 1, amdgcn.Operand("iconst", 0x22222222)),
                 export(36, 1),
                 endpgm(44)]
    path_row("exec branch reads the high word", high_exec, {}, 0x22222222)

    decoded_rows = []

    def decode_row(name, program, want):
        try:
            ins_list = amdgcn.decode(bytes(program))
        except Exception as e:
            decoded_rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
            return
        compare = [i for i in ins_list if i.format == "vopc"]
        if not compare or "sdst" in compare[0].fields:
            decoded_rows.append((name, "vopc decoded a phantom sdst: %s" % (compare[0].fields if compare else "none")))
            return
        try:
            lifter, lifted = lift.lift_function(None, "ps", {}, ins=ins_list)
            text = lifter.render()
        except Exception as e:
            decoded_rows.append((name, type(e).__name__ + ": " + str(e)[:60]))
            return
        bad = checked = 0
        values = []
        for lane in range(8):
            isa = ev.Isa(lifted, lane, 0, stage="ps").run()
            hl = ev.render_env(text, lane)
            for tgt in sorted(set(isa) | set(hl)):
                for k in range(4):
                    want_bits = isa.get(tgt, [None] * 4)[k]
                    if want_bits is None:
                        continue
                    got = hl.get(tgt, [None] * 4)[k]
                    got_bits = bits(got) if isinstance(got, float) else got
                    checked += 1
                    bad += 0 if ev.same_bits(want_bits, got_bits) else 1
            values.append(isa.get("mrt0", [None])[0])
        decoded_rows.append((name, "ok" if bad == 0 and checked == 8 and values == [want] * 8
                             else "mismatch=%d checked=%d values=%s" % (bad, checked, [hex(v or 0) for v in values])))

    decode_row("decoded bytes cndmask reads vcc",
               [0xf2, 0x02, 0x02, 0x7e, 0xf0, 0x02, 0x02, 0x7c, 0x80, 0x02, 0x04, 0x02,
                0x01, 0x18, 0x00, 0xf8, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf], 0x3f800000)
    decode_row("decoded bytes vccz reads vcc",
               [0xf2, 0x02, 0x02, 0x7e, 0xf0, 0x02, 0x02, 0x7c, 0x01, 0x00, 0x86, 0xbf,
                0xf4, 0x02, 0x02, 0x7e, 0x01, 0x18, 0x00, 0xf8, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81, 0xbf], 0x40000000)
    return rows + decoded_rows


def run_vcc_rows():
    rows = vcc_branch_ops()
    for name, status in rows:
        print("vcc %-35s %s" % (name, status))
    failed = sum(0 if status == "ok" else 1 for _, status in rows)
    print("vcc_branch_ops fail=%d" % failed)
    return failed
