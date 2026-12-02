"""Vectors for the per-lane EXEC model: predicated export, partial kill and the negative control."""

import amdgcn

import evaluate as ev
import lift
from evaluate import bits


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
    return rows
