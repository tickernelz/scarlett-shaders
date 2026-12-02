"""Program vectors for the EXEC model, VOP3 modifiers, compare masks and the sendmsg whitelist."""

import struct

import evaluate as ev
import lift
from evaluate import bits, u32

MOD_WORDS = [3204318401, 2113929970, 2114061043, 2114192127, 1077936128, 3574071811, 671220480, 3578462212, 2214724867,
             3574628357, 133380, 3573612550, 1073875715, 2114847487, 286331153, 3569549314, 134660, 2280260222,
             3213295617, 2114847474, 3573612552, 130823, 858993459, 3213885449, 3574006025, 402786563, 4160751823,
             100992003, 4160752143, 461064, 3212902400]

EXEC_WORDS = {
    "ms": [0xBEFE04C1, 0xBE84047E, 0x7E0202FF, 0x11111111, 0x7E0402FF, 0x33333333, 0x7DA80000, 0x7E0202FF, 0xDEADBEEF,
           0x06040300, 0xBEFE0404, 0x06060501, 0xF80000CF, 0x03030201, 0xBF810000],
    "vs": [0xBEFE04C1, 0x7E0202FF, 0x11111111, 0x7E0402FF, 0x22222222, 0xBE86248F, 0x7E0202FF, 0x33333333, 0x06040300,
           0xBEFE0406, 0x06060501, 0xF80000CF, 0x03030201, 0xBF810000],
}


def program(words):
    return lift.amdgcn.decode(struct.pack("<%dI" % len(words), *words))


def compare(ins, text, lane, stage):
    key = None if stage in ("vs", "ms") else 0
    isa = ev.Isa(ins, lane, key, stage=stage).run()
    hl = ev.render_env(text, lane)
    bad = checked = 0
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
    return bad, checked


def exec_ops():
    rows = []
    for stage in ("ms", "vs"):
        ins = program(EXEC_WORDS[stage])
        sig = {"wave32": False}
        lifter, decoded = lift.lift_function(b"", stage, sig, ins=ins)
        text = lifter.render()
        bad = checked = 0
        for lane in range(8):
            b, c = compare(decoded, text, lane, stage)
            bad += b
            checked += c
        off, _ = lift.lift_function(b"", stage, sig, ins=ins, predicated=False)
        control = 0
        for lane in range(8):
            control += compare(decoded, off.render(), lane, stage)[0]
        rows.append(("exec %s reconvergence" % stage,
                     "ok" if bad == 0 and checked > 0 and control > 0 else
                     "mismatch=%d checked=%d control=%d" % (bad, checked, control)))
        kept = []
        for lane in range(8):
            st = ev.Isa(decoded, lane, None if stage in ("vs", "ms") else 0, stage=stage)
            st.run()
            if st.v.get(1, None) == 0x11111111:
                kept.append(lane)
        if stage == "ms":
            rows.append(("exec ms mask is partial", "ok" if 0 < len(kept) < 8 else "kept=%s" % kept))
        else:
            rows.append(("exec vs saveexec mask", "ok" if kept == [4, 5, 6, 7] else "kept=%s" % kept))
        if "exec_hi" not in text:
            rows.append(("exec %s declares exec_hi" % stage, "missing"))
        else:
            rows.append(("exec %s declares exec_hi" % stage, "ok"))
    if "(vid & 63u)" not in lift.lift_function(b"", "vs", {"wave32": False}, ins=program(EXEC_WORDS["vs"]))[0].render():
        rows.append(("exec vs lane index", "missing"))
    else:
        rows.append(("exec vs lane index", "ok"))
    return rows


def vop3_sendmsg_ops():
    rows = []
    ins = program(MOD_WORDS)
    lifter, decoded = lift.lift_function(b"", "ms", {"wave32": False}, ins=ins)
    bad = checked = 0
    for lane in range(4):
        b, c = compare(decoded, lifter.render(), lane, "ms")
        bad += b
        checked += c
    rows.append(("vop3 modifiers vs isa", "ok" if bad == 0 and checked > 0 else "mismatch=%d checked=%d" % (bad, checked)))
    st = ev.Isa(ins, 0, None, stage="ms")
    st.run()
    want = {3: 0xC0000000, 4: 0xC0E00000, 5: 0x00000000, 9: 0xC0E00000}
    got = {k: u32(st.v.get(k, 0)) for k in want}
    rows.append(("vop3 modifier values", "ok" if got == want else "got=%s want=%s" % (got, want)))
    refused = []
    for words, want_op in (([0xD5080003, 0x200208F0, 0xBF810000], "vop3_modifier_const"),
                           ([0xBF90000A, 0xBF810000], "sendmsg_10")):
        try:
            lift.lift_function(b"", "ms", {"wave32": False}, ins=program(words))
        except lift.Unsupported as e:
            refused.append(e.op)
    rows.append(("refused modifier and sendmsg", "ok" if refused == ["vop3_modifier_const", "sendmsg_10"] else str(refused)))
    return rows
