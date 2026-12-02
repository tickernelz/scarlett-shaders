"""Entry points: decode a stage, lift every instruction and render one record."""

import struct

import amdgcn

from .lifter import Lifter


def stage_signature(dxbc_bytes):
    import rpf9_shaders
    _, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    fssm = stages[0]["fssm"]
    return {"in": rpf9_shaders.dxbc_signature(dxbc_bytes, b"ISG1"),
            "out": rpf9_shaders.dxbc_signature(dxbc_bytes, b"OSG1"),
            "wave32": bool(fssm[0xD4] & 0x20)}


def render_record(dxbc_bytes, stage="vs", bindings=None):
    import rpf9_shaders
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    lifter, _ = lift_function(stages[0]["code"], (stage or rpf9_shaders.STAGE_ID.get(stage_id, "vs")).lower(),
                              stage_signature(dxbc_bytes), bindings=bindings)
    return lifter.render()


def lift_function(code, stage="vs", sig=None, ins=None, bindings=None, predicated=None):
    if ins is None:
        body, tail = amdgcn.split_stream(code)
        body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
        ins = amdgcn.decode(struct.pack("<%dI" % len(body), *body))
    lifter = Lifter(stage, sig, bindings)
    lifter.predicated_override = predicated
    lifter.plan_control_flow(ins)
    for i in ins:
        lifter.lift(i)
    if lifter.mode == "blocks":
        lifter.close_blocks()
    return lifter, ins
