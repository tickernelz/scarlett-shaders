"""Entry points: decode a stage, lift every instruction and render one record."""

import struct

import amdgcn

from .lifter import Lifter

FSSM_CS_RSRC2 = 0x138
FSSM_CS_NUMTHREADS = 0x13C
FSSM_PS_INPUT_ENA = 0x248


def stage_signature(dxbc_bytes):
    import rpf9_shaders
    _, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    fssm = stages[0]["fssm"]
    return {"in": rpf9_shaders.dxbc_signature(dxbc_bytes, b"ISG1"),
            "out": rpf9_shaders.dxbc_signature(dxbc_bytes, b"OSG1"),
            "psv": rpf9_shaders.psv_signature(dxbc_bytes),
            "wave32": len(fssm) > 0xD4 and bool(fssm[0xD4] & 0x20)}


def record_signature(dxbc_bytes, stage, fssm):
    """ISG1/OSG1 plus the FSSM descriptor fields the stage needs: CS input layout and group size, PS input VGPRs."""
    sig = stage_signature(dxbc_bytes)
    if stage.upper() == "CS":
        sig["rsrc2"] = struct.unpack_from("<I", fssm, FSSM_CS_RSRC2)[0]
        sig["numthreads"] = struct.unpack_from("<3I", fssm, FSSM_CS_NUMTHREADS)
    elif stage.upper() == "PS":
        sig["ps_input_ena"] = struct.unpack_from("<I", fssm, FSSM_PS_INPUT_ENA)[0]
    return sig


def render_record(dxbc_bytes, stage="vs", bindings=None, linked=False):
    """Lifted HLSL of one record; linked wraps it in the record's own signature layout (VS and PS only)."""
    import rpf9_shaders
    stage_id, stages = rpf9_shaders.dxil_stages(dxbc_bytes)
    stage = (stage or rpf9_shaders.STAGE_ID.get(stage_id, "vs")).lower()
    lifter, _ = lift_function(stages[0]["code"], stage, record_signature(dxbc_bytes, stage, stages[0]["fssm"]),
                              bindings=bindings)
    return lifter.render_linked() if linked and stage in ("vs", "ps") else lifter.render()


def lift_function(code, stage="vs", sig=None, ins=None, bindings=None, predicated=None):
    if ins is None:
        body, tail = amdgcn.split_stream(code)
        body = body[amdgcn.ENTRY_HEADER_WORDS + amdgcn.ENTRY_PREFIX_WORDS:]
        ins = amdgcn.decode(struct.pack("<%dI" % len(body), *body))
    lifter = Lifter(stage, sig, bindings, predicated)
    lifter.plan_control_flow(ins)
    for i in ins:
        lifter.lift(i)
    if lifter.mode == "blocks":
        lifter.close_blocks()
    return lifter, ins
