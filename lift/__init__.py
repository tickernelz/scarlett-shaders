"""Lift one straight-line FSSM stage (RDNA2 GFX10) to HLSL that DXC compiles to DXIL."""

import amdgcn
from amdgcn import Operand

from .driver import lift_function, record_signature, render_record, stage_signature
from .lifter import Lifter, mtb_convert_expr, mtb_field_expr, mtb_pad_expr
from .prelude import (PRELUDE, PRELUDE_CS, PRELUDE_CS_ADDR, PRELUDE_CS_OUT, PRELUDE_CS_SHARED,
                      PRELUDE_GPU, PRELUDE_GPU_IMAGE, PRELUDE_HEAD, PRELUDE_IMAGE, PRELUDE_IMAGE_MEM,
                      PRELUDE_LERP, PRELUDE_MATH, PRELUDE_TYPED, PS_INPUT_HLSL, cs_layout, ps_input_vgprs)
from .tables import (ALU1, ALU2, ALU3, AMBIGUOUS_TARGET, CMP, EXP_TARGETS, F, IMAGE_DIM_2D,
                     IMAGE_DIM_2D_ARRAY, IMAGE_OPS, IMAGE_STORE, IMAGE_VADDR_LEAD, MUBUF_DWORD_LOADS,
                     MUBUF_DWORD_STORES, MUBUF_NULL_SOFFSET, NOP_SOPP, SCALAR_BRANCHES, SCC_EXPR, SENDMSG_NO_EFFECT,
                     SMEM_DWORD_LOADS, SMEM_NULL_SOFFSET, SOP1, SOP2, SOPC, S_ENDPGM, TAKEN, TESTED, U,
                     Unsupported)

__all__ = ["ALU1", "ALU2", "ALU3", "AMBIGUOUS_TARGET", "CMP", "EXP_TARGETS", "F", "IMAGE_DIM_2D",
           "IMAGE_DIM_2D_ARRAY", "IMAGE_OPS", "IMAGE_STORE", "IMAGE_VADDR_LEAD", "Lifter", "MUBUF_DWORD_LOADS",
           "MUBUF_DWORD_STORES", "MUBUF_NULL_SOFFSET", "NOP_SOPP", "Operand", "PRELUDE", "PRELUDE_CS", "PRELUDE_CS_ADDR",
           "PRELUDE_CS_OUT", "PRELUDE_CS_SHARED", "PRELUDE_GPU", "PRELUDE_GPU_IMAGE", "PRELUDE_HEAD",
           "PRELUDE_IMAGE", "PRELUDE_IMAGE_MEM", "PRELUDE_LERP", "PRELUDE_MATH", "PRELUDE_TYPED",
           "PS_INPUT_HLSL", "SCALAR_BRANCHES", "SENDMSG_NO_EFFECT",
           "SCC_EXPR", "SMEM_DWORD_LOADS", "SMEM_NULL_SOFFSET", "SOP1", "SOP2", "SOPC", "S_ENDPGM",
           "TAKEN", "TESTED", "U", "Unsupported", "amdgcn", "cs_layout", "lift_function",
           "mtb_convert_expr", "mtb_field_expr", "mtb_pad_expr", "ps_input_vgprs", "record_signature",
           "render_record", "stage_signature"]
