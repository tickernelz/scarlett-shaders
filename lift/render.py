"""Entry rendering: export ordering and the HLSL body around the emitted statements."""

import re

import gpu_bindings

from .prelude import PRELUDE, PRELUDE_CS, PRELUDE_CS_SHARED, PRELUDE_GPU, PS_INPUT_HLSL
from .tables import Unsupported
from .vertex import VS_INSTANCE_ID_VGPR


class RenderOps(object):
    def targets(self):
        outs = []
        for tgt in sorted(self.exports, key=lambda t: (t.startswith("param"), t)):
            if tgt == "mrtz":
                sem = "SV_Depth"
            elif tgt.startswith("mrt"):
                sem = "SV_Target%d" % int(tgt[3:])
                if self.sig_out:
                    slots = [e for e in self.sig_out if e["semantic"] == "SV_Target" and e["index"] == int(tgt[3:])]
                    if not slots:
                        raise Unsupported("exp_%s_not_in_OSG1" % tgt, 0)
            elif tgt == "pos0":
                sem = "SV_Position"
            elif tgt.startswith("param"):
                sem = "TEXCOORD%d" % int(tgt[5:])
            elif tgt.startswith("pos"):
                raise Unsupported("exp_%s_needs_OSG1" % tgt, 0)
            else:
                sem = "SEM_%s" % tgt.upper()
            outs.append((tgt, sem))
        return outs

    def entry_value(self, idx):
        if idx in self.ps_reads:
            return PS_INPUT_HLSL[self.ps_reads[idx]]
        if self.stage == "vs" and idx == VS_INSTANCE_ID_VGPR and self.vs_instance:
            return "iid"
        return "0u"

    def render(self, entry_name="main"):
        cs = self.stage == "cs"
        for idx, offset in sorted(self.late_reads.items()):
            if idx not in self.defined:
                raise Unsupported("%s_input_uninitialized" % self.stage, offset)
        self.check_fetch_return()
        out_struct = "PSOut" if self.stage == "ps" else "VSOut"
        outs = [] if cs else self.targets()
        struct = "struct %s { %s };" % (out_struct, " ".join(("float %s : %s;" if t == "mrtz" else "float4 %s : %s;") % (t, s) for t, s in outs))
        used_s = set()
        body_lines = self.body if self.mode != "blocks" else [l for s in self.blocks for l in self.chunks.get(s, [])]
        for line in body_lines:
            used_s.update(int(k) for k in re.findall(r"\bs(\d+)\b", line))
        if cs:
            params = ["uint3 tid : SV_GroupThreadID", "uint3 gid : SV_GroupID"]
            if self.gpu is None:
                lines = [PRELUDE, PRELUDE_CS]
            else:
                sizes = {slot: (extent + 3) // 4 for slot, extent in self.cbv_extent.items()}
                lines = [PRELUDE_GPU, PRELUDE_CS_SHARED] + gpu_bindings.declarations(self.gpu, self.image_dims, sizes)
        else:
            if self.stage == "ps":
                if self.sig_regs:
                    params = ["float4 in%d : %s%d" % (idx, self.sig_regs[idx]["rows"][0]["semantic"], self.sig_regs[idx]["rows"][0]["index"])
                              for idx in sorted(self.interp_attrs)]
                else:
                    params = ["float4 in%d : TEXCOORD%d" % (idx, idx) for idx in sorted(self.interp_attrs)]
                fields = set(self.ps_reads.values())
                if fields - {"front_face"}:
                    params.insert(0, "float4 svpos : SV_Position")
                if "front_face" in fields:
                    params.append("bool isfront : SV_IsFrontFace")
            else:
                rows = {g["register"]: g["rows"][0] for g in self.sig_regs}
                params = ["%s in%d : %s%d" % (rows[reg]["type"], reg, rows[reg]["semantic"], rows[reg]["index"])
                          for reg in self.vs_attrs]
                params.append("uint vid : SV_VertexID")
                if self.vs_instance:
                    params.append("uint iid : SV_InstanceID")
            lines = [PRELUDE, struct]
        self.entry_params = params
        if cs:
            lines.append("[numthreads(%d, %d, %d)]" % tuple(self.numthreads))
            lines.append("void %s(%s) {" % (entry_name, ", ".join(params)))
        else:
            lines.append("%s %s(%s) {" % (out_struct, entry_name, ", ".join(params)))
        lines.append("    uint vcc_lo = 0u; uint exec_lo = 0xFFFFFFFFu; uint scc = 0u; uint m0 = 0u;")
        for name in sorted(self.extra):
            if name == "exec_hi":
                init = "0xFFFFFFFFu" if self.wave > 32 else "0u"
            elif name == "valid":
                init = "1u"
            else:
                init = "0u"
            lines.append("    uint %s = %s;" % (name, init))
        for idx in sorted(self.defined | set(self.read_unwritten)):
            if cs and idx < 3:
                continue
            lines.append("    uint v%d = %s;" % (idx, self.entry_value(idx)))
        if cs:
            for idx in (0, 1, 2):
                if idx not in self.defined and idx not in self.read_unwritten:
                    continue
                if idx < self.tidig:
                    lines.append("    uint v%d = tid.%s;" % (idx, "xyz"[idx]))
                else:
                    lines.append("    uint v%d = 0u;" % idx)
        assigned_s = set()
        for line in body_lines:
            match = re.match(r"\s*s(\d+)\s*=", line)
            if match:
                assigned_s.add(int(match.group(1)))
        for idx in sorted(used_s | assigned_s):
            if cs and idx in self.group_regs:
                lines.append("    uint s%d = gid.%s;" % (idx, "xyz"[self.group_regs.index(idx)]))
            elif self.gpu is not None:
                if idx in self.sgpr_written or idx in assigned_s:
                    lines.append("    uint s%d = 0u;" % idx)
                elif self.gpu["constant_sgpr"] is not None and idx >= self.gpu["constant_sgpr"] \
                        and idx < self.gpu["constant_sgpr"] + self.gpu["constants"]:
                    lines.append("    uint s%d = _pick(g_rc[%du], %du);"
                                 % (idx, (idx - self.gpu["constant_sgpr"]) >> 2, (idx - self.gpu["constant_sgpr"]) & 3))
                else:
                    raise Unsupported("gpu_sgpr_s%d" % idx, 0)
            else:
                lines.append("    uint s%d = _rc(%s, %du);" % (idx, self.key, idx))
        if not cs and self.stage != "ps" and 0 in self.defined | set(self.read_unwritten):
            lines.append("    v0 = vid;")
        if self.mode == "blocks":
            for tgt, names in sorted(self.exports.items()):
                for name in names:
                    lines.append("    uint %s = 0u;" % name)
            lines.append("    uint pc = 0u;")
            lines.append("    while (true) {")
            for n, start in enumerate(self.blocks):
                lines.append("        %s (pc == %du) {" % ("if" if n == 0 else "} else if", start))
                for line in self.chunks.get(start, []):
                    lines.append("            " + line.strip())
            lines.append("        } else {")
            lines.append("            break;")
            lines.append("        }")
            lines.append("    }")
        else:
            depth = 0
            for line in self.body:
                if line == "}":
                    depth -= 1
                lines.append("    " * max(depth, 0) + line.strip())
                if line.rstrip().endswith("{"):
                    depth += 1
        if not cs:
            lines.append("    %s o;" % out_struct)
            for tgt, sem in outs:
                comps = ["asfloat(%s)" % name for name in self.exports[tgt]] if self.mode == "blocks" else self.exports[tgt]
                if tgt == "mrtz":
                    lines.append("    o.mrtz = %s;" % comps[0])
                else:
                    lines.append("    o.%s = float4(%s);" % (tgt, ", ".join(comps)))
            if self.stage == "ps" and self.predicated and self.valid_written:
                lines.append("    if (!valid) {")
                lines.append("        discard;")
                lines.append("    }")
            lines.append("    return o;")
        lines.append("}")
        return "\n".join(lines)
