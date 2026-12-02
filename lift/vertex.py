"""Vertex-shader inputs: the fetch-subroutine call and the system VGPRs the hardware preloads."""

import re

from .tables import Unsupported

VS_INSTANCE_ID_VGPR = 3
VS_FETCH_BASE = 4
ASSIGN = re.compile(r"^\s*(?:uint\s+)?(\w+)\s*=(?!=)(.*)$")


def vs_fetch_slots(sig_regs):
    """(ISG1 register, declared mask) per fetched attribute, in VGPR order; registers the shader never reads get no slot."""
    out = []
    for group in sorted(sig_regs, key=lambda g: g["register"]):
        used = 0
        for row in group["rows"]:
            used |= row["rw"]
        if used:
            out.append((group["register"], group["mask"]))
    return out


def first_read_before_write(lines, names):
    live = set(names)
    for line in lines:
        for stmt in line.split(";"):
            match = ASSIGN.match(stmt)
            target, rhs = (match.group(1), match.group(2)) if match else (None, stmt)
            hit = live & set(re.findall(r"\b\w+\b", rhs))
            if hit:
                return sorted(hit)[0]
            live.discard(target)
            if not live:
                return None
    return None


class VertexOps(object):
    def vs_input(self, index):
        if index == 0:
            return
        if index == VS_INSTANCE_ID_VGPR and any(e["semantic"] == "SV_InstanceID" for e in self.sig.get("in") or []):
            self.vs_instance = True
            return
        if index < VS_FETCH_BASE:
            raise Unsupported("vs_input_v%d" % index, self.offset)
        if self.mode == "blocks":
            self.late_reads.setdefault(index, self.offset)
            return
        raise Unsupported("vs_input_uninitialized", self.offset)

    def fetch_call(self, f):
        if self.stage != "vs":
            raise Unsupported("s_swappc_b64_in_%s" % self.stage, self.offset)
        if self.fetch_return is not None:
            raise Unsupported("s_swappc_b64_twice", self.offset)
        if self.branch_seen or any(0 < start <= self.offset for start in self.blocks):
            raise Unsupported("s_swappc_b64_in_control_flow", self.offset)
        if f["sdst"] > 104 or f["ssrc0"] > 104:
            raise Unsupported("s_swappc_b64_operand", self.offset)
        for slot, (reg, mask) in enumerate(vs_fetch_slots(self.sig_regs)):
            self.vs_attrs.append(reg)
            for c in range(4):
                if (mask >> c) & 1:
                    idx = VS_FETCH_BASE + 4 * slot + c
                    self.body.append("v%d = asuint(in%d.%s);" % (idx, reg, "xyzw"[c]))
                    self.defined.add(idx)
        self.fetch_return = ("s%d" % f["sdst"], "s%d" % (f["sdst"] + 1))
        self.fetch_site = (self.body, len(self.body), self.offset)

    def check_fetch_return(self):
        if self.fetch_return is None:
            return
        body, at, offset = self.fetch_site
        later = body[at:]
        if self.mode == "blocks":
            later = later + [line for chunk in self.chunks.values() if chunk is not body for line in chunk]
        if first_read_before_write(later, self.fetch_return):
            raise Unsupported("s_swappc_b64_return_address", offset)
