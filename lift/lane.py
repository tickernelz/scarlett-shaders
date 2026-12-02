"""Emitters for the lane-index, swizzle and readlane instructions."""

from .tables import Unsupported


class LaneOps(object):
    def lane_index(self):
        if self.numthreads[2] != 1:
            raise Unsupported("cs_lane_index_3d", self.offset)
        self.temps += 1
        lin = "k%d" % self.temps
        self.body.append("    uint %s = (tid.y * %du) + tid.x;" % (lin, self.numthreads[0]))
        return lin

    def swizzle(self, ins):
        f = ins.fields
        if self.cs_returned:
            raise Unsupported("cs_swizzle_after_return", ins.offset)
        imm = f["offset0"] | (f["offset1"] << 8)
        if imm & 0x8000:
            raise Unsupported("ds_swizzle_qdmode", ins.offset)
        and_mask = imm & 0x1F
        or_mask = (imm >> 5) & 0x1F
        xor_mask = (imm >> 10) & 0x1F
        lin = self.lane_index()
        self.temps += 1
        peer = "k%d" % self.temps
        self.body.append("    uint %s = (%s & 0xFFFFFFE0u) | (((%s & 0x%Xu) | 0x%Xu) ^ 0x%Xu);"
                         % (peer, lin, lin, and_mask, or_mask, xor_mask))
        self.body.append("    _sput(%s, %s);" % (lin, self.v(f["vaddr"])))
        self.body.append("    _bar();")
        self.body.append("    v%d = _sget(%s);" % (f["vdst"], peer))
        self.body.append("    _bar();")
        self.defined.add(f["vdst"])

    def readlane(self, ins):
        f = ins.fields
        if self.cs_returned:
            raise Unsupported("cs_readlane_after_return", ins.offset)
        lin = self.lane_index()
        self.body.append("    _sput(%s, %s);" % (lin, self.operand(f["src0"])))
        self.body.append("    _bar();")
        self.body.append("    s%d = _sget((%s & 0xFFFFFFC0u) | (%s & 63u));" % (f["vdst"], lin, self.operand(f["src1"])))
        self.body.append("    _bar();")
