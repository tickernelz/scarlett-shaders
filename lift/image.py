"""Emitters for the image, GPU image and data-share families."""

import gpu_bindings

from .tables import IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY, IMAGE_OPS, IMAGE_STORE, IMAGE_VADDR_LEAD, Unsupported


class ImageOps(object):
    def image_lead(self, f, ins):
        lead = IMAGE_VADDR_LEAD.get(ins.name, 0)
        if f["a16"] and lead:
            raise Unsupported("image_a16_lead", ins.offset)
        return lead

    def image_coords(self, f, count, lead=0):
        if f["nsa"]:
            regs = ([f["vaddr"]] + list(f["vaddr_hi"]))[lead:lead + count]
        else:
            regs = [f["vaddr"] + lead + k for k in range(count)]
        out = []
        for idx in regs:
            self.temps += 1
            name = "k%d" % self.temps
            self.body.append("    uint %s = %s;" % (name, self.v(idx)))
            out.append(name)
        return out

    def image(self, ins):
        f = ins.fields
        if ins.name == IMAGE_STORE:
            self.image_store(ins)
            return
        if self.gpu is not None:
            self.gpu_image(ins)
            return
        kind = IMAGE_OPS.get(ins.name)
        if kind is None:
            raise Unsupported(ins.name, ins.offset)
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if kind == "gather":
            if bin(f["dmask"]).count("1") != 1:
                raise Unsupported("image_gather_dmask", ins.offset)
        elif f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        sbase = f["srsrc"]
        width = "(s%d & 0x3FFFu) + 1u" % (sbase + 2)
        height = "((s%d >> 16) & 0x3FFFu) + 1u" % (sbase + 2)
        lead = self.image_lead(f, ins)
        if f["a16"]:
            if f["dim"] != IMAGE_DIM_2D:
                raise Unsupported("image_a16_array", ins.offset)
            self.temps += 1
            packed = "k%d" % self.temps
            self.body.append("    uint %s = %s;" % (packed, self.v(f["vaddr"])))
            coords = ["f16tof32(%s & 0xFFFFu)" % packed, "f16tof32(%s >> 16)" % packed]
            suffix = "2"
        else:
            regs = self.image_coords(f, 3 if f["dim"] == IMAGE_DIM_2D_ARRAY else 2, lead)
            coords = ["f(%s)" % regs[0], "f(%s)" % regs[1]]
            if f["dim"] == IMAGE_DIM_2D_ARRAY:
                coords = ["img_int(f(%s))" % regs[2]] + coords
            suffix = "3" if f["dim"] == IMAGE_DIM_2D_ARRAY else "2"
        call = "img_%s%s(s%d, %s, %s, %s" % (kind, suffix, sbase, width, height, ", ".join(coords))
        if kind == "gather":
            chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
            for k in range(4):
                self.vw(f["vdst"] + k, "%s, %du, %du)" % (call, chan, k))
            return
        for slot, k in enumerate([c for c in range(4) if (f["dmask"] >> c) & 1]):
            self.vw(f["vdst"] + slot, "%s, %du)" % (call, k))

    def image_store(self, ins):
        f = ins.fields
        if self.gpu is not None:
            self.gpu_image_store(ins)
            return
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        if f["a16"]:
            raise Unsupported("image_a16_array", ins.offset)
        sbase = f["srsrc"]
        width = "(s%d & 0x3FFFu) + 1u" % (sbase + 2)
        height = "((s%d >> 16) & 0x3FFFu) + 1u" % (sbase + 2)
        regs = self.image_coords(f, 3 if f["dim"] == IMAGE_DIM_2D_ARRAY else 2)
        if f["dim"] == IMAGE_DIM_2D_ARRAY:
            call = "img_addr3(s%d, %s, %s, %s, %s, %s" % (sbase, width, height, regs[2], regs[0], regs[1])
        else:
            call = "img_addr2(s%d, %s, %s, %s, %s" % (sbase, width, height, regs[0], regs[1])
        if self.predicated:
            self.body.append("    if (%s) {" % self.exec_test())
        for slot, k in enumerate([c for c in range(4) if (f["dmask"] >> c) & 1]):
            self.body.append("    _st(%s, %du), %s);" % (call, k, self.v(f["vdst"] + slot)))
        if self.predicated:
            self.body.append("    }")

    def gpu_require(self, reg, ins):
        slot = self.table.get(reg)
        if slot is None:
            raise Unsupported("gpu_s%d_unbound" % reg, ins.offset)
        return self.gpu["slots"][slot]

    def gpu_dims(self, entry, array, tag, ins):
        dim = "arr" if array else "2d"
        known = self.image_dims.setdefault(entry["slot"], dim)
        if known != dim:
            raise Unsupported("gpu_slot_%d_mixed_dim" % entry["slot"], ins.offset)
        name = gpu_bindings.resource_name(entry)
        w, h = "gw%d" % tag, "gh%d" % tag
        if array:
            self.body.append("    uint %s, %s, %s;" % (w, h, "ge%d" % tag))
            self.body.append("    %s.GetDimensions(%s, %s, %s);" % (name, w, h, "ge%d" % tag))
        else:
            self.body.append("    uint %s, %s;" % (w, h))
            self.body.append("    %s.GetDimensions(%s, %s);" % (name, w, h))
        return w, h

    def gpu_texel(self, entry, array, x, y, z):
        name = gpu_bindings.resource_name(entry)
        if entry["kind"] == "uav":
            return "%s[%s]" % (name, "int3(%s, %s, %s)" % (x, y, z) if array else "int2(%s, %s)" % (x, y))
        return "%s.Load(%s)" % (name, "int4(%s, %s, %s, 0)" % (x, y, z) if array else "int3(%s, %s, 0)" % (x, y))

    def gpu_smem(self, name, f, count, soff, ins):
        if name.startswith("s_buffer_load"):
            entry = self.gpu_require(f["sbase"], ins)
            if entry["kind"] != "cbv":
                raise Unsupported("gpu_sbuffer_%s" % entry["kind"], ins.offset)
            if soff != "0u":
                raise Unsupported("gpu_sbuffer_soffset", ins.offset)
            base = f["offset"] >> 2
            self.cbv_extent[entry["slot"]] = max(self.cbv_extent.get(entry["slot"], 0), base + count)
            for k in range(count):
                self.body.append("    s%d = _pick(%s[%du], %du);"
                                 % (f["sdst"] + k, gpu_bindings.buffer_name(entry), (base + k) >> 2, (base + k) & 3))
                self.sgpr_written.add(f["sdst"] + k)
            return
        if f["sbase"] != self.gpu["table_sgpr"]:
            raise Unsupported("gpu_sload_s%d" % f["sbase"], ins.offset)
        if soff != "0u":
            raise Unsupported("gpu_sload_soffset", ins.offset)
        if f["offset"] % gpu_bindings.SLOT_BYTES:
            raise Unsupported("gpu_sload_unaligned", ins.offset)
        slot = f["offset"] // gpu_bindings.SLOT_BYTES
        if slot not in self.gpu["slots"]:
            raise Unsupported("gpu_slot_%d_unplanned" % slot, ins.offset)
        self.table[f["sdst"]] = slot

    def gpu_coords(self, f, array, ins):
        lead = self.image_lead(f, ins)
        if f["a16"]:
            if array:
                raise Unsupported("image_a16_array", self.offset)
            self.temps += 1
            packed = "k%d" % self.temps
            self.body.append("    uint %s = %s;" % (packed, self.v(f["vaddr"])))
            return "f16tof32(%s & 0xFFFFu)" % packed, "f16tof32(%s >> 16)" % packed, None
        regs = self.image_coords(f, 3 if array else 2, lead)
        return "f(%s)" % regs[0], "f(%s)" % regs[1], ("img_int(f(%s))" % regs[2]) if array else None

    def gpu_image(self, ins):
        f = ins.fields
        kind = IMAGE_OPS.get(ins.name)
        if kind is None:
            raise Unsupported(ins.name, ins.offset)
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        array = f["dim"] == IMAGE_DIM_2D_ARRAY
        entry = self.gpu_require(f["srsrc"], ins)
        if entry["kind"] == "cbv":
            raise Unsupported("image_on_cbv_slot", ins.offset)
        self.temps += 1
        n = self.temps
        w, h = self.gpu_dims(entry, array, n, ins)
        s, t, z = self.gpu_coords(f, array, ins)
        load = lambda x, y: self.gpu_texel(entry, array, x, y, z if z is not None else "0")
        self.body.append("    float gu%d = %s * f(%s) - 0.5;" % (n, s, w))
        self.body.append("    float gv%d = %s * f(%s) - 0.5;" % (n, t, h))
        if kind == "gather":
            if bin(f["dmask"]).count("1") != 1:
                raise Unsupported("image_gather_dmask", ins.offset)
            chan = (f["dmask"] & -f["dmask"]).bit_length() - 1
            for k in range(4):
                self.body.append("    int xi%d_%d = img_int(img_floor(gu%d)) + (int)(%du & 1u);" % (n, k, n, k))
                self.body.append("    int yi%d_%d = img_int(img_floor(gv%d)) + (int)(%du >> 1);" % (n, k, n, k))
                self.body.append("    uint4 g%d_%d = %s;" % (n, k, load("img_clamp(xi%d_%d, %s)" % (n, k, w), "img_clamp(yi%d_%d, %s)" % (n, k, h))))
                self.vw(f["vdst"] + k, "_pick(g%d_%d, %du)" % (n, k, chan))
            return
        self.body.append("    float gfu%d = img_floor(gu%d);" % (n, n))
        self.body.append("    float gfv%d = img_floor(gv%d);" % (n, n))
        if kind == "sample":
            taps = (("00", "img_clamp(img_int(gfu%d), %s)" % (n, w), "img_clamp(img_int(gfv%d), %s)" % (n, h)),
                    ("10", "img_clamp(img_int(gfu%d + 1.0), %s)" % (n, w), "img_clamp(img_int(gfv%d), %s)" % (n, h)),
                    ("01", "img_clamp(img_int(gfu%d), %s)" % (n, w), "img_clamp(img_int(gfv%d + 1.0), %s)" % (n, h)),
                    ("11", "img_clamp(img_int(gfu%d + 1.0), %s)" % (n, w), "img_clamp(img_int(gfv%d + 1.0), %s)" % (n, h)))
            for tag, xe, ye in taps:
                self.body.append("    uint4 t%s%d = %s;" % (tag, n, load(xe, ye)))
            for slot, k in enumerate([c for c in range(4) if (f["dmask"] >> c) & 1]):
                self.vw(f["vdst"] + slot, "img_sample4(t00%d, t10%d, t01%d, t11%d, gu%d - gfu%d, gv%d - gfv%d, %du)"
                        % (n, n, n, n, n, n, n, n, k))
            return
        self.body.append("    uint4 l%d = %s;" % (n, load("img_clamp(img_int(%s), %s)" % (s, w), "img_clamp(img_int(%s), %s)" % (t, h))))
        for slot, k in enumerate([c for c in range(4) if (f["dmask"] >> c) & 1]):
            self.vw(f["vdst"] + slot, "_pick(l%d, %du)" % (n, k))

    def gpu_image_store(self, ins):
        f = ins.fields
        if f["dim"] not in (IMAGE_DIM_2D, IMAGE_DIM_2D_ARRAY):
            raise Unsupported("image_dim_%d" % f["dim"], ins.offset)
        if f["tfe"] or f["lwe"]:
            raise Unsupported("image_%s" % ("tfe" if f["tfe"] else "lwe"), ins.offset)
        if f["dmask"] == 0:
            raise Unsupported("image_dmask_0", ins.offset)
        if f["a16"]:
            raise Unsupported("image_a16_array", ins.offset)
        array = f["dim"] == IMAGE_DIM_2D_ARRAY
        entry = self.gpu_require(f["srsrc"], ins)
        if entry["kind"] != "uav":
            raise Unsupported("image_store_on_%s" % entry["kind"], ins.offset)
        dim = "arr" if array else "2d"
        if self.image_dims.setdefault(entry["slot"], dim) != dim:
            raise Unsupported("gpu_slot_%d_mixed_dim" % entry["slot"], ins.offset)
        self.temps += 1
        n = self.temps
        regs = self.image_coords(f, 3 if array else 2)
        index = "int3(%s, %s, %s)" % (regs[0], regs[1], ("int(%s)" % regs[2]) if array else "0") if array \
            else "int2(int(%s), int(%s))" % (regs[0], regs[1])
        name = gpu_bindings.resource_name(entry)
        self.body.append("    uint4 gt%d = %s[%s];" % (n, name, index))
        for slot, k in enumerate([c for c in range(4) if (f["dmask"] >> c) & 1]):
            self.body.append("    gt%d = _set(gt%d, %du, v%d);" % (n, n, k, f["vdst"] + slot))
        self.body.append("    %s[%s] = gt%d;" % (name, index, n))

    def ds(self, ins):
        f = ins.fields
        n = ins.name
        if f["gds"]:
            raise Unsupported("ds_gds", ins.offset)
        addr = self.v(f["vaddr"])
        if n == "ds_write_b32":
            if self.predicated:
                self.body.append("    if (%s) {" % self.exec_test())
            self.body.append("    _sts(%s + 0x%Xu, %s);" % (addr, f["offset0"], self.v(f["data0"])))
            if self.predicated:
                self.body.append("    }")
            return
        if n in ("ds_write2_b32", "ds_write2st64_b32"):
            scale = 4 if n == "ds_write2_b32" else 8
            if self.predicated:
                self.body.append("    if (%s) {" % self.exec_test())
            self.body.append("    _sts(%s + 0x%Xu, %s);" % (addr, scale * f["offset0"], self.v(f["data0"])))
            self.body.append("    _sts(%s + 0x%Xu, %s);" % (addr, scale * f["offset1"], self.v(f["data1"])))
            if self.predicated:
                self.body.append("    }")
            return
        if n in ("ds_add_u32", "ds_or_b32", "ds_add_rtn_u32"):
            if self.predicated:
                self.body.append("    if (%s) {" % self.exec_test())
            self.temps += 1
            t = "c%da" % self.temps
            self.body.append("    uint %s = _lds(%s + 0x%Xu);" % (t, addr, f["offset0"]))
            self.body.append("    _sts(%s + 0x%Xu, %s %s %s);" % (addr, f["offset0"], t, "+" if n.startswith("ds_add") else "|", self.v(f["data0"])))
            if n == "ds_add_rtn_u32":
                self.vw(f["vdst"], t)
            if self.predicated:
                self.body.append("    }")
            return
        if n == "ds_read_b32":
            self.vw(f["vdst"], "_lds(%s + 0x%Xu)" % (addr, f["offset0"]))
            return
        if n == "ds_swizzle_b32":
            self.swizzle(ins)
            return
        if n == "ds_read2_b32":
            self.vw(f["vdst"], "_lds(%s + 0x%Xu)" % (addr, 4 * f["offset0"]))
            self.vw(f["vdst"] + 1, "_lds(%s + 0x%Xu)" % (addr, 4 * f["offset1"]))
            return
        raise Unsupported("%s_%s" % (ins.format, n), ins.offset)
