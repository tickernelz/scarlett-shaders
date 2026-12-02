"""Linked entry: the lifted body wrapped in the record's own ISG1/OSG1 layout, so separately lifted VS and PS link."""

from .tables import Unsupported

INTERP = {0: "", 1: "nointerpolation ", 2: "", 3: "centroid ", 4: "noperspective ", 5: "noperspective centroid ",
          6: "sample ", 7: "noperspective sample "}
SCALAR = {"float4": "float", "uint4": "uint", "int4": "int", "type_4": "uint16_t", "type_5": "int16_t",
          "type_6": "float16_t"}
MIN_PRECISION = {1: "min16float", 2: "min10float", 4: "min16int", 5: "min16uint"}
FLOATS = ("float", "float16_t", "min16float", "min10float")
SIGNED = ("int", "int16_t", "min16int")
INDEXED_SV = ("SV_CLIPDISTANCE", "SV_CULLDISTANCE", "SV_TARGET")


def semantic_text(name, index):
    if name.upper().startswith("SV_") and name.upper() not in INDEXED_SV:
        return name
    return "%s%d" % (name, index)


def declarations(sig, side):
    """PSV0 declarations of one side, typed from ISG1/OSG1; declared in this order DXC packs the original registers."""
    psv = sig.get("psv")
    if not psv:
        raise Unsupported("psv0_missing", 0)
    typed = {(e["semantic"].upper(), e["index"]): e for e in sig.get(side) or []}
    out = []
    for n, d in enumerate(psv[side]):
        first = d["indexes"][0] if d["indexes"] else 0
        if d["indexes"] != list(range(first, first + d["rows"])):
            raise Unsupported("sig_%s_indexes_not_consecutive" % d["semantic"], 0)
        e = typed.get((d["semantic"].upper(), first))
        if e is None:
            raise Unsupported("psv_%s%d_not_in_signature" % (d["semantic"], first), 0)
        if e["type"] in ("float4", "uint4", "int4") and e.get("min_precision"):
            scalar = MIN_PRECISION.get(e["min_precision"])
        else:
            scalar = SCALAR.get(e["type"])
        if scalar is None or d["interp"] not in INTERP or not 1 <= d["cols"] <= 4:
            raise Unsupported("sig_%s_type_%s_interp_%d" % (d["semantic"], e["type"], d["interp"]), 0)
        out.append({"var": "sig%d" % n, "scalar": scalar, "rows": d["rows"], "row": d["row"], "cols": d["cols"],
                    "col": d["col"], "sem": semantic_text(d["semantic"], first), "interp": INTERP[d["interp"]],
                    "system": d["kind"] != 0})
    return out


def declare(d):
    kind = d["scalar"] + (str(d["cols"]) if d["cols"] > 1 else "")
    rows = "[%d]" % d["rows"] if d["rows"] > 1 else ""
    return "%s%s %s%s : %s" % (d["interp"], kind, d["var"], rows, d["sem"])


def slot(decls, register, chan):
    for d in decls:
        if d["system"]:
            continue
        if d["row"] <= register < d["row"] + d["rows"] and d["col"] <= chan < d["col"] + d["cols"]:
            ref = d["var"] + ("[%d]" % (register - d["row"]) if d["rows"] > 1 else "")
            return d, ref, chan - d["col"]
    return None, None, None


def to_float(d, ref, comp):
    expr = ref + ("." + "xyzw"[comp] if d["cols"] > 1 else "")
    return "(float)(%s)" % expr if d["scalar"] in FLOATS else "asfloat((uint)(%s))" % expr


def from_float(scalar, value):
    if scalar in FLOATS:
        return "(%s)(%s)" % (scalar, value)
    return "(%s)%s(%s)" % (scalar, "asint" if scalar in SIGNED else "asuint", value)


def groups(elements):
    regs = []
    for e in elements or []:
        if not e["system"] and e["register"] not in regs:
            regs.append(e["register"])
    return regs


def param_name(param):
    return param.split(":")[0].split()[-1]


class LinkageOps(object):
    def render_linked(self, entry_name="main"):
        body = self.render("lifted")
        args = ", ".join(param_name(p) for p in self.entry_params)
        if self.stage == "vs":
            return body + "\n" + self.linked_vs(entry_name, args)
        return body + "\n" + self.linked_ps(entry_name, args)

    def linked_vs(self, entry_name, args):
        decls = declarations(self.sig, "out")
        regs = groups(self.sig_out)
        lines = ["struct VSSig { %s };" % " ".join(declare(d) + ";" for d in decls),
                 "VSSig %s(%s) {" % (entry_name, ", ".join(self.entry_params)),
                 "    VSOut o = lifted(%s);" % args,
                 "    VSSig s = (VSSig)0;"]
        for tgt in sorted(self.exports):
            if tgt == "pos0":
                pos = [d for d in decls if d["sem"].upper() == "SV_POSITION"]
                if not pos:
                    raise Unsupported("exp_pos0_not_in_OSG1", 0)
                lines.append("    s.%s = o.pos0;" % pos[0]["var"])
                continue
            if not tgt.startswith("param"):
                raise Unsupported("exp_%s_not_linkable" % tgt, 0)
            n = int(tgt[5:])
            if n >= len(regs):
                continue
            lines.extend(self.linked_row(decls, regs[n], "o.%s" % tgt))
        lines.append("    return s;")
        lines.append("}")
        return "\n".join(lines)

    def linked_row(self, decls, register, source):
        out = []
        for d in decls:
            if d["system"] or not d["row"] <= register < d["row"] + d["rows"]:
                continue
            comps = [from_float(d["scalar"], "%s.%s" % (source, "xyzw"[d["col"] + k])) for k in range(d["cols"])]
            ref = d["var"] + ("[%d]" % (register - d["row"]) if d["rows"] > 1 else "")
            kind = d["scalar"] + (str(d["cols"]) if d["cols"] > 1 else "")
            out.append("    s.%s = %s(%s);" % (ref, kind if d["cols"] > 1 else "", ", ".join(comps)))
        return out

    def linked_ps(self, entry_name, args):
        decls = declarations(self.sig, "in")
        params = [declare(d) for d in decls]
        lines = []
        for p in self.entry_params:
            name = param_name(p)
            if name == "svpos":
                pos = [d for d in decls if d["sem"].upper() == "SV_POSITION"]
                if not pos:
                    raise Unsupported("ps_position_not_in_ISG1", 0)
                lines.append("    float4 svpos = %s;" % pos[0]["var"])
            elif name == "isfront":
                face = [d for d in decls if d["sem"].upper() == "SV_ISFRONTFACE"]
                if face:
                    lines.append("    bool isfront = %s != 0;" % face[0]["var"])
                else:
                    params.append("bool isfront : SV_IsFrontFace")
            elif name.startswith("in"):
                if int(name[2:]) >= len(self.sig_regs):
                    raise Unsupported("ps_%s_not_in_ISG1" % name, 0)
                register = self.sig_regs[int(name[2:])]["register"]
                comps = []
                for chan in range(4):
                    d, ref, comp = slot(decls, register, chan)
                    comps.append(to_float(d, ref, comp) if d else "0.0")
                lines.append("    float4 %s = float4(%s);" % (name, ", ".join(comps)))
            else:
                raise Unsupported("ps_param_%s_not_linkable" % name, 0)
        return "\n".join(["PSOut %s(%s) {" % (entry_name, ", ".join(params))] + lines +
                         ["    return lifted(%s);" % args, "}"])
