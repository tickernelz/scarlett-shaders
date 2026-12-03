"""Stage-1 baseline: lift the first N shader records, compile with DXC, validate with dxv, compare against the CPU ISA reference."""
import argparse
import collections
import hashlib
import json
import mmap
import os
import subprocess
import sys
import time

import evaluate
import rpf9_shaders
import lift

DXC = os.environ.get("DXC_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "dxc")


def compile_and_validate(hlsl, stage, workdir, tag, rootsig=None):
    profile = {"VS": "vs_6_0", "PS": "ps_6_0", "CS": "cs_6_0", "GS": "gs_6_0", "MS": "vs_6_0"}.get(stage)
    if profile is None:
        return "no_profile", "no DXC profile for stage %s" % stage
    hlsl_path = os.path.join(workdir, tag + ".hlsl")
    dxil_path = os.path.join(workdir, tag + ".dxil")
    with open(hlsl_path, "w") as fp:
        fp.write(hlsl)
    command = [os.path.join(DXC, "bin", "dxc"), "-T", profile, "-E", "main", "-Gis", "-Fo", dxil_path]
    if rootsig is not None:
        command += ["-setrootsignature", rootsig]
    p = subprocess.run(command + [hlsl_path], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        os.remove(hlsl_path)
        return "dxc_error", (p.stdout + p.stderr).strip().splitlines()[0][:200]
    v = subprocess.run([os.path.join(DXC, "bin", "dxv"), dxil_path], capture_output=True, text=True, timeout=120)
    os.remove(hlsl_path)
    os.remove(dxil_path)
    if v.returncode != 0:
        return "dxv_reject", (v.stdout + v.stderr).strip().splitlines()[0][:200]
    return "valid", (v.stdout + v.stderr).strip().splitlines()[0][:200]


def equivalence(code, stage, lanes, sig=None):
    if stage == "cs":
        return equivalence_cs(code, sig)
    if lanes <= 0:
        return None, ""
    try:
        lifter, ins = lift.lift_function(code, stage, sig)
        text = lifter.render()
    except lift.Unsupported:
        return None, ""
    targets = set(lifter.exports)
    bad = 0
    checked = 0
    first = ""
    key = None if stage in ("vs", "ms") else 0
    ps_ena = (sig or {}).get("ps_input_ena") if stage == "ps" else None
    vs_fetch = evaluate.vs_fetch_writes((sig or {}).get("in")) if stage == "vs" else None
    wave32 = (sig or {}).get("wave32")
    states = []
    try:
        for lane in range(lanes):
            st = evaluate.Isa(ins, lane, key, ps_ena=ps_ena, vs_fetch=vs_fetch, stage=stage, wave32=wave32)
            states.append(st)
            isa = st.run()
            hl = evaluate.render_env(text, lane, ps_ena=ps_ena)
            hl_discard = bool(hl.get("@discard"))
            if hl_discard:
                hl = {}
            if stage == "ps" and not st.valid:
                checked += 1
                if not hl_discard:
                    if bad == 0:
                        first = "lane=%d valid isa=0 hlsl=1 exports=%s" % (lane, sorted(hl))
                    bad += 1
                continue
            for tgt in isa:
                for k in range(4):
                    want = isa[tgt][k]
                    if want is None:
                        continue
                    got = hl.get(tgt, [None] * 4)[k]
                    got_bits = evaluate.bits(got) if isinstance(got, float) else got
                    checked += 1
                    if not evaluate.same_bits(want, got_bits):
                        if bad == 0:
                            first = "lane=%d %s.%s isa=%s hlsl=%s" % (lane, tgt, "xyzw"[k], "%08x" % (want or 0), "%08x" % (got_bits or 0))
                        bad += 1
    except lift.Unsupported as e:
        return None, "refused: " + e.op
    divergent = evaluate.branch_divergence(states)
    if divergent:
        return None, "refused: live lanes take different sides at 0x%x" % divergent[0]
    if not targets:
        return None, ""
    if checked == 0:
        return None, "no writes"
    return (bad == 0), ("components=%d mismatch=%d %s" % (checked, bad, first)).strip()



def equivalence_cs(code, sig):
    numthreads = tuple((sig or {}).get("numthreads") or (8, 8, 1))
    try:
        lifter, ins = lift.lift_function(code, "cs", sig)
        text = lifter.render()
        layout = lift.cs_layout((sig or {}).get("rsrc2"))
    except lift.Unsupported as e:
        return None, "refused: " + e.op
    checked = bad = 0
    first = ""
    try:
        for gid in ((0, 0, 0), (1, 0, 2)):
            isa_mem, isa_lds = evaluate.Mem(), evaluate.Lds()
            states = evaluate.cs_workgroup(ins, numthreads, gid, isa_mem, isa_lds, layout=layout,
                                           wave32=(sig or {}).get("wave32"))
            divergent = evaluate.branch_divergence(states)
            if divergent:
                return None, "refused: live lanes take different sides at 0x%x" % divergent[0]
            hl_mem, hl_lds = evaluate.Mem(), evaluate.Lds()
            evaluate.run_hlsl_cs(text, numthreads, gid, 0, hl_mem, hl_lds, layout=layout)
            for kind, want_map, got_map in (("mem", isa_mem.w, hl_mem.w), ("lds", isa_lds.w, hl_lds.w)):
                for k in sorted(set(want_map) | set(got_map)):
                    checked += 1
                    want = want_map.get(k, 0)
                    got = got_map.get(k, 0)
                    if not evaluate.same_bits(want, got):
                        bad += 1
                        if not first:
                            first = "%s[0x%x] isa=%08x hlsl=%08x" % (kind, k, want & 0xFFFFFFFF, got & 0xFFFFFFFF)
    except lift.Unsupported as e:
        return None, "refused: " + e.op
    if checked == 0:
        return None, "no writes"
    return (bad == 0), ("words=%d mismatch=%d %s" % (checked, bad, first)).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rpf")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-hlsl", action="store_true")
    ap.add_argument("--lanes", type=int, default=8, help="CPU equivalence lanes per lifted record (0 = skip)")
    ap.add_argument("--stage", default="", help="only records of this stage (PS, VS, MS, CS, GS)")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    with open(args.rpf, "rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    records = rpf9_shaders.scan(mm)
    rows = []
    tally = collections.Counter()
    reasons = collections.Counter()
    total_ms = 0.0
    for i, rec in enumerate(records):
        if len(rows) >= args.count:
            break
        dxbc = rpf9_shaders.inflate_record(mm, rec[3], rec[4], rec[5])
        stage_id, stages = rpf9_shaders.dxil_stages(dxbc)
        stage = rpf9_shaders.STAGE_ID.get(stage_id, "UNK")
        if args.stage and stage != args.stage:
            continue
        sha = hashlib.sha256(dxbc).hexdigest()
        row = {"index": i, "name": rec[1].decode(), "stage": stage, "sha256": sha[:16], "hw_stages": len(stages)}
        t0 = time.perf_counter()
        try:
            sig = lift.record_signature(dxbc, stage, stages[0]["fssm"])
            lifter, ins = lift.lift_function(stages[0]["code"], stage.lower(), sig)
            hlsl = lifter.render()
            ms = (time.perf_counter() - t0) * 1000.0
            row.update({"instructions": len(ins), "lift_ms": round(ms, 3)})
            total_ms += ms
            if args.keep_hlsl:
                with open(os.path.join(args.workdir, "%04d_keep.hlsl" % i), "w") as fp:
                    fp.write(hlsl)
            status, detail = compile_and_validate(hlsl, stage, args.workdir, "%04d" % i)
            row.update({"status": status, "detail": detail})
            row["equivalent"], row["equiv_detail"] = equivalence(stages[0]["code"], stage.lower(), args.lanes, sig)
        except lift.Unsupported as e:
            ms = (time.perf_counter() - t0) * 1000.0
            total_ms += ms
            row.update({"instructions": None, "lift_ms": round(ms, 3), "status": "unsupported",
                        "detail": "%s@%d" % (e.op, e.offset), "equivalent": None})
            reasons[e.op] += 1
        except Exception as e:
            row.update({"status": "lifter_error", "detail": "%s: %s" % (type(e).__name__, str(e)[:160]), "equivalent": None})
        tally[row["status"]] += 1
        rows.append(row)
    n = len(rows)
    summary = {
        "records": n,
        "lifted_to_hlsl": n - tally["unsupported"] - tally["lifter_error"],
        "validator_pass": tally["valid"],
        "dxc_error": tally["dxc_error"],
        "dxv_reject": tally["dxv_reject"],
        "unsupported": tally["unsupported"],
        "lifter_error": tally["lifter_error"],
        "no_profile": tally["no_profile"],
        "validator_pass_pct": round(100.0 * tally["valid"] / max(1, n), 2),
        "compiles": tally["valid"],
        "equivalent_cpu": sum(1 for r in rows if r.get("equivalent") is True),
        "equivalent_checked": sum(1 for r in rows if r.get("equivalent") is not None),
        "lift_ms_total": round(total_ms, 1),
        "lift_ms_per_record": round(total_ms / max(1, n), 3),
        "unsupported_reasons": reasons.most_common(40),
        "label": "compiles = dxc+dxv; equivalent_cpu = ISA reference vs lifted HLSL on the CPU (no GPU readback)",
    }
    with open(args.out, "w") as fp:
        json.dump({"summary": summary, "rows": rows}, fp, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
