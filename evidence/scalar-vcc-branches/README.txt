Commands and numbers for the scalar VCC/EXEC branch model (DESIGN.md section 20).

All commands run from a checkout of this repository with DXC_DIR set to a DXC directory
and the shaders.rpf path passed as the argument.

  python3 blocker_census.py "$RPF_PATH" --docs <dir> --workdir <dir> --jobs 4 --lanes 8

coverage_before.json is that run on ae5ab38, coverage_after.json on the commit that added
this directory. Summary lines, before then after:

  lift_clean       2691 -> 2700
  compiles         2684 -> 2700
  equivalent       2479 -> 2490 of 2490 checked, 0 not equivalent
  classes           239 -> 234
  not checked       205 -> 210 (4 new: data-dependent loops that never leave the synthetic
                    input set, so the reference interpreter hits isa_branch_loop)
  wall time       170.6 s -> 187.2 s

The class table loses s_cbranch_vccnz (19,646 blocked records), s_cbranch_vccz (7,564),
operand-vcc_hi (3), operand-exec_hi (12) and "dxc: use of undeclared identifier '*'" (7).
Of the 19,646 + 7,564 records that carried a VCC-branch blocker, 9 had it as their only
blocker and now lift; the other seven new compiles were lift-clean records whose only
remaining blocker was the missing graphics 2D-array image helpers.

  python3 vectors.py

vectors.txt is that run on this commit: decoder 67/67, scc_expr 10,752/10,752, per-op
4,411/4,411, programs, pair_ops, exec_ops, vcc_branch_ops (12 rows), texture and mtbuf
models all fail=0.

  python3 fail_before.py            (in a worktree of ae5ab38, file copied there)
  python3 run_vcc.py                (in a worktree of f366853, vectors_exec.py copied there)

fail_before.txt is that run: on ae5ab38 the vccnz program is refused (Unsupported:
s_cbranch_vccnz at byte 12), and the execz program lifts but exports 0x1 on all lanes
instead of the seeded value 0xcdd392c8. On f366853 the two decode rows report the phantom
sdst (`vopc decoded a phantom sdst: {'op': 1, 'sdst': 4, ...}`) and the value probe shows
the compare writing s4: v_cndmask_b32 exports 0x0 (want 0x3f800000) and the vccz program
exports 0x3f800000 (want 0x40000000), with the ISA and the HLSL agreeing on both.
