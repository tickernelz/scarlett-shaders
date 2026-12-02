Commands and numbers for the depth-export and per-lane EXEC model (DESIGN.md section 19).

All commands run from a checkout of this repository with DXC_DIR set to a DXC v1.9
directory and RPF_PATH pointing at the console build's shaders.rpf.

  python3 blocker_census.py "$RPF_PATH" --docs <dir> --workdir <dir> --jobs 8 --lanes 8

coverage_before.json is that run on main 1c0f813, coverage_after.json on the commit that
added this directory. Summary lines, before then after:

  lift_clean 1743 -> 2683
  compiles 1738 -> 2322
  equivalent 1729 -> 1746 (equivalent_checked 1729 -> 1746, 0 not equivalent)

  python3 measure.py "$RPF_PATH" --stage PS --count 100 --lanes 16 --workdir <dir> --out <json>

ps_before.json on main 1c0f813, ps_after.json on this commit:

  compiles 14 -> 17, equivalent 14 -> 14, 3 records compile but are not checked
  (their only export is predicated off under the seeded inputs, so the ISA reference
  produces no export to compare)

  python3 vectors.py

vectors.txt is that run on this commit: decoder 60/60, scc 10,752/10,752, per-op
4,411/4,411, programs, pair_ops, exec_ops, texture and mtbuf models all fail=0.
