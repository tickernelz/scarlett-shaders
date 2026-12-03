MS gate on the RX 6800 XT (vkd3d-proton under Wine), 2026-12-03.

All commands from the repository root, <rpf> = /mnt/d/Games/GTAVI-xbox/games/GTA6.Xbox.v1.0.2.1/shaders.rpf,
DXC_DIR tools/dxc.

  python3 gpu/parity_run.py prepare <rpf> --count 167 --stage MS --path-prefix Z: --dir <d> --denorm flush
    21 lifted, 79 unsupported, 42 jobs, 63 vertices.  run.json records denorm=flush.
  wine ./parity_gpu.exe --jobs <d>/jobs.txt --indices <d>/indices.bin --mem <d>/mem.bin --out-dir <d>/so
    "pgpu: done jobs=42 failed=0"; the output buffer is filled with 0xCDCDCDCD first, so a job fails
    when any word is left unwritten (0 here).
  python3 gpu/parity_run.py compare <rpf> --dir <d> --denorm flush
    plain 21/21 and Gis 21/21, 0 of 1,019 words mismatched (parity_denorm_flush.json,
    copied to parity_flush.json). The file is {"denorm", "denorm_recorded", "results"},
    and the default name carries the mode.

Readback provenance and the freshness rule:
  prepare saves the lift text it compiled from in <d>/hlsl/<row["hlsl"]>, and the DXIL the
  device ran comes from that text. compare therefore compares the text it renders now with
  the saved file, once per record, and refuses a mismatch: {"error": "stale readback", ...},
  exit 2, no parity file (stale.txt). No compiler runs in the check, and nothing is cached
  by file name, so a dir compared before and reused after a lifter change is still refused
  on every run (stale.txt records two runs).
  A readback prepared at 5f23651, before the merge, is refused 42 of 42 jobs; the gate below
  was re-run with a readback made at merge commit bb61e82.
  Cost: compare on the same dir takes 9.37 s with the check and 9.01 s on the code without
  it (framework 61e6306, same box), so the check costs about 0.36 s for 21 records.

Coverage of the comparator:
  each record writes 63 vertices x 3 targets x 4 words = 756 words (16,632 for 21 records).
  compare checks 1,019 of them, but 624 of those are NaN on both sides, where same_word can
  never fail, so only 395 words are decidable. Raw coverage is 6.13% and decidable coverage is
  2.37%. Two gaps stack: the EXEC gate leaves a lane outside the record's mask with no expected
  value (record 46 checks 48 words across 6 of its 63 vertices), and a NaN pair adds nothing on
  top of that. Nine of the 21 records (eight TransformSkin_PositionOnly and
  CascadeShadows_drawskinned_65459485) hold only NaN pairs, so their pass is vacuous. Every
  result row carries "words", "written", "nan_both" and "decidable", and the summary prints
  "coverage" and "coverage_decidable", so both ratios are auditable. At this coverage the
  device preserve control cannot separate flush from preserve; its own numbers are in the
  preserve section. Whether device coverage must be restored (expected value for inactive
  lanes) or vectors.py alone carries the mode is an open decision on the parent issue.

Preserve mode:
  python3 gpu/parity_run.py prepare ... --denorm preserve, then compare --denorm preserve on a readback
  whose DXIL sha256 is identical to the flush one: plain 21/21 and Gis 21/21, 0 words
  (parity_preserve.json). Under these seeds the 21 records do not reach a denormal arithmetic path,
  so preserve does not separate here; vectors.py --denorm preserve is where the mode is exercised.

Controls:
  - one bit flipped in the readback of record 46 (0046_plain.bin word 96): plain 20/21 with one
    mismatched word, Gis 21/21; the corrupt copy was deleted afterwards.
  - compare --denorm preserve against the flush directory: {"error": "denorm mode mismatch",
    "recorded": "flush", "run": "preserve"}, exit 2, no file written (guard.txt).
  - one ulp added to every compared word: compare --nudge 1 on the flush readback gives plain
    9/21 and Gis 9/21 with 361 mismatched words (first: vid=8 param0.x gpu=00000001
    isa=00000000 ulp=1). The other 34 decidable words are +-inf, which nudge_word keeps
    unchanged. With the tolerance applied (--nudge 1 --force-budget 1) the same readback passes
    21/21 with widest_ulp 1; --nudge 2 --force-budget 1 fails 361 words with widest_ulp 2
    (nudge.txt, parity_nudge*_budget1_denorm_flush.json).

Other gates on the same tree:
  python3 vectors.py                                   every section fail=0, denorm fail=0
  python3 vectors.py --denorm preserve                 every section fail=0, denorm fail=0
  python3 -m unittest discover -s tests                82 tests OK, 1 skipped
  python3 measure.py <rpf> --count 100 --lanes 16 --workdir <w> --out <j>   compiles 38, equivalent 38/38
  python3 measure.py <rpf> --count 100 --lanes 16 --stage MS   compiles 21, equivalent 21/21
