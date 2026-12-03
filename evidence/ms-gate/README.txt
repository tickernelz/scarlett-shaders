MS gate on the RX 6800 XT (vkd3d-proton under Wine), 2026-12-03.

All commands from the repository root, <rpf> = /mnt/d/Games/GTAVI-xbox/games/GTA6.Xbox.v1.0.2.1/shaders.rpf,
DXC_DIR tools/dxc.

  python3 gpu/parity_run.py prepare <rpf> --count 167 --stage MS --path-prefix Z: --dir <d> --denorm flush
    21 lifted, 79 unsupported, 42 jobs, 63 vertices.  run.json records denorm=flush.
  wine ./parity_gpu.exe --jobs <d>/jobs.txt --indices <d>/indices.bin --mem <d>/mem.bin --out-dir <d>/so
    "pgpu: done jobs=42 failed=0"; the output buffer is filled with 0xCDCDCDCD first, so a job fails
    when any word is left unwritten (0 here).
  python3 gpu/parity_run.py compare <rpf> --dir <d> --denorm flush
    plain 21/21 and Gis 21/21, 0 mismatched of the 16,632 words the device wrote
    (parity_denorm_flush.json, copied to parity_flush.json). The file is
    {"denorm", "denorm_recorded", "default_words_mode", "results"}, and the name carries the mode;
    --default-words skip writes parity_denorm_<mode>_defaultskip.json instead of overwriting it.
    Exit code: 0 when every compared word matches; 1 when any row has a mismatch or a
    default_mismatch, when a lifted variant has no readback or no DXIL, and when no variant is
    ok at all (records 0, pass 0); 2 for the guards below. Without the last three rules a
    crashed or timed-out device run leaves no .bin and the gate still reports success.
    gpu/run.sh runs both gates through gate(), keeps the largest code, and exits with it after
    the diagnostic lines; those (--mem-offset, --nudge) run through control(), which prints the
    code and never aborts.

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
  63 vertices x 66 targets x 4 words = 16,632 words (21 records, 2 to 6 target slots each,
  66 in total). compare checks all of them: the 1,019 words the records
  export (624 of them NaN on both sides, where same_word can never fail, so 395 decidable)
  plus the 15,613 words it does not export, where it expects the declared default 0. The rule
  is --default-words expect (default); --default-words skip restores the exported-only
  comparison. The three ratios stay separate so no meaning shifts: coverage = checked/written
  (1.0), coverage_exported = exported/written (0.0613), coverage_decidable = exported decidable
  /written (0.0237, the arithmetic coverage). Measured before the rule: only 1,019 of 16,632
  words were checked (6.13%) and all 15,613 skipped words were exactly 0x00000000 on the
  device. Every row carries "words", "default_words", "written", "nan_both", "decidable",
  "mismatch" and "default_mismatch"; "checked" (words + default_words) exists only in the
  summary, which also prints all three ratios.

Preserve mode:
  python3 gpu/parity_run.py prepare ... --denorm preserve, then compare --denorm preserve on that
  readback: plain 21/21 and Gis 21/21, 0 mismatched of 16,632 words (parity_preserve.json). With
  the gate's EXEC model a lane outside the record's mask contributes its declared default 0 in
  both modes, so the device run no longer separates flush from preserve; the mode is exercised by
  vectors.py --denorm preserve, which has a negative control per path.

Controls:
  - one bit flipped in the readback of record 46 (0046_plain.bin word 96): plain 20/21 with one
    mismatched word, Gis 21/21; the corrupt copy was deleted afterwards.
  - one bit flipped on a word the record does not export (0046_plain.bin word 1): plain 20/21
    with default_mismatch 1, Gis 21/21; restored, plain 21/21. The default rule can fail.
  - compare --denorm preserve against the flush directory: {"error": "denorm mode mismatch",
    "recorded": "flush", "run": "preserve"}, exit 2, no file written (guard.txt).
  - one ulp added to every compared word: compare --nudge 1 on the flush readback gives plain
    9/21 and Gis 9/21 with 361 mismatched words (first: vid=8 param0.x gpu=00000001
    isa=00000000 ulp=1). The other 34 decidable words are +-inf, which nudge_word keeps
    unchanged. With the tolerance applied (--nudge 1 --force-budget 1) the same readback passes
    21/21 with widest_ulp 1; --nudge 2 --force-budget 1 fails 361 words with widest_ulp 2
    (nudge.txt, parity_nudge*_budget1_denorm_flush.json).
  - exit code: the clean readback exits 0; the same readback with one bit flipped in word 96 of
    0046_plain.bin exits 1 and names the failing record; restoring the bit exits 0. Removing one
    `.bin` exits 1 with `no_readback` 1, and removing the whole `so` directory exits 1 with
    `records` 0 and `pass` 0, so neither a crashed nor a timed-out device run can pass the gate
    (exit.txt). Before these rules compare exited 0 in all four cases.

Other gates on the same tree:
  python3 vectors.py                                   every section fail=0, denorm fail=0
  python3 vectors.py --denorm preserve                 every section fail=0, denorm fail=0
  python3 -m unittest discover -s tests                89 tests OK, 1 skipped
  python3 measure.py <rpf> --count 100 --lanes 16 --workdir <w> --out <j>   compiles 38, equivalent 38/38
  python3 measure.py <rpf> --count 100 --lanes 16 --stage MS   compiles 21, equivalent 21/21
