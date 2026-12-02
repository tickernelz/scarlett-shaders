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

Coverage of the comparator:
  each record writes 63 vertices x 3 targets x 4 words = 756 words (16,632 for 21 records),
  and compare checks 1,019 of them (6.1%). The gap is the EXEC gate in the reference: a lane
  outside the record's EXEC mask writes no register, so the ISA has no expected value and the
  word is skipped. Record 46 checks 48 words across 6 of 63 vertices. Every result row now
  carries "words" and "written", and the summary prints "coverage", so the ratio is auditable.
  At this coverage the device preserve control cannot separate flush from preserve; its own
  numbers are in the preserve section. Whether device coverage must be restored (expected
  value for inactive lanes) or vectors.py alone carries the mode is an open decision on the
  parent issue.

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
    9/21 and Gis 9/21 with 395 mismatched words (first: vid=8 pos0.x gpu=ff800001
    isa=ff800000); before this change the flag only renamed the output and moved nothing
    (nudge.txt).

Other gates on the same tree:
  python3 vectors.py                                   every section fail=0, denorm fail=0
  python3 vectors.py --denorm preserve                 every section fail=0, denorm fail=0
  python3 -m unittest discover -s tests                76 tests OK, 1 skipped
  python3 measure.py <rpf> --count 100 --lanes 16      compiles 38, equivalent 38/38
  python3 measure.py <rpf> --count 100 --lanes 16 --stage MS   compiles 21, equivalent 21/21
