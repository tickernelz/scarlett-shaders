MS gate on the RX 6800 XT (vkd3d-proton under Wine), 2026-12-03, branch zha8869-integration.

All commands from the repository root, <rpf> = /mnt/d/Games/GTAVI-xbox/games/GTA6.Xbox.v1.0.2.1/shaders.rpf,
DXC_DIR tools/dxc.

  python3 gpu/parity_run.py prepare <rpf> --count 167 --stage MS --path-prefix Z: --dir <d> --denorm flush
    21 lifted, 79 unsupported, 42 jobs, 63 vertices.  run.json records denorm=flush.
  wine ./parity_gpu.exe --jobs <d>/jobs.txt --indices <d>/indices.bin --mem <d>/mem.bin --out-dir <d>/so
    "pgpu: done jobs=42 failed=0"; the output buffer is filled with 0xCDCDCDCD first, so a job fails
    when any word is left unwritten (0 here).
  python3 gpu/parity_run.py compare <rpf> --dir <d> --denorm flush
    plain 21/21 and Gis 21/21, 0 of 1,019 words mismatched (parity_flush.json).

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

Other gates on the same tree:
  python3 vectors.py                                   every section fail=0, denorm fail=0
  python3 vectors.py --denorm preserve                 every section fail=0, denorm fail=0
  python3 -m unittest discover -s tests                76 tests OK, 1 skipped
  python3 measure.py <rpf> --count 100 --lanes 16      compiles 38, equivalent 38/38
  python3 measure.py <rpf> --count 100 --lanes 16 --stage MS   compiles 21, equivalent 21/21
