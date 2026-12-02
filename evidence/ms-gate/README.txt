MS gate, device run (2026-12-03), branch zha8744-b3 after the readback and denormal fixes.

All commands run from the repository root with <rpf> = /mnt/d/Games/GTAVI-xbox/games/GTA6.Xbox.v1.0.2.1/shaders.rpf,
DXC_DIR tools/dxc (dxc 1.9). The device is the RX 6800 XT through vkd3d-proton under Wine.

  python3 gpu/parity_run.py prepare <rpf> --count 167 --stage MS --path-prefix Z: --dir <d>
    21 MS records lift and validate (dxc vs_6_0 -Gis + dxv), 42 jobs (21 x plain/Gis), 63 vertices each.
  wine ./parity_gpu.exe --jobs <d>/jobs.txt --indices <d>/indices.bin --mem <d>/mem.bin --out-dir <d>/so
    "pgpu: done jobs=42 failed=0" (gpu.log); the output buffer is filled with 0xCDCDCDCD before the draw,
    so a job fails when any word is not written by the shader.
  python3 gpu/parity_run.py compare <rpf> --dir <d>
    before (zha8801-residual.md, same readback): plain 16/21 (13 words), Gis 15/21 (23 words), 6 records rejected needs_wave.
    after: plain 21/21, Gis 21/21, 0 of 11,151 words mismatched in each variant (parity.json). Two runs in a row both.
  python3 vectors.py; python3 -m unittest discover -s tests
    vectors 4476/4476, every section fail=0; 51 tests OK, 1 skipped.
  python3 measure.py <rpf> --count 100 --lanes 16 and --stage MS
    mixed compiles 32, equivalent 32/32; MS compiles 21, equivalent 21/21.

Negative controls
  - One bit flipped in the readback of record 46 (word 0, sign bit): compare reports plain 20/21 with one
    mismatched word in that record; the corrupted file was then restored and re-compared to 21/21.
  - compare --nudge and the mem window offset do not reach the oracle (vectors has no ulp_from_key/ulp_key
    and evaluate.mem_word is not the function the interpreter reads), so they are not valid controls here.

What the 6 rejections were
  1. Harness, not shader: the exporting geometry shader stored each component as a separate dword. On this
     stack the last 2-3 dwords of the third vertex of each primitive were never stored, so the readback
     compared uninitialised memory. Filled output buffer measurements: 41 of 1512 words unwritten
     (0075_Gis), 26 of 1260 (0127_plain), 43 of 1260 (0127_Gis). Writing each field with Store4 stores
     every word (0 of 42 jobs, 0 sentinel words). The previous register probe also passed
     stride_words = 16 * fields (160) instead of 4 * fields (40): 7755 of 10080 words were unwritten,
     so the register values recorded for the device (s0/s1/s2 = 0, s8 = 0, v8/v9 = 0) were never read.
     That invalidates the special-value-tail evidence in zha8801-residual.md.
  2. SP denormals: this device flushes SP operands and results to zero. Measured on the device with the
     readback above: asfloat(0x00000001) round-trips unchanged, * 2.0 gives 0x00000000,
     0x007fffff * 2.0 gives 0x00000000 (x + 0.0 and x * 1.0 are elided by DXC and keep the denormal).
     The ISA reference kept denormals through arithmetic, so a denormal multiplier times infinity was
     infinity in the reference and NaN on the device. Arithmetic in the reference and in the CPU
     evaluator now flushes SP denormals like the device (the console MODE default is flush in/out;
     still unverified on console hardware, see DESIGN.md).
  3. The fused multiply-add reference returned +0 for an exact zero result: 0.5 * -0.0 + -0.0 is -0.0
     on the device. The exact-rational evaluation now returns -0.0 when the product is a negative zero
     and the addend is a negative zero.
  4. vectors.py duplicated evaluate's f2i/f2u conversion helpers; the REF entries now use evaluate's,
     one definition, same values as before.

Measured and left unchanged
  DXIL float-to-uint/float-to-int conversions on this device give 0 for NaN and for negative inputs
  (measured: (uint)asfloat(0x7FC00000) = 0x00000000, (uint)(-1.0) = 0), while the ISA reference gives
  0xFFFFFFFF (u32) and 0x80000000 (i32 for NaN). No MS record exercises that case, so it cannot be
  decided here; the reference keeps the ISA values and the gate would report the difference if one did.

  The console denormal mode and float-to-integer conversion results remain unproven on console hardware.

Files
  prepare.json, jobs.txt, parity.json, gpu.log

  Preserve-denormal reference (negative control for the flush):
  vectors.py with the SP flush in _call and fma_ref removed, compared against this same readback:
    plain 18/21, Gis 18/21, 3 mismatched words, one each in the three TransformSkinEntityMask records.
    Record 46 still passes, so the flush and the fused signed-zero rule are separate causes.


Denormal mode is a parameter (ZHA-8869, 2026-12-03)
  The flush is no longer hardcoded: flushed/flush_denormal_bits/fma_float/sat/med3 and the Interp arithmetic take ftz, the
  environment builders take it, vectors _call/fma_ref take it, and prepare/compare take --denorm flush|preserve.
  rcp/rsq/sqrt/rcp_iflag and v_mul_legacy_f32 stay flushed in both modes because the compiled DXIL forces them, not MODE.

  One complete run per mode (prepare + device jobs + compare), 2026-12-03, 21 MS records each:
    python3 gpu/parity_run.py prepare <rpf> --count 167 --stage MS --path-prefix Z: --dir <d> --denorm M
      -> 21 lifted, 79 unsupported, 42 jobs, and <d>/run.json {"denorm": M, "stage": "MS", "count": 167, "vertices": 63}
    wine ./parity_gpu.exe --jobs <d>/jobs.txt --indices <d>/indices.bin --mem <d>/mem.bin --out-dir <d>/so
      -> "pgpu: done jobs=42 failed=0" in both directories
    python3 gpu/parity_run.py compare <rpf> --dir <d> --denorm M
      M=flush     plain 21/21, Gis 21/21, 0 of 11,151 words mismatched      (parity_flush.json)
      M=preserve  plain 18/21, Gis 18/21, 3 words in the three TransformSkinEntityMask records,
                  record 46 still passes                                    (parity_preserve.json)
  The ZHA-8862 readback (<d> from 2026-12-03 01:5x) gives the same four counts in both modes, so the preserve
  numbers are stable across two device runs; the negative control above is now a flag instead of edited code.
  The guard, measured: compare --denorm preserve against the flush directory ->
    {"error": "denorm mode mismatch", "recorded": "flush", "run": "preserve"}, exit 2, no file written.
  Both parity files hold {"denorm", "denorm_recorded", "results"}.

  Controls re-run after the change, same readback:
    one bit flipped in 0046_plain.bin (word 0, sign bit): plain 20/21 with one mismatched word, Gis 21/21;
    restored (sha256 04e6555e17c8cfd6...) -> plain 21/21 Gis 21/21.
    python3 vectors.py                     4476 op vectors, denorm fail=0, every section fail=0
    python3 vectors.py --denorm preserve   4476 op vectors, denorm fail=0, every section fail=0
    python3 -m unittest discover -s tests  60 tests OK, 1 skipped

  The paths that had neither a flush nor a vector now have both (saturate operand and result, exp2/log2 results, f16_rne
  operand, abs, Interp 0/0 -> NaN); vectors.py prints "denorm <name> flush=... noflush=...".
  Measured on the branch and on HEAD 716d2c0 with the same expressions (noflush = ftz off):
    case            HEAD 716d2c0   after ZHA-8869
    sat(1e-45)      00000001       00000000
    abs(-1e-45)     00000001       00000000
    exp2(-140)      00000200       00000000
    log2(1e-45)     ff800000       ff800000   (the input flush was already there; no word can differ)
    f16_rne(1e-45)  00000000       00000000   (every f32 denormal already rounds to f16 zero)
    0/0             ff800000       7fc00000   (was -inf, now NaN)
    f2i(NaN)        80000000       00000000
    f2u(NaN)        ffffffff       00000000
    f2u(-1.0)       ffffffff       00000000
  Float to integer follows the RDNA2 manual (NaN -> 0, out-of-range saturates), see DESIGN.md section 6; the device agrees
  ((uint)NaN = 0, (uint)(-1.0) = 0).
