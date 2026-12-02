Evidence: typed buffer loads (MTBUF tbuffer_load_format_*) - value conversion and the device probe

All commands run in this module's directory on 2026-12-02 under Wine 11.21 with vkd3d-proton 2.7.1
on RADV (RX 6800 XT, RDNA2, the same device family as the console). <rpf> is
/mnt/d/Games/GTAVI-xbox/games/GTA6.Xbox.v1.0.2.1/shaders.rpf and <wd> a throwaway work directory.

Why the two typed-fetch classes differ (the parent decision, unchanged here)
  buffer_load_format_* (MUBUF): the format sits in the buffer resource descriptor, dword 3, which the
  record does not carry and which no record in the sample writes from an inline constant. It stays
  refused as needs_descriptor. Nothing in this change touches that.
  tbuffer_load_format_* (MTBUF): the format is in the instruction (word0 bits 25:19), so the value
  conversion is fully determined by the shader: bytes from the same g_mem window the lifter already
  reads, at base(srsrc) + soffset + vaddr + offset, converted per number format.

What one description drives three implementations
  amdgcn.MTBUF_FORMATS / mtbuf_spec: the format id -> channel widths from the lowest bits + number
  format. AMD names list the channels from the highest bits (R11G11B10_FLOAT is 10_11_11, and
  10_10_10_2 has its 2-bit channel in the lowest bits), so the widths are the reversed name tokens.
  Modelled layouts: 1, 2 and 4 channels of 8/16/32 bits, plus 10_10_10_2 and 2_10_10_10. The 3-channel
  packed layouts (10_11_11, 11_11_10) and 32_32_32 are refused as mtbuf_layout_<name> rather than
  guessed; a store is refused as tbuffer_store_format_<name>; idxen/tfe/offen=0 are refused.
  lift.py emits the same rule as HLSL (PRELUDE_TYPED: _ldb, mtb_sx, mtb_unorm, mtb_snorm, mtb_uscale,
  mtb_sscale), evaluate.py carries it as the ISA reference (mem_byte, mtb_bytes, mtb_conv, mtb_pad), and
  evaluate.make_env runs the emitted HLSL text through the interpreter with the same prelude functions
  (PRELUDE_EVAL). Three renderings of one table, like ftz_bits.

Files
  mtbuf_sample.py / mtbuf_sample.txt   which MTBUF loads the sample carries and whether each one lifts
  measure_ms_m100_before.json          python3 measure.py <rpf> --count 100 --stage MS --workdir <wd> --out <f>
  measure_ms_m100_after.json             (before: a worktree at the commit this branch started from)
  typed_prepare.json                   python3 gpu/parity_run.py typed-prepare --dir <wd>/typed --path-prefix Z:
  typed_jobs.txt                       the manifest the device run consumed (format, element size, count)
  typed_compare.json                   python3 gpu/parity_run.py typed-compare --dir <wd>/typed
                                       (each format has two jobs: the hardware typed SRV and the emitted
                                       prelude reading the same bytes; both are compared with the model and
                                       with each other)
  negative_controls.txt                the three negative controls and their raw numbers
  gpu_typed.log                        WINEPREFIX=<pfx> WINEDLLPATH=<dlls> wine ./parity_gpu.exe
                                       --typed Z:<typed_jobs.txt> --out-dir Z:<wd>/typed/out
  vectors_gate.txt                     python3 vectors.py (the mtbuf and conversion lines of the same tree)
  lift_compile.py / lift_compile.txt   python3 evidence/mtbuf-typed-fetch/lift_compile.py <wd>: one lifted typed
                                       load of every modelled format, four opcodes each, through dxc -T ps_6_0 and
                                       dxv: 240/240 valid, 0 dxc_error, 0 dxv_reject

Numbers
  Sample (100 MS records): 78 records carry 178 MTBUF loads. Encoded formats: 8_8_8_8_UNORM 82,
  16_16_SNORM 49, 8_8_8_8_UINT 37, 2_10_10_10_UNORM 10. Every one of the 178 lifts with a modelled
  conversion: 0 refused (before this change all 178 were refused as format_conversion/mtbuf_*).
  The normalised formats are built with integer arithmetic (see DESIGN section 18), because a float
  division by 2^n-1 is 1 ULP off the exact quotient on the device for 126 of 256 codes of 8_8_8_8_UNORM
  and 512 of 65536 codes of 16_16_16_16_UNORM, while the hardware typed SRV gives the exact quotient.
  Whole-record lift on the same sample is unchanged at 0 of 100, and the stop set is unchanged
  (v_mbcnt_lo_u32_b32 61, v_readfirstlane_b32 39): those records stop before they reach a MTBUF load,
  so the typed fetch is not the gate for them. This is the honest reading of these two numbers.
  Device probe: 38 formats (every modelled MTBUF format that has a DXGI counterpart), 275,456
  converted words per side, 0 mismatch on both sides, 76 jobs in one run of 0.9 s wall. Side A binds
  the bytes as the typed SRV of the matching DXGI format (R8G8B8A8_UNORM for 8_8_8_8_UNORM,
  R16G16_SNORM for 16_16_SNORM, R10G10B10A2_UNORM for 2_10_10_10_UNORM, ...) and reads float4/uint4;
  side B reads the same bytes as a ByteAddressBuffer through lift.PRELUDE and the emitted expressions.
  The read-back also covers the padding rule (components the format does not have: x/y/z 0, w 1) and
  the R10G10B10A2 layout, so a model that put the 2-bit channel at the other end would fail every one
  of those 1024-element sweeps.
  Not measured by the device: USCALED and SSCALED (no DXGI format expresses them) and 10_10_10_2 (no
  DXGI counterpart for a 2-bit low channel); those are covered by vectors.py against an exact rational
  reference, and the report labels them model-only.
  Emitted HLSL compiles: 240 of 240 (60 formats x 4 opcodes) pass dxc and dxv, so the conversion text is a valid
  shader for every modelled format, not only for the four the sample uses.
  Conversions in vectors.py: 9,684 codes over every (number format, width) pair the table uses,
  checked against Fraction-based references, 0 mismatch. Exhaustive for 8, 10-true-bit and 2-bit
  widths, sampled (4096 of 65536) plus edges for 16-bit. The integer helpers are additionally checked
  over the whole range against the same references (negative_controls.txt, control 3).
  The table is pinned to llvm-mc 22.1.8 as golden data in tests/test_mtbuf_decode.py (77 names, ids
  1..77, 0 and 78+ invalid); swapping two ids fails that test (negative control 1). vectors.py alone
  cannot catch that class, because both of its sides read the table (negative control 2).

Reproduce
  python3 vectors.py
  python3 -m unittest discover -s tests
  python3 evidence/mtbuf-typed-fetch/mtbuf_sample.py <rpf> 100
  python3 gpu/parity_run.py typed-prepare --dir <wd>/typed --path-prefix Z:
  (stage parity_gpu.exe with d3d12.dll, d3d12core.dll and libvkd3d-*.dll, then run the line above)
  python3 gpu/parity_run.py typed-compare --dir <wd>/typed

Source sha256 (first 16 hex) of the files this change touches, as committed on top of the package split
(lift/lifter.py, lift/prelude.py, lift/tables.py, evaluate/harness.py, evaluate/isa.py, evaluate/ops.py were
lift.py and evaluate.py before that split):
  amdgcn.py          5b41e0ace2585bb9
  lift/prelude.py    898dad48b1be0e44
  lift/lifter.py     d6bfc86464086fbc
  lift/tables.py     fe944dec1aef8cca
  evaluate/harness.py 60cf768ecb6f8b5b
  evaluate/isa.py    7a2097c5a242c48f
  evaluate/ops.py    9b85675ad8e2be73
  vectors.py         c2b8cc7a5ad1ac55
