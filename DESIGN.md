# kit/shaders/DESIGN.md - RDNA2 (FSSM) -> DXIL lifter (stage 1)

Standing direction: time is not the measure. What is mandatory: correct architecture, fast runtime performance, good
memory allocation, and **the same rendered result as the console**. Passing the validator is NOT "done". Two numbers are reported separately:
**compiles** (dxc + dxv) and **equivalent (CPU evaluator)** (ISA reference vs lifted HLSL, bit for bit).

## 0. Architecture decision

```
shaders.rpf --RPF9 reader--> DXBC (SFI0 ISG1 OSG1 PSV0 HASH DXIL PRIV)
                               |
                               v
                        XDAT->XBCH->zlib->FSSM --> code section
                               |
                               v
        +---------------- decoder (kit/shaders/amdgcn.py) ------------------+
        | entry = code+0x28 (word 10); CFG walk from entry; NOT a linear     |
        | sweep; gfx10.1 + gfx10.3 opcode tables used together               |
        +----------------------------------+---------------------------------+
                                           v
                           IR (register-level, SSA-able)
                                           v
                binding plan (root signature + ISG1/OSG1 + ABI VGPR)
                                           v
                          HLSL (kit/shaders/lift/)
                                           v
               dxc -T <stage>_6_x  ->  DXIL blob  ->  dxv (validator)
                                           v
              cache: key = sha256(shader bytes | root sig | lifter ver | dxc ver)
```

Two paths, one lifter (reasonable because `TuxBox docs/SHADERS.md:147`: "a request recorded without its root
signature can't be translated offline" - proven again here: 47/100 MS records of TuxBox refuse with
`mesh root signature missing`):

1. **Offline bulk** - `measure.py` -> `lift/` for all 26,503 records whose root signature is in the PS-cache/record.
2. **At pipeline creation** - `M2 (d3d12_xs) CreatePipelineState` calls the same lifter with the root signature from the `D3D12X`
   pipeline desc; the result goes into the disk + memory cache. The interface is in section 5.

## 1. Evidence step 1 - our decoder, measured against LLVM (re-run by `parity_gate.py`)

- LLVM 22.1.8 has gfx1030 and gfx1010 disassemblers. The opcode name tables in `amdgcn.py` are **generated from assembled words**
  (`llvm-mc -assemble` per mnemonic, gfx1030, gfx1010 when refused) and from LLVM's own disassembly of corpus words, never from memory.
  The census is printed from the tables on disk (`census_tables` in `vectors.py`; `python3 vectors.py census`).
- Findings that changed the decoder (all from assembled words): VOP3 opcode on RDNA2 = **9 bits** (`(byte3 & 7) << 8 | byte2`; the old
  0x1xx table held gfx9 numbers, so every VOP3 was once misnamed). SOPK = `(byte3-0xB0)<<1 | bit23`, byte3 0xB0..0xBD or 0xBE with
  bit23 = 0 (`s_subvector_loop_end` 0x1C). SOPP: opcode = byte2 with bit7 always set (bit23 of the word is the SOPP/SOPC format bit, not an
  opcode bit; `s_nop` 0x80, `s_endpgm` 0x81, `s_waitcnt` 0x8C, `s_inst_prefetch` 0xA0, `s_clause` 0xA1, `s_denorm_mode` 0xA5 - the old
  table was shifted at 0x20/0x21). **SOPC: ssrc0 = byte0, ssrc1 = byte1, opcode = byte2, no sdst** (the old decoder had them swapped:
  `s_cmp_eq_u32 s1, s2` = `01 02 06 bf` was read as ssrc0=2 ssrc1=6). SOP1 opcode = byte1 (64-bit numbers corrected: `s_mov_b64` 0x04,
  `s_abs_i32` 0x34, `*_saveexec_b32` 0x3C-0x43, `s_andn2_wrexec_b32` 0x47, `s_ff1_i32_b64` 0x14, `s_bcnt1_i32_b64` 0x10, `s_bcnt0/1_i32_b32`
  0x0D/0x0F). SOP2 `s_lshl_b64` 0x1F, `s_lshr_b64` 0x21, `s_ashr_i64` 0x23. SOPK `s_call_b64` 0x16, `s_waitcnt_vscnt` 0x17, `s_setreg_b32` 0x13.
  VOP2 `v_fmamk_f32` 0x2C; `v_readfirstlane_b32` writes an SGPR (field `sdst`). **VINTRP** = byte3 0xC8..0xCB (its own format; opcode = byte2 & 3,
  vdst = bits [23:18] | (byte3 & 3) << 6, vaddr = byte0, attr/chan = byte1). **MIMG** (GFX10 fields): opcode = bits [26:18] of dword0 (`((w >> 16) & 0xFC) >> 2 | ((w >> 24) & 7) << 6`, so gather4 0x40,
  `image_get_lod` 0x60, `image_bvh_intersect_ray` 0xE6); NSA = dword0 bits [2:1] and size = `8 + 4 * NSA` (NSA3 = 20 B, which covers
  `image_bvh_intersect_ray`); **bit25 = SLC, not an opcode bit**: an earlier derivative-family table was wrong and is removed. **MUBUF** opcode = 8 bits `(byte3 & 3) << 6 | byte2 >> 2`
  (d16 = bit25, atomic = bit24): `buffer_store_dwordx4` 0x1E / `x3` 0x1F, `buffer_atomic_swap` 0x30, `buffer_atomic_add` 0x32,
  `buffer_load_format_d16_xyzw` 0x83. **DS** opcode = 8 bits (`ds_write_b64` 0x4D, `ds_swizzle_b32` 0x35, `ds_read_b64` 0x76, `ds_write2_b32` 0x0E).
  VOP3 additions from corpus words: `v_interp_p1ll_f16` 0x742, `v_interp_p2_f16` 0x75A, `v_readlane_b32` 0x760, `v_writelane_b32` 0x761,
  `v_bcnt_u32_b32` 0x764, `v_mbcnt_lo/hi_u32_b32` 0x765/0x766, `v_permlanex16_b32` 0x778, `v_bfm_b32` 0x763, `v_lshrrev_b16` 0x707,
  `v_cmp_eq_u64` 0x4E2, `v_cmp_ne_u64` 0x4E5.
- SDWA/DPP8/DPP16: marker = src0 byte `0xF9` (sdwa) / `0xFA` (dpp16) / `0xE9` (dpp8) with **bit8 = 0 only**; bit8 = 1 means VGPR
  (v249/v250/v233); bit9 is not a marker (VOP2: bit0 src1, VOP1: bit0 opcode); `0xFB` = src_vccz (plain, not a modifier). The decoder
  yields size 8 B + fields['modifier'] + name None; the lifter refuses with `Unsupported(`sdwa`|`dpp8`|`dpp16`)` before reading src0.
- **Spread-sample parity gate (`kit/shaders/parity_gate.py --stride 66`, offsets 0 and 33 in one command; 402 records / 404 and 403 hardware
  stages / 526,620 and 576,424 instructions; 36 s; no heavy slot)**: name + operand parity against llvm-mc, whole stage, no re-anchor, until the
  first `s_endpgm`. Result at round 11: **404/404 and 403/403 identical, 0 differing, exit 0**. Operand parity covers VOP1, VOP2, VOPC, SOP1,
  SOP2, SOPC, SOP3 with clamp/omod/op_sel/neg/abs, EXP (target, en mask, done/compr/vm), and SOPK; tokens that exist on only one side are counted as
  `skipped_arity` and 64-bit/exotic forms as `skipped_operands` (declared, never hidden). `ambiguous_cpu` 279/253 (same word named
  `v_fma_legacy_f32` by gfx1030 and `v_mad_legacy_f32` by gfx1010; the lifter refuses them). One stage in the offset-33 sample is counted as
  `llvm_desync` because llvm-mc's own stream loses sync after an 8-byte literal there (the isolated word matches).
- **Full-corpus decode census (`kit/shaders/corpus_census.py`, 26,503 records / 26,698 stages / 36,633,953 instructions, 119 s, exit 0)**:
  **0 stages with a wrong instruction size** (every stage ends exactly on the last `s_endpgm`), MIMG NSA histogram 0: 82,585, 1: 258,455,
  2: 18,893, 3: 712; VOP3 modifiers observed: clamp 551,361, omod 45,859+1,879+34,465, neg 1,268,969, abs 350,419, op_sel 12,455.
  Remaining None-named instructions (all in formats the stage-1 lifter refuses): ds 0x2D 394, mimg 0x54 174, 0x67 76, 0x44 58, ds 0x30/0x06/0x09 2 each,
  vop3p 0x04/0x05 1 each, vop3 0x703 1.
- Negative control: the round-8 decoder scores 234/404 on the same gate (15 classes); the round-10 decoder fails 64 and 40 stages
  of the field mutants F1/F2 above.
- **Honest limit**: the full corpus (26,698 stages) is about 1 hour (56 s / 400 records measured by the reviewer), not 12 minutes; it is
  not a claim of this stage. Decoder census on 2,000 records (2,233,256 instructions, without llvm-mc): 45 records contain a None-named
  instruction (vop3 195, ds 150, sop1 5) before the round-9 names were added.
- Census up to the first `s_endpgm` (300 records): 287 sdwa, 0 dpp16, 0 dpp8; 66 MIMG NSA (12 B) in 8 stages; 16 stages have a data tail
  after the first `s_endpgm` (cut by `split_stream`).
- The FSSM code section is not instructions from byte 0: 16 B header + 24 B opaque block, entry = word 10.

## 2. Evidence step 2 - our lifter baseline: TWO numbers

`python3 measure.py shaders.rpf --count 100 --lanes 16` (heavy). Re-measured 2026-12-01 from the code on disk after the in-exe container
rounds (buffer model, scalar branches, interpolants); the control-flow plan now runs before the per-instruction lift, so a record
with a loop reports `branch_target`/`branch_overlap` instead of the opcode it would have failed on later.

| metric | value |
|---|---|
| records | 100 (53 VS, 47 MS; 101 hardware stages) |
| **compiles** (passes `dxc` + `dxv`) | **24/100** |
| **equivalent (CPU evaluator)** | **24/24** of the compiled ones (bit-identical except NaN payloads, **16 lanes per record = 128 components**) |
| lifter unsupported (Unsupported, reason recorded) | 76 |
| lifter_error | 0 |
| rejected by DXC / rejected by dxv | 0 / 0 |
| unsupported reasons (opcode, count), after the scalar round | v_mbcnt_lo_u32_b32 x27, v_readfirstlane_b32 x20, mubuf_idxen x14, v_cmpx_eq_u32 x7, s_swappc_b64 x6, exp_pos1_needs_OSG1 x1, s_bfm_b64 x1, s_addk_i32 x1 |

The lift time per record is not reported as a metric: on this shared box it moved between 0.7 and 1.8 ms with the load average; the raw
JSON summary printed by `parity_gate.py --out` holds the run that was measured.

"Equivalent (CPU evaluator)" = ISA reference per op (`kit/shaders/vectors.py`, REF) vs the HLSL the lifter renders, evaluated on the CPU
(`kit/shaders/evaluate/`). The evaluator's HLSL built-ins `mul_legacy` and `mad_legacy` are evaluated from `lift.PRELUDE` itself, so the
template and the evaluator cannot drift apart for the DX9 legacy rule.
Two comparison rules, both stated because they weaken the word "identical":
- **NaN payloads.** Two words that are both NaN (exponent all ones, non-zero mantissa) compare equal; the payload is not part of the
  value and no hardware guarantee makes it portable (`same_bits` in `evaluate/ops.py`). NaN against a number still fails.
- **`mad`/`fma` round once.** HLSL `mad` may be fused or not; the evaluator and the ISA reference both compute `a * b + c` exactly
  (rational) and round once, which is what the AMD GPU does for `v_fma_f32`/`v_fmac_f32`. Evaluating them as two float roundings
  differed from the reference by one ULP on `VS_ShadowRevealDenoising` (scalar round 2).

**Input domain** (`lane_regs`): lanes 0..7 vid = lane (the original inputs); lanes 8..23 vid and v1..v7 = deterministic edge/random values
(0x100, 0x10000, 0xFFFFFFFF, 0x7F800000, 0x3F800000, 0x80000000, 1, 0x00FF00FF, 0x7F7FFFFF, 0x0000FFFF, 0xFF, 0xFF000000, 0x12345678,
0xDEADBEEF, 2, 0x01000000); VGPR 8+ and SGPR random 32-bit per lane; random vcc. This is not a GPU readback.

**Discriminating power, measured with mutants in scratch copies (same path as `measure.py`, 16 lanes; vectors = per-op layer; gate = parity gate on the
strided sample):**

| mutant | change | per-op vectors | CPU evaluator | parity gate |
|---|---|---|---|---|
| M1 | v_cvt_f32_ubyte0 mask 0xFF -> 0xFFFF | dead (3) | alive | alive |
| M2 | v_cvt_f32_ubyte1 without shift | dead (3) | alive | alive |
| M3 | v_lshlrev_b32 mask 31 -> 15 | dead (19) | alive | alive |
| M8 | v_cvt_f32_ubyte2 mask | dead (17) | alive | alive |
| M10 | amdgcn.F32_CONST inline 242: 1.0 -> 2.0 | alive | alive | dead (290 stages) |
| L1 | mul_legacy template a * b (DX9 rule dropped) | dead (9) | alive | alive |
| L2 | mul_legacy reference a * b | dead (9) | alive | alive |
| G1 | SOPC ssrc swapped (round 7) | dead (4) | alive | dead (310 stages) |
| G2 | buffer_store_dwordx3/x4 swapped (round 8) | alive | alive | dead (1 stage) |
| G3 | MIMG derivative 16 B -> 12 B (round 9) | alive | alive | dead (45 stages) |
| F1 | VOP3 clamp read from bit 15 -> bit 11 (round-10 bug) | alive | alive | dead (64 stages) |
| F2 | VOP3 omod `w1[28:27]` -> 0 | alive | alive | dead (40 stages) |
| F3 | VOP3 op_sel `[14:11]` order reversed | dead (1) | alive | alive |
| F4 | MIMG NSA ignored, size always 8 | dead (3) | alive | dead (40 stages) |
| F5 | MIMG opcode truncated to 6 bits | dead (1) | alive | dead (19 stages) |
| F6 | VOP3 src1/src2 swapped | alive | alive | dead (86 stages) |
| G4 | v_bfm_b32 0x763 -> None (round 9) | dead (1) | alive | dead (7 stages) |
| A1 | v_fmac_legacy_f32 accepted by the lifter | dead (TESTED/REF gate) | equivalent on the 23 records | n/a |

Every real mutant dies in at least one layer. What the evaluator cannot catch, with proof:
1. **Mutants on code that is dead or already masked by the shader**: M1, M2, M3, M8 are indistinguishable on the 23 lifted records (original
   vs mutant output identical on 2000 random 32-bit vids; the shader masks itself: `v0 = 0x2 & v0`, shift constant 1). The per-op vector layer
   kills them.
2. **Defects in `amdgcn.py` (decoder, name tables, constants)**: both evaluator sides read the same `amdgcn` module, so the evaluator is blind
   to them (M10). The in-tree parity gate catches this class.
3. **Wrong operands (SOPC/SOPP/VINTRP, round 7)**: the ISA reference uses the same decoder fields, so the evaluator is blind; 51 decoder vectors
   from assembled words plus the parity gate close it.

Coverage of the 23 lifted records: 9 opcodes (v_and_b32, v_mov_b32, v_cvt_f32_ubyte0, v_fma_f32, exp, s_inst_prefetch, v_lshlrev_b32, s_endpgm,
s_waitcnt; 302 instructions). Every REF in `vectors.py` is our own Python implementation (no function object shared with the evaluator); FMA is
computed with exact rational arithmetic (Fraction, one rounding).
Record 0 (`VS_AlphaTransmissionFullScreenTri_4f16bf6c`) -> `python3 -m evaluate evidence/shader_record0.dxbc`:
components=24 mismatch=0; pos0 vid 0/1/2 = (-1,1), (-1,-3), (3,1). Negative controls: snapshot alone neutralised -> mismatch=3 (pos0.x in 3 lanes);
bitcast alone neutralised -> mismatch=0 (the CPU evaluator cannot tell a float from a bitcast; class 1 is proven from the `emit()` code, not from the evaluator).

## 3. Evidence step 3 - TuxBox `tools/shader-compiler` @f7afdd1 (Apache-2.0) as the comparison

- Same 100-record sample (TuxBox without root signature / without `--root`): valid vs_6_0 39, valid vs_6_6 14, exit 65 47 (all MS)
  = **53/100 pass the validator**, 2,615 ms/record. No TuxBox code was copied; only the CLI was read.
- Honest comparison: TuxBox 53/100 vs ours 23/100 compiles on the same sample; all 23 of ours also pass in TuxBox.
  TuxBox's "equivalent" number is not measured here. Per D8: TuxBox measures more complete today -> reference, not implementation.

## 4. Baseline numbers

| path | compiles | equivalent (CPU evaluator) | not measured |
|---|---|---|---|
| our lifter (stage 1), corpus records | 24/100 | 24/24 of the compiled ones, 16 lanes | GPU readback (stage 2); evaluator coverage see section 2 |
| our lifter (stage 1), the 10 in-exe DXBC containers | 10/10 | 10/10, 16 lanes (`evidence/exe-dxbc/`) | GPU readback (stage 2) |
| our lifter, corpus PS sample (`--stage PS --count 100`) | 1/100 | 1/1 | 99 unsupported: 81 `v_interp_p1_f32`, 10 `image_load`, 4 `v_pack_b32_f16`, 2 `v_cmpx_lt_f32`, 1 `buffer_store_dword`, 1 `vop3_modifier` (after the control-flow and scalar rounds no control-flow, `s_mov_b64`, span, mask or `s_load_*` stop is left) |
| TuxBox @f7afdd1 (without root sig) | 53/100 | not measured | GPU readback; MS with root sig |

## 5. Interface for M2 (`d3d12_xs`) - design it, do not hard-code it

```
typedef struct scarlett_shader_desc {
    const void* shader_bytes;   uint32_t shader_bytes_len;   /* DXBC from shaders.rpf (whole, every chunk) */
    const void* root_signature; uint32_t root_signature_len; /* RTS0 / D3D12X root signature blob */
    uint32_t    stage;          /* 0 PS 1 VS 2 GS 5 CS 13 MS (DxilProgramHeader shader_kind) */
    uint32_t    flags;          /* bit0 wave32 host, bit1 strip DXIL after validation */
} scarlett_shader_desc;

typedef struct scarlett_shader_result {
    const void* dxil;           uint32_t dxil_len;       /* DXBC blob that must pass dxv */
    const uint8_t cache_key[32];                          /* sha256(shader | rootsig | lifter_ver | dxc_ver) */
    uint32_t    status;                                   /* 0 OK, 1 UNSUPPORTED(opcode@off), 2 ROOT_SIG_MISSING, 3 DXC_ERROR, 4 DXV_REJECT */
    char        detail[128];                              /* refused opcode + offset, for debugging */
} scarlett_shader_result;

/* called from CreatePipelineState; result memory belongs to the cache, not the caller */
scarlett_shader_result scarlett_lift(const scarlett_shader_desc*, scarlett_cache* cache);
```
Rule: `ROOT_SIG_MISSING` NEVER becomes an empty shader that "succeeds"; M2 must call again once the root signature is
available (path 2) and its cache key changes. Cache: disk (`<cache>/<key>.dxil` + `.json` reason) + LRU memory.

## 6. Stage 2 plan - GPU readback as the parity GATE (not a supplement)

"Done" (module rule): the validator **and** a readback on the RX 6800 XT return the expected words.
Recorded risks:
- `lift/` renders `v_fma_f32` as DXIL `mad()`; DXIL does not guarantee fusion (one rounding) while the evaluator models `mad` as a*b+c with
  one rounding. The readback gate proves it; on failure the lifter must render an explicit `fma` or re-evaluate denormal/flush behaviour.
- **Ambiguous target ops** (`lift.AMBIGUOUS_TARGET`: `v_mad_f32`, `v_mac_f32`, `v_madak_f32`, `v_madmk_f32`, `v_fma_legacy_f32`,
  `v_fmac_legacy_f32`): the same word carries a fused name on gfx1030 and an unfused (two-rounding) name on gfx1010. The lifter refuses them
  as Unsupported until the GPU readback proves which semantics the Scarlett target uses.
- **DX9 legacy multiply** (`v_mul_legacy_f32`, `mad_legacy`): per the RDNA ISA `0.0 * x = 0.0` even for x = inf/NaN. The template, the reference
  and the evaluator all carry the rule `(a == 0.0 || b == 0.0) ? 0.0 : a * b`; `pow = exp(log(x) * y)` with x = 0 depends on it.

The correct parity oracle = an **ISA interpreter** (CPU, bit-exact, per-lane EXEC/VCC/SCC, legacy denormal flush,
fused `v_fma`) on controlled inputs, not a human guess:
1. For each lifted record: build a deterministic input buffer (initial VGPRs + memory for `s_load/buffer_load`).
2. Run the interpreter -> output words (`exp` per lane).
3. Run the DXIL on the D3D12 device (M2b) with the same buffer -> readback.
4. Gate: **all words bit-exact** for N inputs x all lanes; otherwise that record must not enter the cache.
GPU budget (module rule): one probe run <= 60 s, at most 3 runs per design. The readback also proves the assumptions
`v0 = SV_VertexID` and the meaning of `exp pos1..3` from OSG1.

## 7. Next work (order)
0. Full-corpus name + operand parity (26,698 stages, ~1 h through `heavy`) once the box budget allows; operand comparison for VOP3/VOP3P/EXP/MEM.
1. Scalar mask and descriptor class: `s_wqm_b64`, `s_and_b64`/`s_andn2_b64`/`s_or_b64`/`s_cselect_b64`/`s_and_saveexec_b64`,
   `s_load_dword*`, `v_readfirstlane_b32`; then the texture class (`image_sample`, `image_load`, `v_interp_p1/p2`) which is what the
   remaining PS records need before DXC sees them (section 11).
2. Memory loads (`s_load*`, `s_buffer_load*`, `buffer_load*`, `ds_*`, `image_*`) through the binding plan from the root signature (RTS0) - this is what
   lifts the remaining 47 MS and 22 VS records. The compute plan exists (section 16, `compute_binding_plan.json`); graphics has none yet.
3. ISG1/OSG1/PSV0 parser for semantics + `en` mask, replacing the `v0 = SV_VertexID` assumption.
4. ISA interpreter + readback harness (stage 2, after the M2b device).
5. Only then speed: offline parallelism, memory cache.

## 8. Reproducibility (director requirement, stage 1 verification)

- One command -> `record0_lifted.hlsl` byte-identical from `evidence/shader_record0.dxbc` (sha256 304de9024852b4c1...):
  `cd <repo>/kit/shaders && python3 -c "import sys; sys.path.insert(0, '.'); import lift; sys.stdout.write(lift.render_record(open('evidence/shader_record0.dxbc','rb').read()))"`
  -> sha256 731f19927854793491f1fe4f0dc54e4235e81f14f7a363a53821ef2ebe9aee07 (== `evidence/shaders_m8/record0_lifted.hlsl`, cmp identical);
  `dxc -T vs_6_0` -> DXIL 6a48256fccb2593d..., `dxv` -> Validation succeeded.
- A bug the director found and that is fixed: `render()` once gave `pos0` the semantic `SEM_POS0` (lift.py before the patch); now `pos0 -> SV_Position` always.
- Re-measured from the code on disk (2026-12-01, after the control-flow and scalar rounds): 24/100 compiles, 24/24 equivalent (CPU evaluator), 76 unsupported,
  0 lifter_error, 0 dxc_error, 0 dxv_reject; parity gate stride 66: 404/404 and 403/403 identical; corpus census 26,503 records / 26,698
  stages / 44,407,042 instructions, 0 stages whose last instruction is not `s_endpgm` (evidence/ps-corpus/). In-exe containers: 10/10 and 10/10.
- Toolchain: `<repo>/tools/dxc/` (toolchain is not part of the repository) (DXC v1.9.2609; tar sha256 96faadc7f5c2..., `bin/dxc` 3dfc856b7629..., `bin/dxv` 33778294d671...,
  `libdxcompiler.so` d40e4a7b3b46..., `libdxil.so` 730b31420ea0...); `measure.py` uses it by default (`DXC_DIR` overrides).
- Source hashes at measurement time (2026-12-01, after the control-flow and scalar rounds, sha256 16 digits): amdgcn.py 2004b64f97e3a95e, corpus_census.py b3d7008cb7f5c40d, evaluate.py 3e73cfccb713d5f6, exe_dxbc.py b585208d0e4c51db, lift.py 4e0dab93bc8eeeed, measure.py 6a03b0985d3bd0a3, parity_gate.py 816750fba5b69952, rpf9_shaders.py 548c81bf637bb965, vectors.py b4a733ad79e530b6

## 9. In-exe DXBC containers: buffer model, scalar branches, interpolants

The title executable carries 10 DXBC containers (`evidence/exe_dxbc/`): one VS and nine PS. The lifter now lifts all ten;
`evidence/exe-dxbc/rounds.md` holds the per-round numbers and raw summary blocks, and `python3 exe_dxbc.py <exe> --workdir <dir>
--out <json> --lanes 16` reproduces them (10/10 compiles, 10/10 equivalent).

Facts the model is built on, read as facts from the sources named; the lifter sources are GPL-3.0, no code copied:
- **Buffer descriptor** (4 dwords): base = dword0 | (dword1[15:0] << 32), stride = dword1[29:16], records = dword2, flags = dword3
  (bits 28-29 = out-of-bounds mode). Read as a fact from VIctory `victory-shader/src/resource.rs:1486-1531` ("the stride (dword 1 bits
  16-29) cleared, the record count times max(stride, 1)") and `emit/lower.rs:11817-11835` for the address composition.
- **SMEM**: `s_buffer_load_dword` address = base + soffset + immediate offset (`resource.rs:1097-1120`). soffset encoding measured with
  `llvm-mc`: 0xFA = null, otherwise the SGPR index shifted left by one (`s5` encodes 0x0A).
- **MUBUF** with `offen` and no `idxen`: address = base + VGPR[vaddr] + soffset + immediate offset. soffset encoding measured with
  `llvm-mc`: 0x80 = null, otherwise the raw SGPR index. `idxen` (index * stride) and `tfe` are refused, not guessed.
- **Scalar branch offsets**: immediate = dwords from the instruction after the branch; measured with `llvm-objdump` labels
  (1 skipped instruction -> imm 1, 3 -> imm 3). Forward regions are rendered as `if (branch not taken) { ... }`; a backward target or a
  non-nested pair is refused (`branch_target`, `branch_overlap`).
- **Negative inline constants** 193..208 are -1..-16 (`s_mov_b32 s2, -1` assembles to ssrc0 0xC1); the old mapping was `raw - 256`.
- **VINTRP**: `v_interp_mov_f32 vN, p0, attrK.c` (slot p0 = VSRC 2; p10 = 0, p20 = 1 per `llvm-mc`) moves the interpolated value of
  attribute K channel c.
- **Compressed export**: `exp` with `compr` takes channel i from VGPR `src[i/2]`, low half first (VIctory `gfx10/fields.rs:435`
  `slot = if compr { i / 2 } else { i }`); the low-half-first order and the f16 round-to-zero denormal handling are not GPU-verified yet.
- **Signature chunks**: ISG1/OSG1 = size, element count, element stride (8 dwords), 32-byte elements (name offset relative to chunk+8,
  semantic index, system value id, component type, register, mask/rw), then the name table. System ids used: 1 SV_Position, 6 SV_VertexID,
  64 SV_Target. PS inputs are named from the record's own ISG1; `exp mrtN` must have an `SV_TargetN` element in OSG1.

Model limits (deliberate, not silent):
- The evaluator addresses a 4 GiB space (`ByteAddressBuffer` index is 32-bit) and uses only the low dword of the descriptor base. The
  pipeline-creation path binds the real resource and computes the offset inside it (section 5).
- `num_records`/out-of-bounds behaviour is not modelled; `stride`/`idxen`/`tfe` are refused.
- Interpolant inputs come from a fixed 16-value table (`evaluate.INTERP_SEED`), so the test exercises the pack/export path but not a real
  rasteriser's interpolation across a primitive.
- The PS output type is `float4` whatever the OSG1 component type says; the model compares 32-bit words.

## 11. Control flow as blocks, `s_mov_b64`, multi-exit code sections

Three classes removed from the lifter, one measurement rule: every number below is the summary block of the command named next to it
(raw output in `evidence/ps-corpus/`).

**Block model.** `plan_control_flow` now has two modes. A program whose branch spans are strictly forward and non-crossing keeps the
previous rendering (nested `if`) and its bytes do not change (record 0 hash in section 8 still matches). A program with a backward
target, a target at the code end (the `exec`-mask discard idiom), or two crossing spans is planned as basic blocks instead: leaders are
the branch targets and the instruction after every branch, every block body is lifted into its own statement list, and `render()` emits

    uint pc = 0u;
    while (true) {
        if (pc == <leader>) { <block> pc = <next>; continue; }
        } else if (pc == <leader>) { ... }
        } else { break; }
    }

`exp` snapshots each enabled channel into `o_<target>_<k>` at the export site, because an export inside a loop must not be re-evaluated at
the end. `s_endpgm` becomes `break`. Evaluation: `evaluate/` parses the rendered text into if/while/break/continue nodes.

**`s_mov_b64`.** Pair semantics in both the lifter and the ISA reference: SGPR pair (copy low and high through a temp against overlap),
`exec` (0xFFFFFFFF/0, the 32-lane wave this model assumes), `vcc` (vcc_lo/vcc_hi), and a 64-bit literal. The decoder now sizes a SOP1
with a 64-bit literal as 12 bytes and exposes `literal_hi` (s_mov_b64, s_swappc_b64, s_getpc_b64, s_setpc_b64).

**Multi-exit code sections (decoder, not lifter).** `split_stream` used to stop at the *first* `s_endpgm`. Shaders with several exit
blocks continued past it; branches into that region were refused as `branch_target`, and shader-embedded constant data after the code was
never a problem only because it was never decoded. The split now extends the body to the last `s_endpgm` **only when a decoded branch
targets beyond the current end** and the region after that target ends in the `s_endpgm` whose suffix is padding (`S_CODE_END`/0 words).
This is a decoder boundary, not a lifter rule: PL_PrefilterEnvMap holds ~19 inline float constants after `s_endpgm` and no branch into
them, so it still ends at the first exit; `CS_RaytracingResolve` (21,787 instructions) and `PS_OctaFire` do branch into their later exit
blocks and now decode whole. Evidence that the extended region is real code and not data: `llvm-mc` agrees instruction for instruction on
the extended stages (`parity_gate.run_stage`: 0 problems on CS_RaytracingResolve 21,787, PS_OctaFire 892, PS_PrefilterEnvMap1 145) and the
strided gate is 404/404 + 403/403 identical. Corpus census moves from 36,633,953 to 44,407,042 instructions over the same 26,698 stages;
7,029 stages extended.

**What the round did and did not buy.**

| command | before | after |
|---|---|---|
| `measure.py --stage PS --count 100 --lanes 16` | 1/100 compiles, 1/1, 99 unsupported (49 branch_target, 26 `s_mov_b64`, 16 branch_overlap) | 1/100 compiles, 1/1, 99 unsupported (58 `s_wqm_b64`, 26 `s_load_dwordx8`, 15 `s_load_dwordx4`) |
| `measure.py --count 100 --lanes 16` | 23/100, 23/23 | 23/100, 23/23 |
| corpus scan, records with no lifter stop | 464 | 464 |
| corpus scan, records whose stop set contains the class | `s_mov_b64` 21,463; `branch_target` 11,383; `branch_overlap` 9,980 | 0; 0; 0 |

24,288 of 26,503 records changed stop set, and **none became liftable**: every PS record that clears control flow next needs the scalar
mask/descriptor class (`s_wqm_b64` 58, `s_load_dword*` 41 in the PS sample) and then the texture class (`image_sample`/`image_load` +
`v_interp_p1/p2`, present in 60 of the 100 PS records). The first-blocker histogram was hiding that: control flow was the *first* wall for
65 records, never the last one. The scalar class followed in round 2 (section 12); the texture class is what remains, and it needs
a texture model for the CPU reference, because "equivalent" cannot be claimed for a sampled value without one.

**Gates added.** `vectors.py` now builds four synthetic programs from `Decoded` objects (no byte encoding) and requires the ISA reference
and the rendered HLSL to agree on every exported component for 4 lanes, plus the expected rendering mode: `loop` (backward branch, blocks
mode), `pair` (`s_mov_b64` SGPR pair), `exec_pair` (`s_mov_b64` from exec), `forward` (single forward branch, stays in structured mode).
`vectors.py` output after the round: decoder 53/53, scc 10,752/10,752, per-op 4,411/4,411, programs 4 pass. The block-model HLSL also passes
`dxc -T ps_6_0` + `dxv` (`evidence/ps-corpus/loop_dxc_dxv.txt`). Negative controls, run on scratch copies: `plan_blocks` no-op'd and
`close_blocks` removed each make the `loop` program die on the evaluator step cap (`hlsl_loop_cap`); a `mov_b64` that writes only the low
dword makes `pair` and `exec_pair` report `lane_mismatch=4`; the unmutated tree passes all four.

## 12. Scalar 64-bit registers, mask ops and descriptor loads

Round 1 (block model, `s_mov_b64`, multi-exit decode) is section 11; raw output for both rounds in `evidence/ps-corpus/`.

What was added, all of it exact 64-bit integer arithmetic on SGPR pairs, plus the SMEM loads:

| group | ops | how |
|---|---|---|
| SOP2 pair logic | `s_and_b64`, `s_or_b64`, `s_xor_b64`, `s_andn2_b64`, `s_orn2_b64`, `s_nand_b64`, `s_nor_b64`, `s_xnor_b64` | per-dword expressions; SCC = (result != 0) |
| SOP2 pair shift | `s_lshl_b64`, `s_lshr_b64` | shift = ssrc1[5:0], three-way branch on 0 / <32 / >=32; SCC left unknown, so a later SCC reader is refused instead of guessed |
| SOP2 pair select | `s_cselect_b64` | pair select on SCC |
| SOP1 pair | `s_wqm_b64` (pair copy: the model assumes a fully covered wave), `s_not_b64`, `s_and_saveexec_b64`, `s_or_saveexec_b64` (dst = exec, then exec &= / \|= src) | exec is carried as `exec_lo`/`exec_hi`; VALU is not predicated by it, stated here so nobody assumes otherwise |
| SOP1 scalar from a pair | `s_bcnt1_i32_b64`, `s_ff1_i32_b64` | `countbits`, `firstbitlow`; SCC left unknown |
| SMEM loads | `s_load_dword/x2/x4/x8/x16` | same descriptor model as `s_buffer_load_*`; the two names are the same RDNA2 instruction family |

SOP2 with a 64-bit inline literal now sizes as 12 bytes and exposes `literal_hi`, like the SOP1 case in section 11.

**64-bit inline constants are 64-bit values.** A 64-bit SOP1/SOP2 instruction reads one 32-bit inline
constant and uses its 64-bit value: the integer sets 0..64 and -1..-16 (sign-extended), and the float set
240..248 as the 64-bit double constants (`amdgcn.F64_CONST`). So `s_xor_b64 s[0:1], s[0:1], -1` over
`ffffffff:ffffffff` writes `0:0`, and `s_mov_b64 s[0:1], -1.0` writes `0:bff00000`. Before this round
`pair_src`, `mov_b64` and `evaluate/isa.py`'s `ssrc64` wrote a high half of 0 and used the 32-bit f32
pattern for the float set, so the census could not see it: both sides of the equivalence check were wrong
the same way, and a record that turned EXEC into `ffffffff:ffffffff` kept running its masked region.
Oracle: llvm-mc gfx1030 maps the 64-bit `-1` (and `0xffffffffffffffff`) to inline constant 193 and
`0xffffffff` to a 32-bit literal; it maps `0xbff0000000000000` to 243 and `0x3fc45f306dc9c882` to 248,
while `0xffffffffbf800000` and the f32 pattern `0x3e22f983` are literals and `0x3fc45f306dc9c883` is
rejected. A decode-only scan of the corpus finds the float form 360 times in a 64-bit operand, in six
`sr_tracing:CS_RaytraceVBuffer_*Binning` records (24237..24242) that the lifter refuses today, and the
integer form 56,291 times.
Transcript: `evidence/inline-const-64/llvm-mc.txt`, counts: `evidence/inline-const-64/corpus.txt`.
Gate: `vectors.py`'s `inline64_ops()` pins twelve llvm-mc-encoded programs, integer, double and the two
shifts below, and requires both the ISA reference and the rendered HLSL to hit the expected pair words.

**The shift amount of `s_lshl_b64`/`s_lshr_b64` is a 32-bit operand.** llvm-mc gfx1030 accepts
`0.15915494` and its f32 pattern `0x3e22f983` in `ssrc1` (both encode inline 248) and refuses the 64-bit
pattern `0x3fc45f306dc9c882`, so the instruction reads that operand through the 32-bit source path
(`sop_src` in the lifter, `ssrc` in the oracle), not `pair_src`/`ssrc64`. Reading it as a pair took the low
half of the double (`0x6dc9c882`, a shift of 2) instead of the f32 pattern (`0x3e22f983`, a shift of 3);
the wrong value was equal on both sides, so no census could see it. Of the float inline set only 248 was
refused by `sop_src` (240..247 already read as their f32 pattern), so `sop_src` now accepts 248 where the
caller marks the operand 32-bit wide (`float_const=True`, used by these two opcodes only). A decode-only scan of the corpus finds 2,724
of the two opcodes (`s_lshl_b64` 2,392, `s_lshr_b64` 332), every shift amount an integer inline constant
(128+1, 2, 6, 8, 23), where the pair and the 32-bit path carry the same low dword, so no lifted record
changes. The same path also makes `vcc_hi`, `m0` and `exec_hi` legal shift amounts, which `pair_src`
refused; the corpus has none, and `m0` reads 0 on both sides (`render.py` initialises it to 0). Transcript:
`evidence/shift-operand/llvm-mc.txt`, counts: `evidence/shift-operand/corpus.txt`.

Full-corpus census (`blocker_census.py <shaders.rpf> --lanes 8`, 26,503 records): 4,390 lift clean and
4,388 compile on both sides; equivalent 3,143/3,155 before and 3,143/3,151 after, with CS going from five
non-equivalent records to one. Three of the five now write nothing, because EXEC is `0:0` and the masked
region is skipped on both sides; `measure.equivalence` names that class `no writes`, and record 22183 turns
into a named refusal at `0x23c` instead of a wrong mismatch. Evidence:
`evidence/inline-const-64/census.json`.


**Measured** (`measure.py`, the numbers in sections 2 and 4):

| command | before | after |
|---|---|---|
| `--stage PS --count 100 --lanes 16` | 1/100 compiles, 1/1, 99 unsupported (58 `s_wqm_b64`, 26 `s_load_dwordx8`, 15 `s_load_dwordx4`) | 1/100, 1/1, 99 unsupported (81 `v_interp_p1_f32`, 10 `image_load`, 4 `v_pack_b32_f16`, 2 `v_cmpx_lt_f32`, 1 `buffer_store_dword`, 1 `vop3_modifier`) |
| `--count 100 --lanes 16` | 23/100, 23/23 | 24/100, 24/24 |
| `exe_dxbc.py` | 10/10, 10/10 | 10/10, 10/10 |
| `parity_gate.py --stride 66` | 404/404, 403/403 | 404/404, 403/403 |
| `corpus_census.py` | 26,503 / 26,698 / 44,407,042 | unchanged |

The one record that changed status: `VS_ShadowRevealDenoising_2c65c4fd`, unsupported -> valid and equivalent; its only blocker was
`s_load_dwordx4`. Every class this round took is now at 0 records in the PS sample's stop sets; what is left is the texture class
(`vintrp` 89, `mimg` 96) and the wave ops (`v_readfirstlane_b32` 25, `v_cmpx_*`, `s_cbranch_vcc*`).

**Gates.** `vectors.py` gained `pair_ops()`: 18 synthetic programs (one per pair op) built from `Decoded` objects, ISA reference vs
rendered HLSL on both dwords for 4 lanes. The new layer caught two real defects before they shipped: a register-declaration scan
that missed operands glued to `~` (so `s0` was undeclared and the evaluator silently used a seeded value) and the two comparison
rules now listed in section 2 (NaN payloads, single-rounding `mad`). The old layers stayed green: record0 hash unchanged,
decoder 53/53, scc 10,752/10,752, per-op 4,411/4,411.

**What the next class is, from the same output.** A PS record whose whole stop set is `{vintrp, mimg}` compiles: 14 of the 100
sample records are in that state, 18 if `v_pack_b32_f16` is included. That is the target to read after the texture class lands; it
needs a texture and sampler model in the CPU reference, otherwise "equivalent" cannot be claimed for a sampled value.

## 13. Licence

A LICENSE file for kit/shaders **must exist before stage 2**. Reviewer proposal: MIT (original code; opcode names are facts; llvm-mc is used
through its CLI only). The final decision belongs to the project owner; the author does not choose.

## 14. Texture and interpolation model

`v_interp_p1_f32` / `p2_f32` and `mimg` are lifted through a documented model, because neither carries a value that
can be read from the instruction stream alone.

- Interpolants. `attr` indexes the interpolant register: the non-system ISG1 rows grouped by `register`, in order of
  first appearance, with the union of the group's masks as the valid channel set. Two rows that split one register
  (TEXCOORD1 = .xy, TEXCOORD5 = .zw) are therefore one interpolant, which is what the ISG1 in `PS_Cable_*` shows.
  `v_interp_mov_f32` and `v_interp_p2_f32` return the lane's value from `evaluate.interp_value`; `v_interp_p1_f32`
  returns zero. The model has no barycentric coordinates and a zero slope, so a p1/p2 pair yields the vertex-0 value.
  The lift emits the natural HLSL for that model: p1 -> `0u`, p2 -> `asuint(inN.chan)`. The 16-bit pair
  `v_interp_p1ll_f16` / `v_interp_p2_f16` follows the same model with one addition: p2 writes the low half only
  (`(dst & 0xFFFF0000u) | f32tof16(inN.chan)`) and leaves the high half as it was, because the corpus reads the
  result through low-half consumers (`v_cvt_f32_f16` 12,293 times, `v_cmp_*_f16`, `v_pack_b32_f16` 1,543) and packs
  pairs explicitly; the `high` form of p2 does not occur in the corpus and stays refused. Parameters are declared
  `float4`; a split register is declared once, with the first row's semantic, which is a signature deviation the
  pipeline stage must resolve against the game's ISG1 mask.
- Image unit. T# is `srsrc` (sgpr index, `w1[20:16] * 4`); base = low dword of the descriptor, width =
  `(s[b+2] & 0x3FFF) + 1`, height = `((s[b+2] >> 16) & 0x3FFF) + 1`; texels are 16-byte, row-major, and a texel word is
  `mem_word(base + ((y * width + x) << 4) + (c << 2))`, i.e. the same synthetic 4 GiB space the buffer loads use.
  `image_load` returns the exact texel at `trunc(coords)`, clamped. `image_sample`, `_lz`, `_l`, `_b` normalize
  (`u = s * w - 0.5`), take the 2x2 footprint and bilinear-filter with `a + (b - a) * t` and one rounding per
  operation, clamp addressing. Mip chains, derivatives, LOD bias, unorm/d16 conversion, sRGB and anisotropy are not
  modelled: every sample resolves at LOD 0. `image_gather4_lz` returns the four footprint texels of the single enabled
  dmask channel as v0..v3. `_o`, `_c` (PCF), `_pck`, atomics, stores, non-2D dims, tfe and lwe are refused. The VADDR components before the coordinates are
  skipped per opcode (`IMAGE_VADDR_LEAD`): `image_sample_b` carries a bias and `image_sample_d` four derivatives before `s, t`, and both then sample at level 0 like the other variants; `image_sample_c_lz` stays refused because its result is a depth comparison, not a texel color.
  The model is a CPU-reference model: "equivalent" here means the lifted HLSL and the ISA reference agree on it, not
  that the image unit behaves like hardware. The GPU stage replaces the helpers with real texture bindings.
- MIMG field layout, measured with `llvm-mc --show-encoding` on gfx1030. The previous decode was wrong:
  dim = w0[5:3], dmask = w0[11:8], unorm = w0[12], glc = w0[13], tfe = w0[16], lwe = w0[17], opcode bits 18..23 plus
  w0[24:25], vaddr = w1[7:0], vdata = w1[15:8], srsrc = w1[20:16] * 4, ssamp = w1[25:21] * 4, a16 = w1[30].
  The nsa form is a 12-byte instruction whose third dword carries up to three extra address VGPR numbers, one byte each;
  llvm-mc refuses to decode those words but its encoder produces exactly this shape, so the layout is verified by
  assembling and comparing bytes (`vectors.py` decoder cases pin the observed words).

## 15. Compute mode: the Game Init compute shaders

The 42 shaders the runtime hands to `CreateComputePipelineStateX` during Game Init (from the runtime dump, all of
them `im:` records in `shaders.rpf`, sha256-identical to the dump) now lift end to end.

- **Measured.** `python3 cs_gate.py <compute dump dir> <shaders.rpf> <workdir> <out.json>` over the 42 (numthreads
  from PSV0, FSSM+0x13C agrees 42/42; 35 at [8,8,1], 7 at [16,16,1]): dxc+dxv valid 42/42, workgroup-equivalent
  42/42, 512..11,904 words compared per shader over two group ids (`evidence/compute-lift/cs_gate.json`). The driver
  kept with the dump (outside this repo) no longer lifts compute: it hands the lifter only ISG1/OSG1, and
  the input layout now comes from the compute descriptor, so it reports `unsupported cs_rsrc2_missing` 42/42. That
  is deliberate: the descriptor is the only source of truth for the layout, and guessing it for a driver that does
  not pass it is what the earlier review rejected. cs_gate.py is the gate command.
  Regression gates unchanged: `parity_gate --stride 66` 404/404 and 403/403, `measure --count 100` 24/100 compiled
  and 24/24 equivalent with the same unsupported reasons, `vectors.py` exit 0 (`evidence/compute-lift/`).
- **Input layout from COMPUTE_PGM_RSRC2** (FSSM+0x138), not from the disassembly of one prologue. Measured against
  all four descriptor values in the set (`0x098a`, `0x098c`, `0x1098a`, `0x138a`) and against the registers each
  shader actually reads: user_sgpr = `(rsrc2 >> 1) & 0x1F`, TGID x/y/z enables at bits 7/8/9, TIDIG_COMP_CNT at
  bits 11..12 (component count minus one); the LDS size field at bits 15..23 reads 2 for the four
  double-downsample shaders, and the model does not use it. The group id SGPRs start at
  `user_sgpr` and take the next slots in x, y, z order for the enabled dimensions only; the thread id VGPRs are
  v0..v(TIDIG_COMP_CNT). So the 16 array shaders (`0x138a`, 5 user SGPRs, xyz, 3 components) read s5/s6/s7 and
  v0..v2, the 21 two-dimensional mipmap shaders (`0x098a`, 5 users, xy, 2 components) read s5/s6 and v0/v1, the
  four double-downsample shaders (`0x1098a`, 5 users, xy, 2 components) read s5, which their prologue copies to
  s2, and then s6, and `CS_UIOverlayAlphaCompensation` (`0x098c`, **6** users, xy, 2 components) reads s6/s7
  with s5 a user constant. An earlier revision hardcoded s5..s7 for all 42; the negative control is that shader:
  its lift now declares `uint s5 = _rc(0u, 5u); uint s6 = gid.x; uint s7 = gid.y; uint v2 = 0u;`, which is what
  its disassembly uses, and equivalence still passes because the reference applies the same descriptor
  (`evidence/compute-lift/nc_ui_overlay_alpha.hlsl`).
  The same prologue shows `s[4:5]` is a descriptor pointer whose high word the shader zeroes itself, so descriptor
  addresses live in the low 4 GiB of the synthetic space.
- **Images.** dim 5 (`SQ_RSRC_IMG_2D_ARRAY`) takes a third address register as the slice; the address formula is
  `base + ((((slice * height + y) * width + x) << 4) + (c << 2))`. The slice is a float register in the source,
  so it goes through `img_int(f(v))` for sampling and through the raw integer for stores. `image_store` writes raw
  dwords into a `RWByteAddressBuffer` at register(u0); every write is by full dwords, and no UNORM/sRGB conversion
  is modelled because the model does not decode formats. Reads after a store in the same shader see the store,
  because `Mem` is a real word array with the section-14 `mem_word` formula as the untouched value.
- **LDS.** `ds_write_b32`, `ds_read_b32`, `ds_read2_b32` and `s_barrier` lower to a 4 Ki dword `groupshared`
  array; ds offsets are bytes, ds_read2 offsets are dwords (the pair 16, 17 in `CS_DepthDoubleDownsample*` is only
  a 2x2 box in dword units, and llvm-mc accepts the non-4-aligned 17). The decoder's `ds` field layout was wrong
  (vdst from a mid-word byte, both offsets from the second dword); the layout now matches llvm-mc
  `-show-encoding` on gfx1030 word for word (`offset0 = w0[7:0]`, `offset1 = w0[15:8]`, `gds = w0[16]`,
  `addr = w1[7:0]`, `data0 = w1[15:8]`, `data1 = w1[23:16]`, `vdst = w1[31:24]`). Parity needs no operand
  comparison for `ds` (name only), which is why the wrong layout survived until here.
- **Cross-lane ops.** `ds_swizzle_b32` and `v_readlane_b32` are lane permutations of the value in the address
  register (LLVM's `__shfl_xor` lowering); both are lowered through a groupshared scratch round trip with two
  barriers (`_sput`, barrier, `_sget`, barrier), so every lane reads the value each peer held before the operation.
  The BITMASK_PERM pattern decodes as `((lane & and) | or) ^ xor` with and = imm[4:0], or = imm[9:5],
  xor = imm[14:10], verified by assembling `swizzle(BITMASK_PERM, "0pppi")` and `"1pppi"` with llvm-mc and reading
  the immediate back; only the XOR permutations measured in the 42 are modelled (SWAP 1/2/8/16, "pippi", "ippip"),
  and QDMode (imm bit 15) is refused. `v_readlane_b32` writes an SGPR and takes a literal lane; the Mipmap4 shaders
  read lanes 0, 4, 32 and 36, which needs a 64-lane wave, so the model treats a whole [8,8,1] group as one wave64.
  **Wave size is the one input assumption the CPU model cannot test** (the reference and the lift share it), so
  the stage-2 GPU readback (section 6) is the arbiter.
- **Exec masks.** `v_cmpx_*` writes only EXEC on GFX10 (llvm-mc rejects an explicit vcc destination), and in a
  compute shader it lowers to `if (!(cond)) { return; }`; the following `s_cbranch_execz` is then never taken,
  which is what `branch_taken` reports. An inactive lane touches neither registers nor memory, so returning models
  it exactly. A barrier, swizzle, readlane or second `v_cmpx` after such a return would be a divergent barrier, so
  the lifter refuses those instead of emitting code the model cannot back.
- **Workgroup equivalence.** `evaluate.cs_workgroup` runs every thread of the group in segments split at
  `s_barrier`, `ds_swizzle_b32` and `v_readlane_b32`, requires all live threads to stop at the same point, and
  compares every written UAV word and every groupshared word between the ISA reference and the lifted HLSL, with
  the section-2 comparison rule. `run_hlsl_cs` splits the same segments in the lifted text and refuses a barrier
  nested inside control flow.
- **Defects fixed on the way.** The lifter's vop3 `v_cndmask_b32` template carried `%a`/`%b`/`%c` markers that
  `subst` never consumed, so it emitted invalid HLSL whenever it was reached; the ISA reference had no vop3
  `v_cndmask_b32` and dropped the `vcc_lo` argument of the vop2 form; `v_nop` was unsupported in the ISA
  reference; `s_waitcnt_vscnt` was unsupported in both.
- **Source hashes at measurement time (2026-12-02, sha256 16 digits):** amdgcn.py 77232ae800b29575, corpus_census.py
  b3d7008cb7f5c40d, cs_gate.py 930e67f2a7d7986a, evaluate.py 9ffeee55c40259c6, exe_dxbc.py b585208d0e4c51db, lift.py
  6ca8819f06455dc9, measure.py c67164fef3e331d5, parity_gate.py 816750fba5b69952, rpf9_shaders.py 7cc8b98a3406aafc,
  vectors.py f2905695b2299ba5.

## 16. Compute binding plan: user SGPRs -> root signature

`python3 binding_plan.py build <compute dump dir> --names evidence/compute-lift/cs_gate.json` writes `compute_binding_plan.json`
for the 42 Game Init compute PSOs from the runtime dump (`cs-<sha>.bin`, `rs-<sha>.bin`, `calls.tsv`); `verify` rebuilds it
and compares byte for byte (identical for the run4, run2, prev-6, prev-7 and first dumps). `cs_gate.py` checks every shader's
RSRC2 against the plan before lifting and reports `plan_mismatch` (`evidence/compute-binding-plan/cs_gate.json`: 42/42 valid, 42/42
equivalent, 0 plan mismatches).

- **Root signatures (RTS0 1.1, parsed from the blobs).** `6d7fd31d...` (41 shaders): one descriptor table, ranges SRV t266,
  UAV u23, CBV b27, all space 1, one descriptor each, `DESCRIPTORS_VOLATILE`, appended; 22 static samplers. `16a31657...`
  (CS_UIOverlayAlphaCompensation): a table with UAV u55 space 1, then 1 root constant at b502 space 0; 22 static samplers.
- **SGPR layout.** s0..s3 belong to the driver: no shader reads one before writing it (the generator refuses otherwise).
  Root parameters follow from s4 in parameter order: a descriptor table takes 1 SGPR, the low word of the table address (every
  shader runs `s_mov_b32 s5, 0` before `s_load_* s[4:5]`; the generator refuses a table load before that), a constants
  parameter takes one SGPR per 32-bit value (s5 for `16a31657`, read by the shader before it zeroes s5). 4 + 1 = 5 and
  4 + 2 = 6 are the USER_SGPR counts of all 42 RSRC2 values. Group-id SGPRs follow the user SGPRs (section 15).
- **Not proven, refused.** Root CBV/SRV/UAV parameters (their SGPR width), and constants wider than one value; neither occurs here.
- **Table slots (`isa.table_slots`).** Every table load sits on a 32-byte boundary: `s_load_dwordx8` image descriptors and
  one `s_load_dwordx4` buffer descriptor. The kind comes from the op that consumes the loaded descriptor: `image_sample*`/
  `image_gather*` -> srv, `image_store` -> uav, `s_buffer_load*` -> cbv, `image_load` alone -> `image_read` (SRV or
  read-only UAV; the ISA cannot tell). The mipmap shaders read slot 0 srv, slots 1..k uav (one per mip), slot k+1 cbv, up to six
  slots; CS_CopyDepthStencil reads two image_read slots and two uav slots. The lifter (S4b) binds by slot from this list; neither
  the root signature nor the shader's own declarations give the slot:
  - RS registers are not the shader's: `6d7fd31d` declares t266/u23/b27, the shaders' PSV0 binds use t260/t266/t267/t278 and
    u19..u55 (b27 matches). The RS only fixes the user SGPR layout.
  - Slots have gaps: CS_DepthDownsample has one UAV (u53) and puts its cbv in slot 4 (slots 2 and 3 unread); u53 sits in slot 1
    there, slot 3 in CS_DepthCopyDownsample and slot 2 in CS_DepthCopyDoubleDownsample. Within a shader the slots run srv, uav,
    cbv, but the positions come only from the ISA.
  - Per-kind counts agree 42/42: PSV0 SRV/UAV/CBV binds (samplers and the b502 root constant left out) equal the slot kinds
    with `image_read` counted as SRV. The two `image_read` shaders (CS_CopyDepth: 1 SRV + 1 UAV, CS_CopyDepthStencil: 2 + 2)
    have every declared UAV already in a uav slot, so their `image_read` slots are SRVs; S4b resolves them that way and
    refuses a shader whose counts disagree (re-measured for this section).
- **Negative controls.** A plan whose `16a31657` loses its root constant fails `tests/test_binding_plan.py` and makes
  `cs_gate.py` report `plan_mismatch` for that shader; with the RSRC2 count check in `layout()` removed, the unit test that
  feeds RSRC2 one SGPR short fails.

## 17. GPU-path bindings: the compute lifter loads through the plan

`lift.lift_function(code, "cs", sig, bindings=layout)` emits a second HLSL for each compute shader: the same body, but every
memory access goes through a declared resource instead of the CPU reference model (`g_mem` ByteAddressBuffer, `g_out`
RWByteAddressBuffer). The CPU model stays the evaluator's subject (`cs_gate.py`, unchanged, 42/42).

- **Layout** (`gpu_bindings.layout`). Slots come from `compute_binding_plan.json` section 16. `image_read` resolves to SRV
  (measured there); two kinds on one slot, or a kind with no PC binding, are refused. Each slot gets a per-kind ordinal and a
  register: the base register and space of the game root signature's range for that kind (`t266`/`u23`/`b27` space 1 for
  `6d7fd31d`; `u55` space 1 for `16a31657`), plus its ordinal. Counts are the slots used, not the game's declared 1.
- **Declared resources.** SRV slots are `Texture2D<uint4>` (or `Texture2DArray<uint4>`), UAV slots `RWTexture2D<uint4>`,
  CBV slots a `cbuffer` of `uint4` sized to the largest byte offset the shader reads. `16a31657` keeps its root constant:
  `cbuffer g_rootc : register(b502, space0)`. Texel size is 16 bytes, the model's layout.
- **Body rewrite.** A table load (`s_load_* sX, s[4:5], off`) records slot = off/32 and emits no words; the image op that
  consumes `sX` loads through that slot (`Texture2D.Load`, `RWTexture2D[i]`) and takes its width/height from
  `GetDimensions`, replacing the descriptor dword the CPU model reads. `s_buffer_load_*` becomes a dword read from the CBV
  (`_pick(g_cbN[i >> 2], i & 3)`). Sampling keeps the reference bilinear math (`img_sample4`) on real loads, so the GPU path is
  the same function as the evaluator, not a second model. A scalar register that is neither a group id, a root constant, nor
  written by the shader itself is refused (`gpu_sgpr_sN`), and so is a table load outside the plan or with a non-zero soffset.
- **Root signature contract.** `gpu_bindings.signature` writes one RTS0 1.1 blob per shader: one descriptor table with
  **one range per ISA slot, `count` 1, register = the kind's base register plus its ordinal, space = the game's, and
  `OffsetInDescriptorsFromTableStart` = the slot number**, so PC table index = ISA slot; plus the constants parameter
  `b502` where the game has one. (All-zero offsets would stack SRV, UAV and CBV on table index 0 and make the heap
  unrepresentable; review finding, class A.) `binding_plan.root_signature` parses the blob back, so the emitter and the S4a
  parser agree by construction.
  Two checks run on every shader:
  - `signature_matches(blob, layout)` re-parses the blob and requires one range per slot at that slot's offset, count 1,
    that slot's kind/register/space, no extra range, and the root constant unchanged. This is the offset check the review
    asked for; a shifted blob fails it.
  - `problems(game_rs, layout)` compares with the game root signature for the PSO on the part the game actually fixes:
    parameter kinds and order, the base register and space of each kind used, and the root constant.
  **What is deliberately not equal to the game signature** (`gpu_bindings.differences`, reported per shader):
  the 22 static samplers are dropped (the path samples with the reference filter and declares no sampler), each game range
  with count 1 is split into one range per slot, and the game's own offsets beyond a range's count are not used because its
  declared ranges do not describe the per-shader slot kinds (`6d7fd31d` declares CBV at table offset 2 while the mipmap
  shaders read UAV there; section 16). `widening` names the count change for 30 of 42 shaders.
- **Measured** (`gpu_gate.py <runtime dump dir> <shaders.rpf> <workdir> <out.json>`): 42/42 lift, declare resources only from the
  plan, carry no `g_mem`/`g_out`, match their own signature (`signature_matches` empty on all 42, 0 binding mismatches), and
  pass dxc and dxv **with that shader's blob attached (`-setrootsignature`)**, so the compiler validates the resources
  against the emitted root signature, not against nothing. The CPU gate is unchanged: 42/42 valid and 42/42 equivalent.
- **Negative controls.** (1) A plan with slot 1 of `CS_Texture2DArrayMipmap1_R` relabelled `cbv`: the lifter refuses that
  shader (`image_store_on_cbv`), gpu_gate 41/42. (2) `gpu_gate.py ... --mutate-blob` shifts every emitted table offset by
  one: 42/42 `binding_mismatch` (`no emitted range at table offset 0`). (3) One shader compiled with a blob whose UAV range
  names `u301` instead of `u300`-class register: dxc rejects it (`error: validation errors`), proving the attachment
  validates. Unit tests refuse an unknown slot kind, two kinds on one slot, a table load outside the plan, a game root
  signature with a kind range removed, a shifted offset, a wrong range register, and two ranges for one kind; and require
  the math helpers shared between the two preludes to stay byte-identical.
- **Not covered yet.** Sampler state: `image_sample_l`'s sampler descriptor (`ssamp`) and the descriptor's own format are not
  consumed; the path assumes 16-byte texels and the reference bilinear filter. Real output still needs the GPU readback gate
  of section 6; S5 wraps these DXIL modules into PC compute PSOs with the signature above.

## 18. Typed buffer fetch: the format is in the instruction, not in a descriptor

A typed fetch (`tbuffer_load_format_*`) reads one element from the buffer the resource descriptor names and converts it to
the four 32-bit values a shader consumes. `buffer_load_format_*` (MUBUF) takes its format from the resource descriptor, and
dword 3 of that descriptor is only known at pipeline creation: 60 of the first 100 MS records carry such a load and 90 of 90
loads read dword 3 through a pointer in user SGPRs, so no offline translation can be honest and the class stays
`needs_descriptor`. MTBUF is the other case: **the format is a field of the instruction** (word0 bits 25:19), so a record
that carries a `tbuffer_load_format_*` states its own conversion and the lifter can model it.

**The table.** `amdgcn.MTBUF_FORMATS` holds the 77 names AMD assigns to that field, in the order llvm-mc 22.1.8 emits them
(`0xE8081000 + (id-1)*0x80000` for ids 1..77). `mtbuf_spec(id)` splits a name into its channel widths and its number
format. The widths are taken **from the name's last token to its first**, because AMD names the channels from the highest
bits: `R11G11B10_FLOAT` is `10_11_11`, and `10_10_10_2` has its 2-bit channel in the lowest bits (so `2_10_10_10_UNORM` is
DXGI's `R10G10B10A2_UNORM` bit for bit). Modelled: 1, 2 and 4 channels of 8, 16 and 32 bits, `10_10_10_2`, `2_10_10_10`.
Refused, never guessed: the 3-channel packed layouts (`10_11_11`, `11_11_10`) and `32_32_32` as `mtbuf_layout_<name>`, a
store as `tbuffer_store_format_<name>`, `idxen`/`tfe`/`offen=0`, and an id outside the table as `mtbuf_format_<id>`.

**One description, three renderings.** The number formats convert as: UNORM `x/(2^n-1)`, SNORM `max(s/(2^(n-1)-1), -1)`,
USCALED/SSCALED `float(x)` with a sign-extended `x` when signed, UINT/SINT the bits themselves, FLOAT `f16tof32` for 16 bits.
`evaluate/harness.py` holds that rule as the ISA reference (`mem_byte`, `mtb_bytes`, `mtb_conv`, `mtb_pad`); `lift/lifter.py`
emits the same rule as HLSL from the same table with `lift/prelude.py` (`PRELUDE_TYPED`: `_ldb`, `mtb_sx`, `mtb_uscale`,
`mtb_sscale`, and `mtb_norm` for the two normalized formats); and the address is the one the record computes,
`base(srsrc) + soffset + vaddr + offset`, read byte by byte from the same `g_mem` window the untyped path already uses.
Components the format does not have read as 0 for x/y/z and 1 for w.

**The normalized conversion is integer arithmetic, not a division.** A float division by `2^n-1` is correctly rounded on the
CPU but lands 1 ULP off the exact quotient on the device (measured: 126 of 256 codes of `8_8_8_8_UNORM`, 512 of 65536 of
`16_16_16_16_UNORM`, every format of the corpus affected), so the emitted helper builds the bits itself. Because `1/(2^n-1)`
is `2^-n + 2^-2n + ...`, `x/(2^n-1)` is the n-bit pattern of `x` repeated: the helper takes the exact quotient scaled by `2^32`
as `x*k + (x*r)/d` with `k = floor(2^32/d)` and `r = 2^32 mod d` (both constants of the format), then normalizes that 32-bit
fixed-point value with `firstbithigh`, drops `b` bits, and rounds up when the highest dropped bit is set. A tie cannot occur:
the tail below the fixed-point value is never zero, so a dropped half is always more than half. `x >= d` is exactly 1.0,
`x == 0` is 0.0, and SNORM takes `|s|` over `2^(n-1)-1`, applies the sign and clamps at `d` before the same normalisation.
`evaluate/harness.py` carries a Python twin of the same integer helper (`mtb_norm`/`mtb_unorm`/`mtb_snorm`), so the interpreter
executes the emitted text; the exact rational rule stays as the reference the twins are checked against (`mtb_conv`,
9,684 codes, 0 mismatch).

**Measured** (`evidence/mtbuf-typed-fetch`): of the first 100 MS records, 78 carry 178 MTBUF loads (8_8_8_8_UNORM 82,
16_16_SNORM 49, 8_8_8_8_UINT 37, 2_10_10_10_UNORM 10) and all 178 now lift with a modelled conversion, 0 refused. Whole-record
lift on that sample stays 0 of 100 because the sample's records stop earlier (`v_mbcnt_lo_u32_b32` 61,
`v_readfirstlane_b32` 39), which is measured, not assumed. `vectors.py` checks 9,684 codes over every (number format, width)
pair against exact rational references (exhaustive for 8, 10 and 2 bits, 4096 of 65536 plus the edges for 16 bits) and runs a
lifted load through the ISA reference and the emitted HLSL on four lanes for all 60 modelled formats.

**The device gate** (`gpu/parity_gpu.cpp --typed`) runs two jobs per format on the same bytes: one binds them as the typed SRV
of the matching DXGI format, reads `float4`/`uint4` and stores the result; the other reads the bytes as a `ByteAddressBuffer`
through the *emitted prelude and the emitted expressions* (`lift.PRELUDE` plus `mtb_field_expr`/`mtb_convert_expr`/`mtb_pad_expr`)
and stores its own result. Both are compared with each other and with the model: 38 formats, 275,456 words per side, **0
mismatch both ways**, 76 jobs in one run of 0.9 s on the RX 6800 XT. A probe that only compared the hardware conversion against
the Python model would not have caught the 1 ULP difference of the float division above (it did not: that probe was 0 mismatch
while the emitted text was 1 ULP off), which is why the emitted rendering runs on the device too. The read-back also covers the
padding rule and the packed `R10G10B10A2` layout. USCALED, SSCALED and `10_10_10_2` have no DXGI counterpart and stay model-only
until a shader asks for them and a console readback exists; they are labelled as such wherever they are reported.

**What the vectors can and cannot catch.** `mtbuf_ops` and `mtbuf_model` compare two renderings of one table, so an arithmetic
mistake in one of them fails (negative control: a wrong `2^n-1` gives 1,552 mismatches) but a *relational* mistake in the table
itself does not: swapping two ids leaves both sides consistent. The table is therefore pinned to llvm-mc 22.1.8
(`--triple=amdgcn-amd-amdhsa --mcpu=gfx1030`, both directions, 77 names, ids 1..77 monotone, id 0 invalid, 78+ invalid) in
`tests/test_mtbuf_decode.py` as golden data, and swapping two ids fails that test. The device probe catches the same class from
the other side: with the width order not reversed, `2_10_10_10_UNORM`/`_UINT` fail 8,183 of 275,456 words and every other
format still passes.

**Not covered.** USCALED/SSCALED/`10_10_10_2` on the device (above); the resource descriptor's own `NUM_FORMAT`/`DST_SEL`
fields are not read (the instruction states the format, so they cannot change this conversion); the address is dword aligned
by the `_ldb` helper, so a sub-dword element address is read from its enclosing dword exactly as the untyped path already
does; `tbuffer_load_format_d16_*` is decoded (word1 bit 21 is the OPM bit, so the opcodes are distinct) and refused as
`d16 half-precision reads are not modelled` instead of lifting as 32-bit reads, and a 32-bit channel still issues one dword
load per byte rather than one per dword (a follow-up, 4 loads instead of 16 for the moment).

## 19. MIMG data packing and pixel-shader input VGPRs

The full-corpus census at `ff3cfe6` found 44 PS records that compiled but differed from the ISA reference. All 44 came
from two model errors; neither was a f16 conversion defect (the NaN and -65504 words were random lane inputs against
zeros).

- **MIMG data VGPRs are packed.** The data operand of a MIMG op spans popcount(dmask) VGPRs and the enabled channels
  fill them in channel order: `llvm-mc -mcpu=gfx1030` accepts `image_sample v0, ... dmask:0x8` and rejects
  `v[0:3]` with "image data size does not match dmask". The lifter and the ISA reference both wrote channel k to
  `vdst + k`, so the parity check could not see it; 32 of the 44 records were this. Loads, samples and stores, CPU
  and GPU paths, now use the packed slot. Gather4 still returns four VGPRs for its one channel.
- **PS input VGPRs come from SPI_PS_INPUT_ENA at FSSM+0x248.** The hardware preloads the enabled fields in this order and
  width: persp sample/center/centroid (2 each), persp pull model (3), linear sample/center/centroid (2 each), line
  stipple, pos x/y/z/w float, front face, ancillary, sample coverage, pos fixed point (1 each). Measured over the 12,101
  PS records: every value has bit 1 (persp center) set and no bit above 15, and 12,100 have every `v_interp_p1/p2`
  i/j operand on an enabled barycentric pair of that layout. The other 12 records read position or front face as an
  entry value, which the lifter rendered as `0u`; each of them declares `SV_Position`, and the two that read front
  face declare `SV_IsFrontFace`, in ISG1.
- **Lowering.** pos x/y/z -> `asuint(SV_Position.xyz)`; front face -> `isfront ? 1u : 0u`, because the hardware only
  promises nonzero for a front face (the game compiles it as `v_cmp_ne_u32 0, v`). The evaluator feeds the reference a
  lane-random nonzero front-face word on odd lanes and 0 on even lanes, so a shader that uses the word itself, not its
  zero test, fails equivalence (unit test). Refused, not guessed: raw barycentric reads (`ps_input_persp_center_*`),
  pos w (`ps_input_pos_w_float`: whether the word is w or 1/w is not measured), every other field, a VGPR outside the
  layout (`ps_input_uninitialized`), and a PS with no input enable (`ps_input_ena_missing`). In block mode a VGPR read
  before a later block writes it is a loop-carried value; it is refused only if nothing writes it.
- **Census.** A refused instruction is skipped, so its destination VGPRs count as written; otherwise each refusal
  produced a second, false `ps_input_uninitialized` for the next read.
- **Measured** (`blocker_census.py`, full corpus, on top of `e9e49d1`): compiles 1,416 -> 1,416, lift clean 1,421 ->
  1,421, equivalent 1,363/1,407 -> 1,407/1,407, PS 1,127/1,171 -> 1,171/1,171. No record lost compile; no other class
  lost unlocks. New
  refusal classes, all on records already blocked: `ps_input_pos_w_float` 1,963, `ps_input_uninitialized` 16,
  `ps_input_persp_center_0` 5, `ps_input_persp_center_1` 1. `measure.py --count 100` 24/100, 24/24;
  `exe_dxbc.py` 10/10/10; `cs_gate.py` 42/42 valid, 42/42 equivalent; `gpu_gate.py` 42/42, 0 binding mismatches.
- **Negative controls**, each in a scratch copy, unit tests plus the 44 records: lifter dmask back to `vdst + k` ->
  unit test fails, 8/44 equivalent; reference dmask back -> fails, 8/44; inputs rendered `0u` -> fails, 32/44;
  `svpos.x` and `.y` swapped -> fails, 41/44; front face never zero in the evaluator -> the back-face unit test fails.
- **Not compared (9 CS records).** Five are a lone `s_endpgm` (`clothSkinning`, `CS_ScreenProbes_ResolveRays_Voxels`,
  `VfxNoisePerlinCS`, `CS_FinalStage_FlushTransitions`, `CS_FlushDummy`): nothing to compare.
  `CS_UpdateIndirection` returns when `(cb & mask) > 5`, which both random workgroups take, so neither side writes a
  word. Three `RiverSimPacket` records loop over a constant-buffer count; the reference stops at its 200,000-step cap
  (`isa_branch_loop`). None is a lifter defect; the last four need chosen constant-buffer inputs to be compared.

## 20. The vertex fetch call (`s_swappc_b64`)

788 VS records start with `s_swappc_b64 s[4:5], s[4:5]` (630 at the first instruction) or, after an exec prologue,
`s_swappc_b64 s[12:13], s[12:13]` (158). RDNA2 semantics: `D.u64 = PC + 4; PC = S0.u64`. The target is the address in
a user SGPR pair, so the called code is not in the record: it is the vertex fetch subroutine the driver builds from the
input layout, which loads the vertex attributes into VGPRs and returns with `s_setpc_b64` to the saved address.

- **Layout, measured over the 788.** The reads of VGPRs that nothing in the record writes, against ISG1: every attribute
  register the shader reads (non-zero ISG1 read mask) gets four VGPRs from v4 on, in register order, and a register
  the shader never reads gets none. 787/788 records read only VGPRs inside that layout (585 read exactly its used
  components); the one that does not reads v20, outside every attribute. The plain rule "four VGPRs per ISG1 register"
  fits 785/788 and fails exactly on the records with an unread register in the middle (`VS_Rage_TransformUnlit`:
  NORMAL unread, COLOR at v8). No record reads v1 or v2; all 99 that read v3 declare `SV_InstanceID` and none of the
  others does; the 4 that read v0 declare `SV_VertexID`.
- **Return address.** No record reads the saved pair after the call before overwriting it, except one
  (`VS_corona_simple_reflection`, `s_or_b64` at 252); that one is refused.
- **Lowering.** At the call site each fetched VGPR becomes `asuint(inR.c)` of an entry parameter `inR` typed and named
  from ISG1 register R; v3 is `SV_InstanceID` when ISG1 declares it. Refused, not guessed: a call outside VS, a
  second call, a call after a branch or inside a loop, a read of the saved address, a read of v1, v2 or of v3 without
  `SV_InstanceID`, and a read of a VGPR no fetch slot or instruction writes (`vs_input_uninitialized`).
- **Reference model.** `evaluate.Isa` takes the fetch writes from `evaluate.vs_fetch_writes`, a separate
  implementation of the layout, and at the call writes `interp_value(lane, R, c)` to the slot VGPRs and `PC + 4` to the
  saved pair; the HLSL side binds `inR` to the same words. Without a fetch model the reference refuses the call.
- **Measured** (`blocker_census.py`, full corpus, on top of `eb07a99`): compiles 1,416 -> 1,738 (+322, the class's
  unlock count), equivalent 1,407/1,407 -> 1,729/1,729, VS 159 -> 481 compiled, all equivalent. The class is gone; the
  unlock counts of `mubuf_idxen` (9 -> 242) and `vop3_modifier` (137 -> 174) rose, `vs_input_uninitialized` blocks 5.
  `measure.py --count 100 --lanes 16` 30/100, 30/30; `exe_dxbc.py` 10/10/10; `cs_gate.py` 42/42; `gpu_gate.py` 42/42.
  The first census of this change compiled only 213 of the 322: `render()` assigned `v0 = vid` without declaring v0
  when nothing reads v0; it now assigns it only when v0 is declared.
- **Negative controls** (scratch copy; `tests/test_vs_fetch.py` plus every fourth of the 788 records): a slot for an
  unread register -> 3 tests fail, 3 records not equivalent; fetch base v0 -> tests fail, no record lifts; instance id
  from v2 in the evaluator -> 2 tests fail; return-address check off -> the refusal test fails.
- **GPU gate.** `gpu/parity_run.py` now lifts with `lift.record_signature`. Its PS oracle feeds the position of pixel
  (0, 0) of the full-screen triangle (0.5, 0.5, 0.0) and a back face (that triangle winds counter-clockwise on screen);
  the device has not run it yet. VS records with fetched attributes or an instance id are refused there
  (`parity_vertex_inputs`): the harness draws without an input layout.

## 19. Depth and null exports, and the per-lane EXEC model

The PS sample's remaining wall after the texture class was not an instruction the lifter
had never seen: it was the export of depth, the null end marker, and the per-lane EXEC that
a pixel shader uses to kill pixels. llvm-mc on gfx1030 names the two export targets the
decoder had no entry for: `exp mrtz v0, off, off, off done vm` (target 8) and
`exp null off, off, off, off done vm` (target 9), measured on the corpus words
`f8001881 00000000` and `f8001890 00000000`.

- **mrtz** exports depth in component x. The lifter declares `float mrtz : SV_Depth;`
  in the output struct and emits `o.mrtz = asfloat(<src>);`. A compressed mrtz, a
  component other than x, or a null export with a component enabled is refused
  (`exp_mrtz_flags`, `exp_null_components`), never guessed. The value is snapshot into
  a top-level temp (`mz1`) so an export inside a branch reads the value the instruction saw.
- **null** exports no value: the lifter emits no statement for it. The first 600 PS records
  carry 183 null exports and 44 mrtz exports, every one component x only and none
  compressed; before this model both targets were refused.
- **v_cmpx_*_f32** in graphics stages clears the lane's EXEC bit when the compare is false
  (`exec_lo = exec_lo & ~(1u << lane)`, the 64-bit form through `exec_hi`), and every
  side effect after it is predicated on that lane's bit, on both sides: VGPR writes
  (`vw`), image loads, data-share reads, typed fetches, the vertex-fetch attribute writes,
  image stores, data-share writes and the export snapshots. The lifter decides "this record
  predicates" once, from `masks_exec`: any `v_cmpx_*`, any `s_and_saveexec_b64` or `s_or_saveexec_b64` (whose
  saved destination need not be EXEC itself), or any sop1/sop2/sopk whose destination is
  126/127 (pair ALU, scalar ALU or move, `s_mov_b64` included, one vectors row per writer, and for the mov two rows: a literal that kills every lane and one that keeps them all). CS keeps the return model it was verified
  with: a CS `v_cmpx` still ends the lane, and CS writes are never predicated.
- **Pixel validity is the EXEC at the last `vm` export**, which is the ISA's rule
  (RDNA2 ISA 11.2.1, Pixel Shader Exports: the mask from the final export with VM set is
  used; an export to NULL updates the mask without sending data). Every export with
  `vm` set, the null target included, writes a top-level `valid = exec_test()`, and a PS
  whose `valid` is 0 at the end emits `discard;` instead of its outputs, so a lane killed
  before or between exports produces nothing on either side. The ISA reference carries the
  same bit (`self.valid`) and drops its records when it is 0 at `s_endpgm`.
  `evaluate/harness.py` reports a discarded lane as `out["@discard"]`, and
  `measure.equivalence` compares the kill decision first: a dead lane must discard on both
  sides, then every component the ISA exported is compared. A live lane whose export never
  fired contributes nothing to compare, and a record that exports nothing at all (198 PS
  records whose only export is `exp null`) stays not checked.
- **EXEC is a real register on both sides.** A write whose destination is 126 or 127 lands in `exec_lo`/`exec_hi`, whether it is a pair (saveexec, `s_and_b64`, `s_or_b64`, `s_mov_b64`) or a 32-bit scalar ALU or move (`s_and_b32 exec_lo, ...`, `s_mov_b32 exec_lo, ...`), and every read of 126/127 reads them. The ISA reference carries the same mapping in its source and destination helpers. Without it a scalar write to EXEC disappeared into a plain `s126` on both sides, so equivalence could not see it; the review measured 928 lift-clean PS records that write EXEC with `s_and_b64`/`s_mov_b64`/`s_and_b32` after the first `v_cmpx` and before a `vm` export.
- **saveexec with dst == src** read the source through the destination before this model:
  `s_and_saveexec_b64 s0:s1, s0:s1` wrote `s0 = exec_lo` and then used `s0` as the
  source, so the AND consumed the exec it had just saved. The emitter now snapshots the
  source pair into temps first, which is what the ISA reference already did;
  `PS_Copy_SRV_To_Depth_6fb26b7c` was the measured case.
- **EXEC high half** follows the wave size now that the lifter reads the FSSM wave32 bit:
  both the emitted `exec_hi` initial value and the ISA reference start at 0 for wave32 and
  all ones for wave64, so a `saveexec` plus `bcnt` on a wave32 record cannot count a high
  half the hardware does not have.
- **Preloaded PS VGPRs.** The hardware preloads the SPI_PS_INPUT_ENA fields into VGPRs and
  the shader reads them as inputs (`ps_input`, section 18's successor). Only the fields the
  model can express (`PS_INPUT_HLSL`: position and front face) keep their lane seed; every
  other VGPR that the shader reads before writing reads 0 on both sides, matching the
  emitted `uint vN = 0u;` declaration. A read of a preloaded VGPR as the destination of an
  `f(d)` instruction now takes the same path, so `v3 = mad(..., v3)` on a preloaded
  register renders `asuint(svpos.y)` instead of the buried register.
- **Equivalence counts the kill decision.** The per-lane comparison checks the valid bit and
  the exported components; a dead-lane export on either side is a mismatch instead of a
  skipped comparison. Array image reads have a memory-free reference twin (`img_load3s`,
  `img_sample3s`, `img_gather3s`) so a 2D-array load evaluates without a `Mem`; that removed the two
  evaluator errors the review found in the WQM group, and the twins read the same synthetic
  words as the memory-backed ones.

**Measured** (`evidence/ps-exec-depth`, before = main `27b6af3`, after = this commit):
full-corpus census, 8 lanes: lift clean 1,743 -> 2,683 (+940, the census bundle 2 predicted
+941), compiles 1,738 -> 2,676, equivalent 1,729 -> 2,471 of 2,471 checked, **0 not
equivalent**. 205 records compile with nothing to compare (196 PS records whose only export
is `exp null` and the 9 CS records with no memory writes that were already in that bucket at
base). `measure.py --stage PS --count 100`: compiles 14 -> 17, equivalent 14 -> 17 of 17
(the three depth-only shaders are checked through their kill decision; the null-only record
among the new compiles has nothing to compare). `measure.py --count 100` 30/30,
`exe_dxbc.py` 10/10, `parity_gate.py --stride 66` 404/404 and 403/403,
`corpus_census.py` 26,503 / 26,698 / 44,407,042 unchanged.

**Gates.** `vectors.py` gains `exec_ops` in `vectors_exec.py`:
- a program that interpolates an input, kills lanes with `v_cmpx_lt_f32`, writes a colour
  under predication, restores EXEC with `s_or_saveexec_b64` and exports depth: ISA
  reference vs rendered HLSL on 8 lanes, the kill must leave a strict subset of lanes alive,
  and the same program lifted with predication off must fail the comparison;
- a program that writes its export value *before* the kill and never restores EXEC: the set
  of lanes with an export must be identical on both sides, and the same program lifted with
  predication off must produce a different set;
- a null-only program (kill, then `exp null done vm`): the discard must appear exactly on
  the lanes where the ISA's valid bit is 0, and the predicated-off lift must discard none;
- a live export before the kill followed by a depth export with `vm`: the killed lanes must
  produce no output on either side and the live lanes must match component for component.

Removing the `discard` from `lift/render.py` fails the export-after-kill row
(`isa=[1, 3, 5, 7] hlsl=[0, 1, 2, 3, 4, 5, 6, 7]`), removing the null-`vm` update fails the
null-only row (`mismatch=4` on lanes 0, 2, 4, 6), and dropping the ISA's valid clear fails
the valid-mask row (`mismatch=4`). All layers stay green: decoder 60/60 (with the mrtz and
null words pinned), scc 10,752/10,752, per-op 4,411/4,411, programs, pair_ops, texture and
mtbuf models fail=0, 73 unit tests OK (1 skipped).

**Not covered.** Stencil through mrtz component y (`SV_StencilRef`), a compressed depth
export, and a null export with components are refused. A target that did
not fire on a valid lane is written as its declared temp; the comparison skips it because
the ISA has no export there, and the struct return has no way to leave a member unwritten.
The `vw` ternary evaluates the load expression on dead lanes in the emitted HLSL; the GPU
readback stage (section 6) is where that cost gets measured.

## 20. Scalar branches: VCC, EXEC and the per-lane projection

The scalar VCC branch family was the largest blocker left after the FMA-mix slice: `s_cbranch_vccnz`
carried 19,646 records and `s_cbranch_vccz` 7,564 across PS, MS, CS and VS, and both refused in
`lift/tables.py` (`SCALAR_BRANCHES`) and in `evaluate/isa.py` (`branch_taken`). The two EXEC
branches already lifted, but as constants (`s_cbranch_execnz` always taken, `s_cbranch_execz`
never taken), which is only right while a lane cannot reach them with its EXEC bit clear.

**Storage.** VCC is one 64-bit register, the pair `s[106:107]`, and both models keep it that way
now: a pair destination (`s_and_b64`, `s_or_b64`, `s_and_saveexec_b64`, `s_mov_b64`,
`s_cselect_b64`) lands in `vcc_lo`/`vcc_hi`; a single-word destination 106 or 107 lands in the
same two variables; every read of 106 or 107 reads the pair; and a VOPC compare writes VCC and
nothing else. The e32 compare has no destination field, VCC is implicit; the decoder used to fill
a phantom `sdst` from the src1 and opcode bits (`amdgcn.py`, `(w >> 15) & 0x7F`). It was harmless
while nothing read it, and the first version of this slice read it, so every `v_cmp_*_e32` wrote
`s[garbage]` while VCC stayed 0 (a `v_cmp_lt_f32` wrote `s4`), and the ISA model and the HLSL
agreed on that wrong reading. The field is gone from the decode and both sides write
`vcc_lo`/`vcc_hi`; the vectors rows that decode llvm-mc bytes were added for exactly this. The
explicit-SGPR-destination form (`v_cmp_*_e64 sN, ...`) is still refused by the vop3 template
class and has no dst path until it is lifted with its own row. Before the fix the two sides also
shared one older wrong reading: a pair write to VCC landed in `s106`/`s107` while the branch read
`vcc_lo`. VCC starts at 0 on both sides (`lane_regs`), the only initial value the emitted
`uint vcc_lo = 0u;` can carry; the fuzz stays in the SGPRs that produce VCC.

**Branch.** `s_cbranch_vccnz` is `(vcc_lo | vcc_hi) != 0`, `s_cbranch_vccz` is
`(vcc_lo | vcc_hi) == 0`, and the two EXEC branches read `(exec_lo | exec_hi)` instead of a
constant. All four join `SCALAR_BRANCHES`/`TAKEN`, so `plan_control_flow` plans them like the
SCC branches, and the lifter declares `vcc_hi`/`exec_hi` when the condition or a write needs
them.

**Model.** VCC and EXEC stay per-lane on both sides, the projection the oracle has used since
section 19. A branch is evaluated from the lane's own copy; with SGPR-only inputs every lane
computes the same value, so the decision is one decision and matches the wave. A VCC mask built
by a `v_cmp` on vector data is per-lane by construction, and lanes that disagree take different
sides, as divergent GPU threads do. Where that can change a live lane's observable result the
record is not certified: `evaluate.branch_divergence` compares the branch log of every lane the
census runs, and `measure.equivalence` returns `refused: live lanes take different sides at
0x...` instead of a green result. A lane whose EXEC bit is clear is skipped by that comparison,
because its writes are masked on both sides and it owns no exported state. **That argument has
one precondition**: after the join, no lane reads a scalar (SALU) definition from a region the
skipped lane missed. The compiler's structured output does not do that, and a shader that did
would be the one case where the dead-lane exemption hides a wrong scalar. The EXEC branches keep
the same boundary: a branch reached with zero live lanes is not distinguished from the all-one
case, so its effect can only travel through a SALU write inside the skipped region, which the
same precondition excludes. No record in the corpus trips the refusal (every divergence found is
dead-lane only), and the per-lane-mask vectors row pins the rule.

**Array-image prelude.** The graphics prelude had `img_sample2`/`img_load2`/`img_gather2` but not
the 2D-array twins, so the seven lift-clean records that sample an array failed DXC with "use of
undeclared identifier 'img_sample3'". The array helpers are their own prelude block now, shared
by the graphics and compute preludes, and the HLSL interpreter has the matching environment
entries.

**Measured** (`evidence/scalar-vcc-branches`, before = `ae5ab38`, after = this commit), full
census, 8 lanes, jobs 4, 170.6 s before and 187.2 s after:
lift_clean 2,691 -> 2,700; compiles 2,684 -> 2,700; equivalent 2,479 -> 2,490 of 2,490
checked, **0 not equivalent**; classes 239 -> 234; not checked 205 -> 210 (four of the five new
ones are data-dependent loops that never leave the synthetic input set, so the reference
interpreter hits `isa_branch_loop`). The class table loses `s_cbranch_vccnz` (19,646 blocked
records), `s_cbranch_vccz` (7,564), `operand-vcc_hi` (3), `operand-exec_hi` (12) and "dxc: use
of undeclared identifier '*'" (7). Nine records carried a VCC branch as their only blocker and
lift now; the other seven new compiles were lift-clean records blocked only by the missing array
helpers. The VOPC fix moved `PS_BoxBlur_967c2af5_Wrapped` from `isa_branch_loop` to equivalent:
its loop condition reads VCC, which the phantom destination had left at 0.

**Gates.** `vectors_exec.vcc_branch_ops`, twelve rows:
- vccnz taken and vccnz falls through, vccz taken and vccz falls through: a uniform mask from
  `s_cmp` + `s_cselect_b64 vcc, exec, 0` selects one of two exported constants; the ISA and the
  rendered HLSL must agree on all 8 lanes and on the expected constant;
- the pair write: `s_mov_b64 vcc, s[0:1]` with a nonzero pair must branch, which fails on the old
  code where the branch read the seed;
- the high word: a VCC pair with `vcc_lo = 0` and `vcc_hi = 1` must branch, and a saved EXEC with
  `exec_lo = 0` and `exec_hi = 1` must branch, so a reader that ignores the high half fails;
- `s_mov_b64 exec, 0` then `s_cbranch_execz` must be taken, so the export keeps the seeded scalar
  (`0xcdd392c8`); the constant model exports `0x1` on every lane;
- a per-lane mask that splits the lanes must be refused at that branch offset by
  `branch_divergence`, and the same program with a uniform compare must be certified;
- two rows decode llvm-mc bytes (`v_cmp_lt_f32_e32 vcc, 0.5, v1` = `f0 02 02 7c`) through
  `amdgcn.decode` before lifting: the compare must decode with no `sdst` field, `v_cndmask_b32`
  must return `0x3f800000` and the vccz program must export `0x40000000`. Both rows fail on the
  reviewed commit, and `PS_BoxBlur` above is the corpus case they pin.

`python3 vectors.py`: decoder 67/67, scc_expr 10,752/10,752, per-op 4,411/4,411, programs,
pair_ops, exec_ops, vcc_branch_ops (12 rows), texture and mtbuf models all fail=0. `python3 -m
unittest discover -s tests`: 85 tests, OK (1 skipped). `check-comments.py` 0 findings,
`check-file-size.sh` and `check-task-ids.sh` clean.

**Not covered.** The `v_cmp_*_e64` form with an explicit SGPR destination is still refused by the
vop3 template class; it gets a dst path and a decode row when it is lifted. A live-lane divergent
branch is refused rather than modelled: a wave-wide decision needs a lockstep evaluator on both
sides, and that is not this slice. An EXEC branch reached with zero live lanes is not refused
when the skipped region contains a SALU or EXEC write; that is the follow-up the review named,
together with running the dead-lane exemption through a shader that reads a skipped SALU def
after the join.

## 21. Integration of the MS lift: mask branches, SDWA, VOP3 modifiers, indexed loads and the denormal mode

This branch starts from `main` after PR #29, #31 and #35 and adds only the features that lived on
the M8 branch, one commit per feature. Main's scalar-branch model (section 20) landed while this
branch was in review and wins wherever the two touched the same thing. Where both sides modelled
the same thing the main model
stays: the per-lane EXEC predicate, the `s_and_saveexec_b64` destination register, the `uint vK`
seed declarations, and the PS/VS/MIMG work already in main.

**Lift.** `s_sendmsg` message 9 (`MSG_GS_ALLOC_REQ`, present in every MS record) is whitelisted
as having no observable effect and any other id is still refused. `v_readfirstlane_b32` lands in
the SGPR or `m0` the source names; `v_mbcnt_lo/hi_u32_b32` count the mask below or above the
lane. `v_perm_b32`, `v_rcp_iflag_f32`, `s_bitset1_b32` and the `s_cbranch_vccnz/vccz` pair are
modelled, the latter through the real `vcc` pair. `mubuf` index enable scales the index by the
descriptor stride through one rule (`amdgcn.buffer_addr`), and `tfe` stays refused. SDWA is
decoded for VOP1, VOP2 and VOPC (the VOPC destination SGPR lives in SDWA word bits [14:8]) and
inserts through `sdwa_dst`. The VOP3 modifiers have one definition in `lift/modifiers.py`, used
as HLSL text by the lift and as ISA bits by the reference; a VOP3 compare writes the mask pair
at its VDST, VCC when the field is 106.

**Reference.** The evaluator now follows `v0` for the lane id, the same register the lifted
HLSL reads, so a predicated export agrees on every seeded lane. `vcc_hi` joins the pair. The
SP denormal mode is a parameter: `flushed`, `flush_denormal_bits`, `fma_float`, `f2i/f2u`,
`saturate` and `med3` take it, the environment builders pass it, and `vectors.py`,
`parity_run.py prepare` and `parity_run.py compare` take `--denorm flush|preserve`. `rcp`, `rsq`,
`sqrt`, `rcp_iflag` and `v_mul_legacy_f32` stay flushed in both modes because the emitted DXIL
forces them, not MODE. The fused multiply-add keeps the sign of an exact zero result
(0.5 * -0.0 + -0.0 = -0.0) and of a NaN operand. `f16_rne` replaces the RTZ intrinsic for
`v_cvt_f16_f32` and saturates to max finite. Float-to-int follows the manual: NaN and negative
inputs give 0.

**Measured on this tree (RX 6800 XT, vkd3d-proton under Wine, 2026-12-03).**
- `measure.py --count 100 --lanes 16`: compiles 38, equivalent 38/38 (main: 30/30).
- `measure.py --count 100 --lanes 16 --stage MS`: compiles 21, equivalent 21/21 (main: 0 compiles).
- `gpu/parity_run.py prepare ... --stage MS --denorm flush`: 21 lifted, 42 jobs; the device runs
  all 42 with no unwritten word.
- `compare --denorm flush`: plain 21/21 and Gis 21/21, 0 mismatched of the 16,632 words the
  device wrote: 1,019 exported (624 NaN on both sides, where same_word cannot fail, so 395
  decidable) plus 15,613 words the record never exports, expected to stay at the declared default
  0. The default rule is `--default-words expect` (the default); `--default-words skip` restores
  the exported-only comparison and writes a `_defaultskip` file instead of overwriting. The
  summary keeps the three ratios apart: `coverage` = checked/written (1.0), `coverage_exported`
  = exported/written (0.0613), `coverage_decidable` = exported decidable/written (0.0237, the
  arithmetic coverage). Rows carry `words`, `default_words`, `written`, `nan_both`,
  `decidable`, `mismatch` and `default_mismatch`; `checked` (`words` + `default_words`) exists
  only in the summary, and the parity file carries `default_words_mode`.
- `compare --denorm preserve` on a readback whose DXIL sha256 is identical to the flush readback:
  also 21/21 with 0 mismatched of 16,632 words. With the gate's EXEC model, a lane outside the
  mask contributes its declared default (0) in both modes, so the device run no longer separates
  flush from preserve; the mode is exercised by `vectors.py --denorm preserve` (per-path
  negative controls) instead. The historical 18/21 + 3 words under preserve came from the
  pre-EXEC reference, which computed a value for killed lanes; that model was replaced on
  purpose.
- Negative controls: one bit flipped in the readback of record 46 gives plain 20/21 with one
  mismatched word; the same flip on a word the record does not export gives plain 20/21 with one
  `default_mismatch`, so the default rule can fail; one ulp added to every compared word (`--nudge 1`) gives plain 9/21 and
  Gis 9/21 with 361 mismatched words (34 decidable words are +-inf, which the nudge keeps
  unchanged). With the tolerance applied, `--nudge 1 --force-budget 1` passes 21/21 with
  `widest_ulp` 1 and `--nudge 2 --force-budget 1` fails 361 words with `widest_ulp` 2, so
  `ulp_distance` itself is exercised.
- Guard: `compare --denorm preserve` against a `--denorm flush` directory prints
  `{"error": "denorm mode mismatch", ...}` and exits 2 without writing a file. A second
  guard binds the readback to the lifter: prepare saves the lift text it compiled in
  `<d>/hlsl/`, compare compares the text it renders now with that file once per record and
  refuses a mismatch (`{"error": "stale readback", ...}`, exit 2, `evidence/ms-gate/stale.txt`).
  The check runs no compiler and keys nothing by file name, so a dir compared before and
  reused after a lifter change is refused again on the next run; a readback prepared at
  `5f23651` is refused 42 of 42 jobs. It costs 0.36 s on 21 records (9.37 s against 9.01 s
  for the same compare without it). The numbers above come from a readback made at merge
  commit `bb61e82`, the same tree that produced this section.
- Exit code of `compare`: 0 when every compared word matches, 1 when any row has a
  `mismatch` or a `default_mismatch`, when a lifted variant has no readback (`no_readback`) or no
  DXIL (`no_dxil`), and when no variant is `ok` at all (`records` 0, `pass` 0), 2 for the two
  guards above. The last three rules close the vacuous pass: without them a crashed or timed-out
  device run leaves no `.bin`, and the gate reports success without comparing one word.
  `gpu/run.sh` runs both gates through `gate()`, keeps the largest code, and exits with it after
  the diagnostic lines; those (`--mem-offset`, `--nudge`) go through `control()`, which prints
  the code and never aborts.
- `tests/test_parity_default_words.py` pins the two modes without a device: a stubbed lift and
  oracle leave three of four words per vertex unset, so `expect` on a readback holding a nonzero
  word there exits 1 with `default_mismatch` 1, `skip` on the same readback exits 0 with
  `default_words` 0, and both parity files record `default_words_mode`; an exported word off by
  one ulp exits 1 as well. With the exit rule reverted to a bare `return 0`, the two nonzero
  cases fail, so the tests do discriminate.
- `vectors.py` and `vectors.py --denorm preserve`: every section fail=0 including the denorm
  rows; `unittest discover -s tests`: 89 tests OK, 1 skipped.

## 22. A compute shader's lane test: EXEC per lane, not a return

`v_cmpx_*` used to end a compute thread: the lifter emitted `if (!(cond)) return;`.
That is only right while nothing can bring the lane back. The compiler wraps an
if-block with `s_and_saveexec_b64` (or a bare `s_mov_b64 sX, exec`) and restores EXEC
at the end (`s_mov_b64 exec, sX` or `s_mov_b32 exec_lo, sX`), so a lane killed inside
the block is live again after it. The return model dropped that lane's later writes;
the lifter refused the record instead (`cs_cmpx_exec_restored`, 2199 of 2689 CS
records). Record 24537 `waterTex:CS_ComputeDeepOceanGradients` is the measured
example: 53 instructions, two save/kill/restore blocks and the only `image_store` at
the end, which the return model lost for every lane.

- **The lane clears its EXEC bit**, the same emission a pixel shader uses:
  `exec_lo = exec_lo & ~(1u << lane)`, the 64-bit form through `exec_hi`.
- **Every side effect is predicated on that bit**: VGPR writes (`vw`), data-share
  writes, image stores, buffer stores and the export snapshots. A compute record
  predicates whenever `masks_exec` finds a lane test, a saveexec or a write to 126/127,
  which is the rule the graphics stages already use. Scalar ops (buffer loads, moves)
  stay unpredicated, because a wave's scalar state is uniform.
- **EXEC stays a real register on both halves.** `s_mov_b64 sX, exec` saves the pair
  and `s_mov_b64 exec, sX`, `s_mov_b32 exec_lo, sX`, `s_and_b32 exec_lo, sX` and
  `s_andn2_b32 exec_lo, sX` write it back. The corpus restores the low half more often
  than it restores the pair: of the 2199 refusals, 1349 were `s_mov_b32 exec_lo, sX`,
  723 `s_mov_b64 exec, sX`, 66 `s_and_b32 exec_lo, sX`, 60 `s_andn2_b32 exec_lo, sX`
  and one `s_xor_b64 exec, sX`. That is why the model keeps both halves instead of a
  single `uint lane_exec`: a half restore must leave the other half alone.
- **The bit index is the ISA reference's lane.** For a compute thread the reference
  uses `lid = tid.x & (wave - 1)`, so `exec_lane` emits the same expression. The index
  itself is unobservable in a model where each thread owns its mask (probe in "Not
  covered"); matching the reference's lane keeps the two sides identical by
  construction and leaves the door open for a future shared-mask evaluator.

**Measured** (2689 CS records, 8 CPU lanes, two row files compared per record by
`tools/cs_lane_exec_census.py`). Before (`25407e2`): 138 records lift and compile,
118 checked, 113 equivalent, 5 mismatch, 20 unchecked. After: 195 lift and compile,
153 checked, 151 equivalent, 2 mismatch, 42 unchecked. No record that lifted before
stopped lifting. Record 24537 lifts and matches the reference on 512 written words.
With the memory-visibility fix recorded below the same census reads CS 127 / 128
equivalent, and the whole corpus 3157 / 3165 (`docs/coverage.md`).

The evaluator now runs a compute barrier inside the pc dispatcher: a lifted block
stops at every `_bar()` and all live lanes must stand at the same block and part
before any of them continues, which is the rule the workgroup reference already
enforces at `s_barrier`. `run_hlsl_cs` refuses a barrier under an `if` or a loop
(`cs_barrier_in_control_flow`), a barrier reached after a branch inside the same
block (`cs_barrier_after_control_flow`), a block without a terminator
(`cs_block_fallthrough`) and lanes parked at different barriers
(`cs_barrier_divergent`). A dispatcher whose shape does not match what the lifter
emits is refused instead of read loosely: a body with more than the block chain
(`cs_dispatch_body`), a condition that is not a decimal `pc == N` value
(`cs_dispatch_condition`), a repeated block start (`cs_dispatch_duplicate`), a
final else that is not `break` (`cs_dispatch_tail`) and any statement after the
dispatcher loop (`cs_dispatch_trailer`). The flat path no longer counts a `} else {`
line as one extra open block, which is what kept
`water_tessellation_textures:CS_ApplyHistogramCutOff` refused.

Of the 57 newly lifted records, 37 are equivalent, 19 have no usable check and 1 is
not equivalent. The 23 depth_pyramid records the evaluator used to refuse with
`cs_nested_barrier` now check equivalent on 640 to 680 written words, and so does
`depth_pyramid:CS_DepthPyramid2`, which was already lifted at `25407e2`.
`water_tessellation_textures:CS_ApplyHistogramCutOff` carried the same refusal for
a different reason: its barrier already sits at the top level of the flat lift and
only the `} else {` depth miscount made it look nested, so it is equivalent without
running a barrier at all (2 written words), and the flat-else test pins the count.
`ShallowWaterSim:CS_UpscaleForRendering` also gains a check it used to refuse as
divergent. Four records that had a check before are unchecked now: the
three previous `lost_checks` (`EntityMask:CS_EntityMask_BlurSynthesis_4Channels`
was 512/512, `..._6Channels` 1024/1024 and
`water_shading:CS_RefractionRayEstimationBlur` 128/512) and
`ambient_map:CS_AmbientMap`, which the merged `1b5ccb9` refuses with live lanes on
different sides at 0x23c. The earlier summary recorded that last one as a
mismatch-to-equivalent gain, but the gain came from a dirty worktree run that does
not reproduce at the merged commit, so it is a lost check here and
`equivalence_gained` is 0. The 19 unchecked new records, by reason: 10
`isa_branch_loop` (waterfall loops), 5 divergent (live lanes take different sides),
2 evaluator overflow (`water_underwater_mask`, records 24553 and 24557) and 2
checked zero (the test inputs kill every lane before the store). Each carries its
reason in `summary.json`; none of them is claimed as equivalent.
`cs_nested_barrier` no longer appears in the summary, and `cs_cmpx_exec_restored`
no longer appears in the blocker table.

**Gates.** `vectors_exec.exec_ops` replaces the two CS exit rows with five: the
save/kill/restore program is compared against the workgroup reference word for word,
a second program writes inside a killed block and again after the restore, the same
program lifted with predication off must differ, and a partial kill (`v_cmpx_eq_u32`
on `v0`, the thread id) must leave exactly one groupshared word and fail if the
predication is removed. All 25 exec rows pass, `vectors.py` exits 0, and
`unittest discover -s tests` is 118 tests OK, 1 skipped.

**The remaining mismatch, attributed.** `deferred_tiled:CS_GenerateNormalConesSecondPass`
(record 22420) was the only newly lifted CS record that still differed, and the cause was
the ISA reference, not the lifted HLSL. The reference fetched `s_load`/`s_buffer_load`,
`buffer_load` and the typed-buffer reads through the pure `mem_word` function, so they
saw the pristine window; their lifted counterparts (and the reference's own image path)
read through `Mem`, which layers the workgroup's stores on top. The record makes the
alias real: `s_load_dwordx8 s[4:11], s[0:1], 0` at byte 100 uses user SGPR s0 = 0 as the
descriptor-table address, the same offset the first `image_store` (byte 992) writes. The
first thread stores 0xa27d483d at 0; thread 1's table load then sees 0 on the ISA side
(pristine `mem_word(0)`) and 0xa27d483d on the HLSL side (the written word). That word is
the image base s4 of the later store: measured s4 0 against 0xa27d483d and descriptor
word s6 0x9c58bb47 against 0x94a7e8c1, moving every store of 63 of 64 threads; 504 of 764
words mismatch.

Fix: `Isa.load_word`/`load_byte` read `self.mem` when a workgroup binds one, and the
scalar, buffer and typed-buffer loads use them; with no memory bound (VS and PS lanes)
the scalar path stays `mem_word`, unchanged. Measured: record 22420 checks 512 words with
0 mismatches. A/B over all 195 CS records that lift, same lift with the old and the new
load path: one verdict changes (this record, not equivalent -> equivalent); two records
keep their verdict and change word count (`cs_clear_material_tiles` 2108 -> 1148,
`CS_CombinedReflectionsFast` 540 -> 316); no record is lost and none regresses. For
`cs_clear_material_tiles` the old union held 960 ISA-only keys (stale zero-valued writes
from a stale descriptor) and 60 HLSL-only keys; the fixed run has 124 keys on both sides,
identical. Per-record evidence: `evidence/cs-table-load/summary.json`.

**EXEC is private per thread in this model, and the bit index is unobservable there.**
The lifted shader and the ISA reference each run one thread with its own copy of
`exec_lo/exec_hi`, so no program in the model converts a per-thread mask into a lane
number. Measured: forcing `Lifter.exec_lane` to `"0u"` leaves all exec rows green,
because every thread's mask still holds its own live bit at a constant position. The
partial-kill row therefore proves the predication, not the index. Cross-lane mask
arithmetic over a saved mask (`s_bcnt1_i32_b64`, `s_ff1_i32_b64`, `v_mbcnt`) and
`s_cbranch_execz` skipping scalar writes are out of scope here: both sides would agree
with each other while disagreeing with hardware. `s_wqm_b32` and
`s_and_saveexec_b32` (the 32-bit saveexec) remain the largest single blockers behind
the class.
**Not covered.** `water_tessellation_textures:CS_CalcGradientsRootNode` still differs on
all 2048 words, and CS records the evaluator refuses or that write no words remain outside
the compared set. The comparison still cannot see a write of 0 (a key absent from
one side defaults to 0), which is why the two stale zero-write records above passed
before the fix. `s_wqm_b32` and `s_and_saveexec_b32` (the 32-bit saveexec) are now the
largest single blockers behind the class.

## 23. A v register holds raw bits, and a float in a register is a refusal

Every VGPR in the rendered HLSL is declared `uint`: the lifter writes the raw words the
ISA reference keeps, so a float result has to be stored as `asuint(expr)`. `emit()` does
that wrap for the float-result tables. `v_fma_mix_f32` builds its own statement in the
`vop3p` branch and skipped it, so `v5 = mad(...)` assigned a float expression to the
`uint` register. DXC compiles that assignment as `fptoui` + `uitofp`: the value is
truncated numerically instead of keeping its bits, and for infinity, NaN or a magnitude
above 2^32 the conversion is undefined. The first record that hit it was
`water_underwater_mask:CS_NearPlane_e90a4734_Wrapped` (24553), then its `_SingleRender`
twin (24557): a `v_fma_mix_f32` result feeds `v_and_b32`, and the CPU interpreter
crashed in `int()` on the infinity while reading it back as a raw bit pattern.

- **Fix:** the `vop3p` store emits `asuint(mad(...))`, the same rule the other
  float-result ops already follow. Both records then check equal: 2048 words, 0
  mismatch against the ISA reference.
- **The store is the guard, not only the operator:** `eval_statement` refuses a float
  value assigned to a register as `hlsl_float_to_uint`. `u32()` in the interpreter keeps
  the bits of `2.5` (`0x40200000`) while DXC's implicit conversion truncates it to `2`,
  so an assignment from a float expression cannot be modelled and must not be scored.
  Ten VS/PS records with `v_fma_mix_f32` were already scored equivalent before the wrap,
  which is the measured size of that hole. After it, no lifted record in the corpus
  assigns a float (probe over 4447 lifted records, all stages, zero assignments), and
  reverting the wrap on `PS_TexturedUnlit` 11678 turns its verdict into
  `refused: hlsl_float_to_uint` instead of equivalent.
- **Operators keep a typed refusal too:** a raw-bit operator (`&`, `|`, `^`, `<<`, `>>`,
  `~`) needs an integer-tagged operand and refuses a float one as `hlsl_bitop_float`
  instead of crashing in `int()`. `%` is not part of that contract: the Pratt parser has
  no precedence for it, so an emitted `%` would not parse at all.
- **The verdict keeps the type:** `measure.equivalence` and `measure.equivalence_cs`
  catch a refusal raised by the ISA reference or by the HLSL run and return
  `refused: <op>`, so the census files a refused record under that reason rather than
  under a generic evaluator error. The summary also records a record that moves from
  unchecked to checked under `checked_gained`, so a fix to the evaluator is visible in
  the same file as the OverflowError it replaced.

**Measured** (2689 CS records, 8 CPU lanes, two row files compared per record by
`tools/cs_lane_exec_census.py`). Before (`1b5ccb9`): 195 records lift and compile, 128
checked, 126 equivalent, 2 mismatch, 67 unchecked, 2 of them `evaluator_overflow`. After
(`bacc9c4`): 195 records lift and compile, 130 checked, 128 equivalent, 2 mismatch, 65
unchecked. No record is newly lifted and unchecked in this comparison, and
`checked_gained` carries both `water_underwater_mask` records with the
`evaluator_OverflowError` line each used to raise and its `words=2048 mismatch=0`
verdict; `lost_checks` and `equivalence_regressions` stay empty.

**All stages** (`blocker_census.py --stride 1 --lanes 8`, 26503 records, `07ff633` vs
`bacc9c4`): lift_clean 4447 = 4447, compiles 4445 = 4445, equivalent 3158 = 3158,
checked 3167 = 3167. Zero records change state. 52 unchecked VS/PS records change only
their detail type, from `evaluator_error Unsupported: <op> at byte N` to
`refused: <op>`, which is the same treatment `equivalence_cs` already gave a compute
record. The ten `v_fma_mix_f32` records (VS 4106 and 4089, `PS_TexturedUnlit` 11678,
11689, 11696, 11701, 11715, 11738, 11745 and 11752) stay equivalent with unchanged
component counts.

**Against main** (`bb25a67`, after the dispatch-barrier work): the same census reads
equivalent 151 -> 153, checked 153 -> 155, unchecked 42 -> 40, with `checked_gained`
still only 24553 and 24557 and `lost_checks` empty. No record in the merged census is
refused with `hlsl_float_to_uint` or `hlsl_bitop_float`, so the new guards do not reject
the records the barrier change now evaluates.
