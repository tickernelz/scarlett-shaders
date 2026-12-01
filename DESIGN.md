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
                          HLSL (kit/shaders/lift.py)
                                           v
               dxc -T <stage>_6_x  ->  DXIL blob  ->  dxv (validator)
                                           v
              cache: key = sha256(shader bytes | root sig | lifter ver | dxc ver)
```

Two paths, one lifter (reasonable because `TuxBox docs/SHADERS.md:147`: "a request recorded without its root
signature can't be translated offline" - proven again here: 47/100 MS records of TuxBox refuse with
`mesh root signature missing`):

1. **Offline bulk** - `measure.py` -> `lift.py` for all 26,503 records whose root signature is in the PS-cache/record.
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

`python3 measure.py shaders.rpf --count 100 --lanes 16` (heavy). Re-measured 2026-12-01 from the code on disk after the ZHA-8542
rounds (buffer model, scalar branches, interpolants); the control-flow plan now runs before the per-instruction lift, so a record
with a loop reports `branch_target`/`branch_overlap` instead of the opcode it would have failed on later.

| metric | value |
|---|---|
| records | 100 (53 VS, 47 MS; 101 hardware stages) |
| **compiles** (passes `dxc` + `dxv`) | **23/100** |
| **equivalent (CPU evaluator)** | **23/23** of the compiled ones (bit-identical, **16 lanes per record = 128 components**) |
| lifter unsupported (Unsupported, reason recorded) | 77 |
| lifter_error | 0 |
| rejected by DXC / rejected by dxv | 0 / 0 |
| unsupported reasons (opcode, count) | branch_overlap x54, branch_target x14, s_swappc_b64 x6, exp_pos1_needs_OSG1 x1, s_load_dwordx4 x1, s_bfm_b64 x1 |

The lift time per record is not reported as a metric: on this shared box it moved between 0.7 and 1.8 ms with the load average; the raw
JSON summary printed by `parity_gate.py --out` holds the run that was measured.

"Equivalent (CPU evaluator)" = ISA reference per op (`kit/shaders/vectors.py`, REF) vs the HLSL the lifter renders, evaluated on the CPU
(`kit/shaders/evaluate.py`). The evaluator's HLSL built-ins `mul_legacy` and `mad_legacy` are evaluated from `lift.PRELUDE` itself, so the
template and the evaluator cannot drift apart for the DX9 legacy rule.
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
Record 0 (`VS_AlphaTransmissionFullScreenTri_4f16bf6c`) -> `python3 evaluate.py evidence/shader_record0.dxbc`:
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
| our lifter (stage 1), corpus records | 23/100 | 23/23 of the compiled ones, 16 lanes | GPU readback (stage 2); evaluator coverage see section 2 |
| our lifter (stage 1), the 10 in-exe DXBC containers | 10/10 | 10/10, 16 lanes (`evidence/zha8542/`) | GPU readback (stage 2) |
| our lifter, corpus PS sample (`--stage PS --count 100`) | 1/100 | 1/1 | 99 unsupported: 49 backward branches, 26 `s_mov_b64`, 16 branch_overlap |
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
- `lift.py` renders `v_fma_f32` as DXIL `mad()`; DXIL does not guarantee fusion (one rounding) while the evaluator models `mad` as a*b+c with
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
1. CFG walk (branches + `s_and_saveexec_b64` -> `clip`/mask), `v_readfirstlane_b32`, `vop3 0x165`.
2. Memory loads (`s_load*`, `s_buffer_load*`, `buffer_load*`, `ds_*`, `image_*`) through the binding plan from the root signature (RTS0) - this is what
   lifts the remaining 47 MS and 22 VS records.
3. ISG1/OSG1/PSV0 parser for semantics + `en` mask, replacing the `v0 = SV_VertexID` assumption.
4. ISA interpreter + readback harness (stage 2, after the M2b device).
5. Only then speed: offline parallelism, memory cache.

## 8. Reproducibility (director requirement, stage 1 verification)

- One command -> `record0_lifted.hlsl` byte-identical from `evidence/shader_record0.dxbc` (sha256 304de9024852b4c1...):
  `cd <repo>/kit/shaders && python3 -c "import sys; sys.path.insert(0, '.'); import lift; sys.stdout.write(lift.render_record(open('evidence/shader_record0.dxbc','rb').read()))"`
  -> sha256 731f19927854793491f1fe4f0dc54e4235e81f14f7a363a53821ef2ebe9aee07 (== `evidence/shaders_m8/record0_lifted.hlsl`, cmp identical);
  `dxc -T vs_6_0` -> DXIL 6a48256fccb2593d..., `dxv` -> Validation succeeded.
- A bug the director found and that is fixed: `render()` once gave `pos0` the semantic `SEM_POS0` (lift.py before the patch); now `pos0 -> SV_Position` always.
- Re-measured from the code on disk (2026-12-01, after the ZHA-8542 rounds): 23/100 compiles, 23/23 equivalent (CPU evaluator), 77 unsupported,
  0 lifter_error, 0 dxc_error, 0 dxv_reject; parity gate stride 66: 404/404 and 403/403 identical. In-exe containers: 10/10 and 10/10.
- Toolchain: `<repo>/tools/dxc/` (toolchain is not part of the repository) (DXC v1.9.2609; tar sha256 96faadc7f5c2..., `bin/dxc` 3dfc856b7629..., `bin/dxv` 33778294d671...,
  `libdxcompiler.so` d40e4a7b3b46..., `libdxil.so` 730b31420ea0...); `measure.py` uses it by default (`DXC_DIR` overrides).
- Source hashes at measurement time (2026-12-01, ZHA-8542, sha256 16 digits): amdgcn.py 8caa801b56bcaff0, corpus_census.py 6921b391bc2bbca1, evaluate.py 77e182ad0c588ac5, exe_dxbc.py b585208d0e4c51db, lift.py 26fe39af6cd0f961, measure.py 81d1a3aa0ac9ccff, parity_gate.py 76864c7f4d9041e8, rpf9_shaders.py 548c81bf637bb965, vectors.py 639bebb4e768b5d9

## 9. In-exe DXBC containers: buffer model, scalar branches, interpolants (ZHA-8542)

The title executable carries 10 DXBC containers (`evidence/exe_dxbc/`): one VS and nine PS. The lifter now lifts all ten;
`evidence/zha8542/rounds.md` holds the per-round numbers and raw summary blocks, and `python3 exe_dxbc.py <exe> --workdir <dir>
--out <json> --lanes 16` reproduces them (10/10 compiles, 10/10 equivalent).

Facts the model is built on, each measured or read from a permissive source (no code copied):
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

## 10. Licence

A LICENSE file for kit/shaders **must exist before stage 2**. Reviewer proposal: MIT (original code; opcode names are facts; llvm-mc is used
through its CLI only). The final decision belongs to the project owner; the author does not choose.
