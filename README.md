# shaders extractor (scarlett-kit M3) and lifter (M8)

Offline reader for `shaders.rpf` (RPF9, the title's build) and the stage-1 RDNA2 -> DXIL lifter. It answers the M3 requirement: layout proven from bytes,
the first 32 bytes of an entry, sizes, the GDKX tool list, and the converter decision. Full evidence:
`evidence/rpf9_layout.md`, `evidence/shader_first_bytes.txt`; every number there is reproduced by
`python3 rpf9_shaders.py scan|verify <shaders.rpf>`.

## Decision

There is no conversion path to DXIL from this file. Each shader record inflates (raw DEFLATE) into a standard DXBC,
but the `DXIL` chunk inside it is not LLVM bitcode: the standard DXIL header itself declares
bitcode = 4-byte stub `NOBC`; the content is AMD GFX10 (RDNA2) machine code in an `FSSM` container
(`S_ENDPGM` + `S_CODE_END` in 26,698/26,698 hardware stages; 0 LLVM bitcode magics). The title ships with
`__XBOX_STRIP_DXIL` (GDKX doc). No GDKX tool lifts ISA to DXIL (`ShaderRecompiler.exe
-recover-dxil` works from the shader source PDB, not from ISA). What was built is therefore an **extractor**,
not a converter that pretends.

## What is proven from bytes (26,503 records, 0 failed)

- Header 16 B: `9FPR`, u32 0x8640 (start of the data stream), u32 0x8620 (end of the entry table), u32 160 (trailer).
- Entry table [0x10, 0x8620) is opaque (entropy 7.99); **not** proven encrypted, only not statically readable.
  Not needed: the data stream is self-contained.
- Record: `[u8 len+1][name][u8 flag][u32 deflate_size][u32 0x000DDCE7][u32 deflate_size][u32 dxbc][raw DEFLATE][12 B tail]`,
  `deflate_size` = stream length + 12. The 12 B tail must match exactly; otherwise the tool fails.
- Names: the valid length byte is the one that fits the **longest** name ending in `_Wrapped`. 191 records
  have a byte inside the name that happens to equal a shorter `len+1`; a shortest-first reader silently truncates the
  name (round-1 review bug). 176 name pairs have the short name as a suffix of the long name (117 short names), so a
  shortest-first reader can point at the wrong shader. The anchor that proves the name boundary: the byte before the
  length byte = 0x00 in 26,503/26,503 records (mandatory in the tool). 8,145 distinct names, 1,377 multi-record names
  (1,374 with different DXBC).
- Between records: gaps of 153..5,121 B, except one 9,991,353 B block at 0xf9027cc holding the sampler/pass name table
  (68,863 strings, same length-prefix framing, no record magic).
- DXBC: `SFI0 ISG1 OSG1 PSV0 HASH DXIL PRIV` in every record.
- `DXIL` chunk = standard `DxilProgramHeader` (SM 6.6; shader kind 0=pixel 1=vertex 2=geometry 5=compute
  13=mesh; BitcodeSize 4 -> `NOBC`) then 1..2 hardware-stage blocks
  `['XDAT' v3|v4 36][36 B][16|28 B]['XBCH' 3 csz 0 usz 0][zlib -> FSSM]`, 4 B alignment, 28 B closing frame.
  26,698 hardware stages (26,308 single stage, 195 two stages).
- GFX10 code: the code section starts with an 8 B non-instruction prologue (skipped by `disasm`); 600 of 674 `v_illegal`
  in a 300-shader sample sit in the first 12 instructions (preamble that entered the program), not spread encoding.
- After the shader stream: 4,205 zlib chunks of 64 KiB aligned to 16 B (pipeline cache, 275.5 MB decompressed),
  then 5 zero bytes and the 160 B trailer.
- That pipeline cache is the engine's shader pack (`shader_pack.py`): magic `PS\0\x09`, header 0x80 B (driver build
  `0x65F41EDD`, compiler `930.048.020`, six u32 counts at 0x50), then 25,471 graphics entries of 0x70 B, 2,693 compute
  entries of 0x18 B (u64 key, u32 packet, meta, program, CS meta), a blob table and a program table of (u32 offset,
  u32 size), blob data, program data; the counts add up to exactly the 275,540,780 inflated bytes. A compute key equals
  the first 8 B of the 12 B tail of its shader record: 2,689/2,689 compute records and 2,550/2,550 `CS_` records join,
  4 pack entries have no record. Packet numthreads (u16 x3 at 0x0C) = FSSM+0x13C = PSV0 in 2,689/2,689; packet RSRC2
  (0x18) differs from FSSM+0x138 in 1,687: TIDIG_COMP_CNT, TGID_X/Y/Z_EN, TG_SIZE_EN and LDS_SIZE change; USER_SGPR never does.

## What is NOT proven yet

- The meaning of the entry table, the 128-bit value before `XBCH`, `w` in the closing frame, the last 4 B of the 12 B tail (the
  first 8 B are the shader pack key), the 8 B prologue, the name hash algorithm, the shader pack graphics entries and packet/meta
  fields other than numthreads/RSRC1/RSRC2, the 160 B trailer content: conjecture, not proof.
- The 170,812 B between the last shader record and the first shader pack stream (108,437 non-zero bytes) are not explained.
  `shader_pack.py` starts at the first `78 da` after the last record (the gap holds none) and accepts it only with the pack
  magic and a header whose sizes add up to the inflated bytes. The summary reports both gap counts.
- The blob header (record grouping) only has two observed shapes; its field offsets are not proven.
  The extractor does not need them.
- Detection limit: a record whose 4-byte magic is removed entirely is not detected by `scan`/`verify` (the magic is the only
  anchor; detection needs an external record list = the entry table, which is not parsed yet).

## Usage

    python3 rpf9_shaders.py scan    shaders.rpf
    python3 rpf9_shaders.py verify  shaders.rpf
    python3 rpf9_shaders.py stages  shaders.rpf --name VS_VoxelizeGeneric_b300ca2e_Wrapped
    python3 rpf9_shaders.py extract shaders.rpf --name MSNC_VS_TransformSkin_eaa4dac2_Wrapped --cache out/cache
    python3 rpf9_shaders.py dump    shaders.rpf --name VS_Passthrough_36b96a91_Wrapped > out/x.dxbc
    python3 rpf9_shaders.py disasm  shaders.rpf --name VS_Passthrough_36b96a91_Wrapped --hw-stage 0 \
        | llvm-mc --disassemble --triple=amdgcn-amd-amdhsa --mcpu=gfx1030
    python3 shader_pack.py shaders.rpf [--dump <SK_CS_DUMP dir>] [--out pack.json]

`scan` (0.7 s) counts records and sizes; `verify` (8 s) parses every record and prints the census the docs quote;
`extract` writes `cache/<sha256 dxbc>.dxbc` per variant. Every condition that cannot be proven (empty/missing file, wrong magic,
tail not 12 B, inflate mismatch, broken chunk, FSSM without `S_ENDPGM`, missing name/variant/hw-stage, unwritable cache dir)
ends with exit 2 and one line `[rpf9_shaders] <reason>`; no traceback and no path that pretends to succeed.

## Stage 1 reproduction (M8) - one command, byte for byte

    cd <repo>/kit/shaders && python3 -c "import sys; sys.path.insert(0, '.'); import lift; sys.stdout.write(lift.render_record(open('evidence/shader_record0.dxbc','rb').read()))" | sha256sum

    sha256 record0.dxbc  304de9024852b4c11af54ad6847afc3f4aadcaa88aa3fb2041f66ab19d165b7d
    sha256 record0_lifted.hlsl  731f19927854793491f1fe4f0dc54e4235e81f14f7a363a53821ef2ebe9aee07   (== evidence/shaders_m8/record0_lifted.hlsl)

    mkdir -p $SCRATCH && <repo>/tools/dxc/bin/dxc -T vs_6_0 -E main -Fo $SCRATCH/r0.dxil evidence/shaders_m8/record0_lifted.hlsl && <repo>/tools/dxc/bin/dxv $SCRATCH/r0.dxil
    -> Validation succeeded.   (DXIL sha256 6a48256fccb2593d43fa7168deb884dbff8b94291f12ea670a6a42e14f6cb5d8)

    python3 measure.py <path-to-shaders.rpf> --count 100 --lanes 16 --keep-hlsl --workdir $SCRATCH/m --out $SCRATCH/ours_m100.json
    -> compiles 24/100 (53 VS, 47 MS), equivalent (CPU evaluator, 16 lanes) 24/24, 76 unsupported, 0 lifter_error, 0 dxc_error, 0 dxv_reject
    (counters only: the JSON also carries per-run `lift_ms`, so it is not byte-stable. evidence/shaders_m8/ours_m100.json is the
    round-9 run, evidence/zha8542/m100b.json the ZHA-8542 re-run, both 23/100 and 23/23; per record: "detail": "Validation succeeded.",
    "equiv_detail": "components=128 mismatch=0").
    "Equivalent (CPU evaluator)" = ISA reference vs lifted HLSL on the evaluator inputs, bit-identical except that two NaNs compare
    equal (DESIGN.md section 2); discriminating power and what it cannot catch: DESIGN.md section 2.

    python3 exe_dxbc.py <path-to-game_scarlett_master.exe> --workdir $SCRATCH/x --out $SCRATCH/x.json --lanes 16
    -> containers 10, compiles 10, equivalent 10 (exe sha256 e95020b2fa4a721d...; per container: stage, instructions, status, stop instruction)
    (== evidence/zha8542/exe_dxbc.json; per-round numbers and raw summary blocks: evidence/zha8542/rounds.md)

    python3 cs_gate.py <compute dump dir> <path-to-shaders.rpf> $SCRATCH/cs $SCRATCH/cs.json
    -> the 42 compute shaders the runtime hands to CreateComputePipelineStateX at Game Init (dump from ZHA-8624):
       dxc+dxv valid 42/42, workgroup equivalent 42/42 (numthreads from PSV0; evidence/zha8633/cs_gate.json,
       model and unproven assumptions in DESIGN.md section 15; every RSRC2 is checked against compute_binding_plan.json)

    python3 binding_plan.py build|verify <compute dump dir> --names evidence/zha8633/cs_gate.json
    -> compute_binding_plan.json: per compute PSO, which user SGPR holds which root parameter (s0..s3 driver, s4 descriptor
       table, then root constants), the parsed root signatures and the 32-byte table slots each shader loads (DESIGN.md section 16)

    python3 gpu_gate.py <compute dump dir> <path-to-shaders.rpf> $SCRATCH/gpu $SCRATCH/gpu.json
    -> GPU path of the same 42 compute shaders: no g_mem/g_out, one declared resource per plan slot, dxc+dxv valid 42/42 with
       that shader's root signature attached (-setrootsignature: one range per ISA slot, offset = slot). The blob is parsed
       back and checked per slot (0 binding mismatches); vs the game signature the kinds/order, per-kind base register, space
       and b502 match, while the 22 static samplers are dropped and 30 shaders split a count-1 range per slot (reported).
       --mutate-blob shifts every offset: 42/42 binding_mismatch; a slot relabelled cbv: 41/42
       (DESIGN.md section 17, evidence/zha8665/)

    python3 measure.py <path-to-shaders.rpf> --count 100 --stage PS --lanes 16 --workdir $SCRATCH/p --out $SCRATCH/p.json
    -> 100 PS records: compiles 1, equivalent 1/1, unsupported 99 (81 v_interp_p1_f32, 10 image_load, 4 v_pack_b32_f16,
       2 v_cmpx_lt_f32, 1 buffer_store_dword, 1 vop3_modifier; no control-flow, s_mov_b64, span, mask or s_load_* stop is left -
       evidence/zha8560/ps2.json)

    python3 vectors.py          -> decoder 53/53, scc 10752/10752, per-op vectors 4411/4411, programs 4/4, pair_ops 18/18
                                   (loop: backward branch in blocks mode; pair/exec_pair: s_mov_b64; forward: structured mode;
                                   pair_ops: one synthetic program per 64-bit SOP1/SOP2 register op)
    python3 vectors.py census   -> opcode table census printed from the tables on disk
    python3 parity_gate.py --stride 66                              -> two offsets in one run, 404/404 and 403/403 hardware stages identical
                                                                   vs llvm-mc (name + operands), exit 0, 36 s
    python3 corpus_census.py --out census.json                     -> 26,503 records / 26,698 stages / 44,407,042 instructions,
                                                                   0 stages with a wrong instruction size, exit 0, ~3 min under load
                                                                   (7,029 stages hold several s_endpgm and now decode whole; see
                                                                   DESIGN.md section 11)

Hashes at measurement time (sha256, 16 digits) are recorded in DESIGN.md section 8 and must equal sha256sum kit/shaders/*.py on disk.

Toolchain: `tools/dxc/` = DXC v1.9.2609 linux (`linux_dxc_2026_09_28.x86_64.tar.gz`, sha256 96faadc7f5c282d2ffda49804beb4c3ee38127bc252b723234e3c5cdf7aa39a1;
`bin/dxc` 3dfc856b76291ffc7e45e21fd37ab80e85b34101de76a03253df6608785c92a0, `bin/dxv` 33778294d67143d9f81526f4759c66d5a67a95ea9873448ef3595650a643cbd3,
`lib/libdxcompiler.so` d40e4a7b3b46490313f4bfd08101946483a673831b3ea65c93d746de1c2f9216, `lib/libdxil.so` 730b31420ea0c38f711c1eb581613bfd0797c53371a55f721838b29d10881c8c).
