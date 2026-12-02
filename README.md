<p align="center">
  <strong>scarlett-shaders</strong><br>
  <sub>The offline reader and lifter for the console build's <code>shaders.rpf</code>.</sub>
</p>

<p align="center">
  <a href="#01--how-it-works">How it works</a> ·
  <a href="#02--status">Status</a> ·
  <a href="#03--try-it">Try it</a> ·
  <a href="#04--documentation">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

Offline reader and lifter for the console build's `shaders.rpf`. It parses the archive, decodes the AMD GFX10 (RDNA2) machine code inside each record, and lifts that code to HLSL which DXC compiles to DXIL. Part of [scarlett-kit](https://github.com/tickernelz/scarlett-kit).

The repository ships code and measured evidence, not game data. `shaders.rpf`, the title executable and the runtime compute dump are external inputs; every gate that needs one takes its path as an argument.

## `01 / how it works`

| File | Role |
| --- | --- |
| `rpf9_shaders.py` | RPF9 archive reader: records, names, DEFLATE payload, DXBC/FSSM parse, cache |
| `shader_pack.py` | reads the engine pipeline cache in the archive tail and joins its compute entries to the records |
| `amdgcn.py` | GFX10 instruction decoder (fields, operands, encoding format) |
| `lift/` | RDNA2 to HLSL template; the only place that renders shader code |
| `evaluate/` | CPU evaluator for ISA reference and lifted HLSL, used for equivalence |
| `vectors.py` | per-op test vectors: ISA reference against the rendered HLSL |
| `measure.py` | lifts N records, compiles with DXC, validates with dxv, compares on the CPU |
| `exe_dxbc.py` | extracts the DXBC containers embedded in the executable and lifts each |
| `cs_gate.py` | compute gate: the shaders the runtime hands to `CreateComputePipelineStateX` |
| `binding_plan.py` | plans which user SGPR carries which root signature parameter per compute PSO |
| `gpu_bindings.py` | turns a plan row into PC resource bindings and a root signature blob |
| `gpu_gate.py` | lifts the compute shaders with plan bindings and checks the root signature contract |
| `gpu/parity_run.py`, `gpu/parity_gpu.cpp` | device parity gate: runs lifted DXIL on the PC D3D12 device, plays the same bytes back as a typed SRV, compares word for word |
| `parity_gate.py` | decodes a strided sample and compares names and operands against `llvm-mc` |
| `corpus_census.py` | decode-only census of every hardware stage in the archive |
| `blocker_census.py` | lifts every record, lists every refusal (not only the first), compiles the clean ones; writes `docs/coverage.md` |
| `census_report.py` | blocker classes, unlock counts, greedy burn-down and the coverage page |
| `tools/census-refresh.sh` | reruns the census when `main` moves and pushes it to the `coverage` branch |
| `DESIGN.md` | the model and every measured number, section by section |

## `02 / status`

| Number | Meaning |
| --- | --- |
| `compiles` / `dxc_valid` | DXC turned the lifted HLSL into DXIL and `dxv` accepted it |
| `equivalent` | the ISA reference and the lifted HLSL agree on the CPU evaluator, bit-identical over the tested lanes except that two NaNs compare equal |
| `unsupported` | the lifter stopped at an op it does not model yet, with a recorded reason |
| `lifter_error` / `dxc_error` / `dxv_reject` | a bug or a tool rejection, never expected |
| `plan_mismatch` | a shader's RSRC2 disagrees with its entry in `compute_binding_plan.json` |
| `binding_mismatch` | the emitted root signature does not match the plan slot by slot |

Equivalence is measured on the CPU. It is necessary, not sufficient: a GPU readback comparison is still the missing stage, so a passing number here is not proof that the GPU computes the same words.

Expected numbers on current `main`, for a quick sanity check:

| Command | Expected |
| --- | --- |
| `vectors.py` | decoder 63/63, scc 10,752/10,752, per-op 4,476/4,476, programs, pair_ops, exec, vop3/sendmsg and texture models all `fail=0` |
| `python3 -m unittest discover -s tests` | 76 tests OK, 1 skipped (needs the runtime dump) |
| `rpf9_shaders.py verify` | 26,503 records, 26,698 hardware stages, exit 0 |
| `measure.py --count 100 --lanes 16` | compiles 38/100, equivalent 38/38, unsupported 62, 0 errors |
| `measure.py --count 100 --stage MS --lanes 16` | compiles 21/100, equivalent 21/21, unsupported 79, 0 errors |
| `evidence/mtbuf-typed-fetch/mtbuf_sample.py <rpf> 100` | 178 typed loads in 78 records, 178 modelled, 0 refused |
| `gpu/parity_run.py typed-compare` | 38 formats, hardware and emitted text, 0 mismatch both ways on the RX 6800 XT |
| `evidence/mtbuf-typed-fetch/lift_compile.py <wd>` | 240/240 typed loads compile with dxc and pass dxv |
| `exe_dxbc.py` | 10 containers, 10 compiles, 10 equivalent |
| `parity_gate.py --stride 66` | 404/404 and 403/403 hardware stages identical, exit 0 |
| `corpus_census.py` | 26,503 records, 26,698 stages, 44,407,042 instructions, 0 stages misaligned |
| `blocker_census.py --jobs 4` | compiles 2,676/26,503, equivalent 2,471/2,471, 239 blocker classes, about 4 minutes |
| `cs_gate.py` | dxc+dxv valid 42/42, workgroup equivalent 42/42, 0 plan mismatches |
| `binding_plan.py verify` | prints `matches ...: True`, exit 0 |
| `gpu_gate.py` | 42/42 valid, 0 binding mismatches |

## `03 / try it`

Prerequisites:

- **Python 3.12**, standard library only. No packages to install.
- **DXC v1.9** with `dxc` and `dxv` in one directory. Set `DXC_DIR` to it; the default is `<repo>/../../tools/dxc`, which is where a scarlett-kit checkout puts it. The toolchain is not part of this repository.
- **LLVM** `llvm-mc` with `gfx1030` support, for `parity_gate.py`. Any recent LLVM works.
- **Game data**, for the gates that decode real shaders: `shaders.rpf` and the title executable.
- **A runtime compute dump**, for `cs_gate.py`, `binding_plan.py` and `gpu_gate.py`: a directory holding `calls.tsv`, `cs-<sha256>.bin` and `rs-<sha256>.bin`, captured from the running game.

From a fresh clone, no game data needed:

```sh
git clone https://github.com/tickernelz/scarlett-shaders.git
cd scarlett-shaders
python3 vectors.py
python3 -m unittest discover -s tests
```

With game data:

```sh
export RPF_PATH=/path/to/shaders.rpf
python3 rpf9_shaders.py scan   "$RPF_PATH"
python3 rpf9_shaders.py verify "$RPF_PATH"
python3 rpf9_shaders.py stages "$RPF_PATH" --name VS_VoxelizeGeneric_b300ca2e_Wrapped
python3 rpf9_shaders.py extract "$RPF_PATH" --name MSNC_VS_TransformSkin_eaa4dac2_Wrapped --cache out/cache
python3 measure.py "$RPF_PATH" --count 100 --lanes 16 --workdir out/m --out out/m100.json
python3 exe_dxbc.py /path/to/title.exe --workdir out/x --out out/x.json --lanes 16
python3 parity_gate.py "$RPF_PATH" --stride 66
python3 corpus_census.py "$RPF_PATH" --out out/census.json
python3 blocker_census.py "$RPF_PATH" --jobs 4
```

`blocker_census.py` writes [`docs/coverage.md`](docs/coverage.md) for the commit it ran on. `tools/census-refresh.sh` keeps a newer page: run from a timer with `CENSUS_REPO` (a clone used only by the job), `RPF_PATH` and `DXC_DIR`, it measures `origin/main` once per commit and pushes `coverage.md`, `coverage.json` and the burn-down history to the `coverage` branch. `CENSUS_RUNNER` prefixes the command (a job queue or `timeout`); `CENSUS_ARGS` adds census flags such as `--stride 200`.

With game data and the runtime compute dump:

```sh
python3 cs_gate.py /path/to/dump "$RPF_PATH" out/cs out/cs.json
python3 binding_plan.py verify /path/to/dump --names evidence/compute-lift/cs_gate.json
python3 gpu_gate.py /path/to/dump "$RPF_PATH" out/gpu out/gpu.json
```

## `04 / documentation`

| Path | What it proves |
| --- | --- |
| `DESIGN.md` | the model and every measured number, section by section |
| `evidence/rpf9_layout.md`, `evidence/shader_first_bytes.txt` | archive layout and per-record bytes |
| `evidence/shader_record0.dxbc`, `evidence/shaders_m8/` | the reference record and its lifted HLSL |
| `evidence/sample100-baseline/` | baseline of the first 100 records |
| `evidence/ps-vintrp-mimg/` | pixel-shader texture and interpolation model |
| `evidence/ps-exec-depth/` | depth and null exports, per-lane EXEC, before and after |
| `evidence/compute-lift/` | compute gate output, plan names, run driver note |
| `evidence/compute-binding-plan/` | compute gate re-run against the binding plan |
| `evidence/gpu-binding-gate/` | GPU-path bindings, negative controls, root signature probe |

Every JSON in `evidence/` is written by the command named next to it in `DESIGN.md`. Numbers are never hand-edited.

## `05 / contributing`

Read [CONTRIBUTING.md](CONTRIBUTING.md); pull requests use [.github/pull_request_template.md](.github/pull_request_template.md). On every push and pull request, CI runs: no commented-out source lines in a pull request diff, no internal task ids anywhere in the tree, the bloated-comment check, the file-size check, `vectors.py`, and the unit tests. See `.github/workflows/ci.yml`.

Where help is wanted:

- Lift the remaining pixel-shader ops: `vop3_modifier` (abs, neg, clamp, omod on VOP3), `v_pack_b32_f16` and the VOPC compares in VOP3 encoding.
- Build the GPU readback stage on Windows D3D12 and on vkd3d-proton, so equivalence becomes a hardware result.
- Capture root signatures for graphics pipelines, so graphics shaders can be lifted with their real bindings.
- Explain the fields the decoder still guesses: the FSSM closing frame, the record entry table, the shader pack graphics entries.

## `06 / compared with other projects`

Ports that translate at first use do it inside the game process. This repository lifts offline in bulk and again at pipeline creation, and it checks the result against an ISA reference instead of the validator alone. The public lifter measured here is [TuxBox](https://github.com/brcly/TuxBox) `tools/shader-compiler`: 47 of the 100 records, all mesh shaders, are refused there because a request without a root signature cannot be lifted offline (`DESIGN.md` section 3).

| | TuxBox `tools/shader-compiler` `f7afdd1` | scarlett-shaders |
| --- | --- | --- |
| When | offline, per recorded request | offline in bulk, and again at `CreatePipelineState` |
| Output | HLSL, then `dxc` | HLSL, then `dxc` and `dxv` |
| Checked against | the validator | the validator plus a CPU evaluator over an ISA reference (`evaluate.py`, `parity_gate.py`) |
| Bindings | required in the request | planned per PSO by `binding_plan.py`, contract-checked by `gpu_gate.py` |

Two honest points. TuxBox's compiler is ahead of ours on completeness today: 53 of its 100 records pass the validator on the same sample against 23 of ours, and all 23 of ours also pass there (`DESIGN.md` section 3). And a passing number here is not a picture: the GPU readback stage does not exist yet, the kit has not presented a frame, so translating offline instead of at run time is a design argument until an A/B run, not a measured win.

## `07 / credits`

| Project | License | Used for |
| --- | --- | --- |
| [LLVM](https://github.com/llvm/llvm-project) `llvm-mc` | Apache-2.0 with LLVM exceptions | the opcode name tables are generated from assembled words, and `parity_gate.py` compares whole stages against its disassembly |
| [DirectXShaderCompiler](https://github.com/microsoft/DirectXShaderCompiler) v1.9 | University of Illinois/NCSA | `dxc` turns the lifted HLSL into DXIL and `dxv` validates it; external toolchain, not in this repository |
| [TuxBox](https://github.com/brcly/TuxBox) `tools/shader-compiler` `f7afdd1` | Apache-2.0 | the comparison baseline in `DESIGN.md` section 3; the CLI was read, no code copied |

GPL sources are read as facts only. `shaders.rpf`, the title executable and the runtime compute dump are external inputs and are not part of this repository.

## `08 / license`

MIT, see [LICENSE](LICENSE). The repository ships code and measured evidence, not game data.
