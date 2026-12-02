Evidence: EXEC predication, VOP3 modifiers, compare masks, the sendmsg whitelist and buffer index addressing

All commands run from the repository root with <rpf> = /mnt/d/Games/GTAVI-xbox/games/GTA6.Xbox.v1.0.2.1/shaders.rpf,
DXC_DIR tools/dxc (dxc 1.9, dxv). DXC_DIR defaults to <repo>/../../tools/dxc.

Before / after (same commands, one change between them)
  python3 measure.py <rpf> --count 100 --lanes 16 --workdir <wd> --out <f>
    before (docs/coverage.json on main, 8 lanes): compiles 24, equivalent 24/24, unsupported 76, 0 errors
    after: compiles 32, equivalent 32/32, unsupported 68, 0 errors (measure_mixed_m100.json)
  python3 measure.py <rpf> --count 100 --stage MS --lanes 16 --workdir <wd> --out <f>
    before: 0 lift, stops needs_descriptor 60, vop3_modifier 19, s_sendmsg 17, v_cmp_eq_f32 4
           (evidence/mtbuf-typed-fetch/measure_ms_m100_after.json)
    after: compiles 21, equivalent 21/21, unsupported 79, 0 errors; stops needs_descriptor 60,
           vop3p_v_fma_mixlo_f16 11, v_madak_f32 3, ... (measure_ms_m100.json)
  python3 blocker_census.py <rpf> --stride 1 --lanes 8 (census.json here, docs/coverage.json updated)
    before: lift_clean 1417, compiles 1412, equivalent 1359/1403, MS 0/9282, 243 classes
    after:  lift_clean 2788, compiles 2763, equivalent 2400/2606, MS 808/9282 (808/808), 250 classes
  python3 vectors.py
    exit 0; decoder 58/58, scc 10752/10752, ops with vectors 190 pass 4476 fail 0, programs, pair_ops,
    texture_ops, texture_model, mtbuf_ops, mtbuf_model, exec_ops, vop3_sendmsg_ops all fail=0
  python3 -m unittest discover -s tests
    51 tests OK, 1 skipped

Files
  measure_ms_m100.json       the MS sample after
  measure_mixed_m100.json    the first-100 mixed sample after
  census.json                blocker_census output (same content as docs/coverage.json)

Notes
  PS keeps its sampling-order differences: 203 of 1,380 checked PS records are not bit equivalent, all in the sampled
  alpha channel; they pre-date this change (13 to 19 mismatching components in the same records before) and no newly
  lifted class changes them. VS is 293 of 296: the three records differ in one component each (sign of zero and NaN
  payloads through the fma chain), also in records that only lift since this change.
