# Lab 4 Part 2: super-resolution study

The completed study contains **33 settings × 3 independent repetitions = 99
successful timed runs**, plus one excluded validation pilot. Every setting ran
on the board; mixed mappings use actual concurrent tile workers or an explicit
serial stage handoff. There were no failed cases or thermal stops. Peak monitored
temperature was **51.2 C**. Original CPU frequency ceilings were restored.

The workload is Real-ESRGAN-General-x4v3, with fixed 128×128 RGB input and
512×512 output. The input is a deterministic synthetic gradient/checkerboard,
not a natural-image restoration dataset. All assembled outputs passed numerical
checks against matching ONNX references. Twenty-five settings also met the
separate 40 dB full-image fidelity gate; eight zero-halo tiled settings did not.

For the documented timing boundaries, whole-image NPU has the lowest mean
image-service span, **17.72 ± 0.69 ms** (sample SD). Whole-image CPU1 has the
highest four-image cold-batch throughput, **5.069 ± 0.022 images/s**. The latter
includes setup, process lifetime and on-board file I/O. Host preprocessing and
output assembly are excluded. A split image-service span retains queueing,
file handoff and late tail-process setup; it is not pure warmed pipeline latency.
Energy, true hardware utilization and heterogeneous DRAM traffic are unmeasured.

- `protocol.json`: hypotheses, timing definitions, hardware controls and gates.
- `matrix.json`: all 33 planned configurations.
- `assets.json`: converted graph hashes, converter commands and tile geometry.
- `raw.jsonl`: per-run timing, profiles, numerical checks and temperature samples.
- `runs/`: retained QNN profile logs/CSVs, commands' output and input lists.
- `summary.csv`: process-level means, sample SD, CoV, fidelity and temperature.
- `stage_times.csv`: native graph work and separate QNN setup events. INIT
  includes COMPOSE and FINALIZE; never add parent and child durations together.
- `ranking.json`: quality-constrained service/throughput rankings and the
  two-metric Pareto frontier; no energy ranking is inferred.
- `audit.json`, `verification.json`: checks including independent metric and
  summary recomputation, repetition counts and clock restoration.
- `guard_validation.json`: harmless over-limit watchdog termination test.
- `clock_backup.json`, `clock_restore.json`: original and restored ceilings.

The exporter, runner, full reproduction instructions and analysis programs are
in `workloads/6_super_resolution/`. The ACM report, vector plots and requirement
coverage checklist are in `reports/lab4_part2/`. Generated tile model duplicates
are recreated from the committed baseline ONNX model rather than redistributed.

## Affinity correction from the follow-up audit

CPU1, CPU4 and CPU8 count worker processes, not confined CPU cores. The main
thread requests the documented mask, but active QNN CPU helpers were observed
expanding their masks to cores0�7. The numerical results remain measurements of
those worker configurations; the earlier strict single-core interpretation is
unsupported. The matched balanced/synchronous/basic diagnostic is retained in
`results/lab4_confirmation/supplemental/affinity/`.
