# Lab 4 confirmation and mechanism tests

This packet supplements the original LLM and super-resolution sweeps. It keeps
exploratory measurements separate from the new confirmation session. Read
`verification.json` and the phase summaries for final accepted counts; a planned
run is not evidence that it completed.

## Measurement design

The initial shortlist has eight LLM and five super-resolution settings, each
scheduled for seven new independently launched process repetitions. Successful
settings therefore have ten descriptive repetitions when the original three are
included. Confidence intervals use the new cohort alone. The output retains
failed attempts and stops subsequent repetitions of a setting after a thermal
stop; partially observed timings are excluded from final feasible rankings.

`thermal_alternatives/` is an explicitly adaptive follow-up: lower-thread mixed
offload and partial NPU offload were selected from previously completed settings
after original finalists hit the temperature guard. This selection happened
before collecting the alternatives' new validation data, but it was informed by
the first confirmation phase and is not presented as an original blind test.

Every case starts at a maximum monitored temperature of at most 38 C. The
independent board watchdog and host monitor stop at 65 C. This is a sampled stop
threshold, not a guarantee that every transient temperature remains below 65 C.
CPU ceilings remain 2.112 GHz; accelerator clocks remain automatic. Clock limits
are restored after each controller exits. Flash attention stays on for all LLM
tests. No other board experiment runs simultaneously.

## Additional hypotheses

- Confirmation: the original fastest settings remain competitive in a new
  session, including thermal feasibility rather than completed-run timing alone.
- Reuse: one-time graph preparation can reverse the preferred SR engine as
  images per process increase. Runs use 4, 16 and 64 sequential batch-one images,
  not larger neural-network batch dimensions.
- Continued LLM use: request timing and thermal feasibility may change across
  three back-to-back requests using a loaded model. The context is cleared
  between requests, so this is model reuse rather than growing conversation history.
- Tiling: halo recomputation preserves reference output across different image
  structures; zero-halo behavior can depend on image content.
- Real prompts: matching first-step logits on identical prompts provides a
  stronger backend diagnostic than successful synthetic timing alone.

## Files

- `selection.json`: configurations and hashes of their original raw sources.
- `protocol.json`: initial confirmation design; the adaptive phase has its own.
- `llm/` and `super_resolution/`: append-only new process records and raw logs.
- `summary.csv`: separate exploration, confirmation and pooled descriptive rows.
- `contrasts.json`: ratios and process-level bootstrap intervals for selected
  comparisons. Intervals are percentile bootstrap intervals, not token-level
  confidence intervals or proof of production reliability.
- `thermal_alternatives/`: separate adaptive selection, records and summaries.
- `supplemental/sr_reuse/`: three process repetitions per engine/reuse count.
- `supplemental/llm_reuse/`: native trial traces from loaded-model request sequences.
- `supplemental/natural_sr/`: correctness and reference-preservation checks on
  astronaut, coffee and Chelsea images; these are not repeated timing experiments.
- `supplemental/real_text/`: prompts, generated text, token IDs and compressed
  first-step full-vocabulary logits. Later logits are not compared after
  autoregressive contexts diverge.

The engine option selects a backend, not an exclusive processor. For example,
`ngl=4` is partial offload with CPU work remaining. Unsupported operators and
host coordination can also use the CPU. Per-operator placement is not inferred
from a backend label or layer count alone.

The SR cold-batch metric includes process lifetime, QNN setup and on-board I/O,
but excludes host preprocessing/assembly. As in exploration, only one output per
worker/tile assignment is retained for checking. It does not measure a complete
application exporting every processed image to a separate file. Natural-image
PSNR measures agreement with full-image ONNX output, not restoration quality
against high-resolution ground truth. Real-text diagnostics do not establish
corpus-level language quality or perplexity. Board energy, hardware utilization
and physical heterogeneous DRAM traffic remain unmeasured.

## Reproduce

Use the already provisioned lab container and connected board, with no other
benchmark active. Start Windows ADB first. This session used the Docker host
address `192.168.65.254` because the default host name resolved to an unreachable
IPv6 address; verify the reachable address for a different Docker installation.

```bash
python scripts/confirm_lab4.py
python scripts/confirm_lab4.py --thermal-alternatives
python workloads/6_super_resolution/prepare_natural.py
```

Build `scripts/llm_reuse_trace.c` and `scripts/llm_logits_check.c` with the lab's
Android API 31 NDK compiler using `-shared -fPIC -O2 -ldl`, and push the resulting
`libllm_reuse_trace.so` and `libllm_logits_check.so` to `/data/local/tmp/`.
Then run the serial follow-ups or individual phases:

```bash
python scripts/supplement_lab4.py
python scripts/check_lab4_affinity.py
python scripts/analyze_lab4_affinity.py
python scripts/analyze_lab4_confirmation.py
python scripts/analyze_lab4_confirmation.py --output results/lab4_confirmation/thermal_alternatives
python scripts/analyze_lab4_supplemental.py --plots
python scripts/plot_lab4_confirmation.py
python scripts/index_lab4_followups.py
python scripts/verify_lab4_followups.py
```

Controllers resume retained case identities. For a genuinely independent
reproduction, use a fresh output packet. `run_lab4_followups.py` is the serial
queue used during collection; its marker files prevent overlapping phases.

## CPU affinity correction

The SR `cpu1`, `cpu4` and `cpu8` identifiers count QNN worker processes. They do not count strictly confined CPU cores. The final audit found five active helpers with masks expanded to cores 0–7, despite the main thread retaining core7. The diagnostic and thread CPU-tick snapshots are retained in `supplemental/affinity/`; its timings are excluded from performance comparisons. This correction concerns the QNN CPU backend, not the supplied LLM thread-count parameter.
