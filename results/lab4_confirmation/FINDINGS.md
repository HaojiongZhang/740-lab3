# Report-ready findings from the additional measurements

## Evidence and interpretation

The new collection contains **82 successful confirmation processes**, **21
successful SR reuse processes**, **21 natural-image checks**, and **15 real-text
diagnostics**. Eleven configurations completed seven new independent process
repetitions each, giving ten descriptive repetitions when combined with their
three exploratory measurements. Five additional successful confirmation runs
belong to settings later stopped by the temperature guard; these partial
settings are excluded from feasible timing rankings.

There were ten guarded thermal stops across all phases. Subsequent repetitions
of each stopped setting were skipped. One invalid real-text CLI invocation was
retained as a setup diagnostic and excluded from numerical comparisons. An
initial unused-hook probe is also retained separately. Failed or censored runs
are not silently replaced with successful timings.

All cases used a CPU ceiling of 2.112 GHz, automatic accelerator clocks, a maximum
starting sensor temperature of 38 C, and a 65 C sampled stop threshold. The highest
reported stop sample was 67.4 C: the threshold triggers termination and does not
guarantee zero overshoot between samples. Original CPU ceilings were restored.
All LLM tests requested flash attention on. Timing confirmation checks verified
the benchmark's actual flash-attention and configuration fields.

The tables below use the **new seven-process cohorts**, not pooled exploratory
data. Variation is sample standard deviation. Percentile-bootstrap 95% intervals
are available for process means and selected contrasts; they do not quantify
production failure probability. Adaptive LLM alternatives were measured in a
later phase, so their comparison with first-phase baselines is unpaired and
potentially affected by session drift.

## LLM: timing and thermal feasibility are different objectives

| Prompt/generated | Placement | Threads / offloaded layers / microbatch | Request latency, s | Prefill tokens/s | Decode tokens/s |
|---|---|---|---:|---:|---:|
|512/64|CPU|8 /0 /512|2.649±0.033|353.95|53.26|
|512/64|GPU offload|8 /4 /512|2.387±0.041|393.83|58.97|
|512/64|NPU offload|4 /16 /128|1.262±0.003|1320.29|73.21|
|64/512|CPU|4 /0 /512|13.146±0.008|193.68|39.95|
|64/512|GPU offload|4 /4 /512|10.487±0.016|210.87|50.28|
|64/512|Partial NPU offload, adaptive phase|4 /4 /512|10.019±0.021|224.70|52.60|

For prompt-heavy requests, NPU offload with microbatch 128 is 1.89 times faster
than the GPU baseline in native request latency; the paired-round bootstrap
ratio interval is [1.867,1.912]. Much of the benefit comes from prefill, where
the measured rate is 1320 versus 394 tokens/s. Native request time excludes model
loading, tokenization and sampling, so this is not full application response time.

The original microbatch 512 NPU finalist stopped during its first new attempt.
Both four-thread mixed decode finalists stopped after one successful new run;
the one-thread mixed alternative stopped after three successful new runs.
Therefore, their attractive completed-run timings do not establish feasibility
under this temperature policy. The one-thread result is a direct counterexample
to treating three successful repetitions as sufficient thermal evidence.

Partial NPU offload completed seven new isolated requests and had a modestly
lower mean latency than the GPU baseline for decode-heavy work. This comparison
is consistent with the exploratory direction but crosses collection phases;
the small advantage should not be presented as a precisely isolated causal effect.
Backend labels describe requested placement. With four offloaded layers, CPU
work remains; a backend name does not establish exclusive processor use or
identical per-operator routing.

### Repeated loaded-model requests

Four eligible configurations attempted three back-to-back requests after the
standard warmup, without reloading the model. Every sequence reached the guard
before all three requests completed:

| Configuration | Completed requests before stop / target |
|---|---:|
|GPU,4 threads,4 layers,64/512|2 /3|
|NPU,4 threads,16 layers, microbatch 128,512/64|1 /3|
|GPU,8 threads,4 layers,512/64|1 /3|
|NPU,4 threads,4 layers,64/512|1 /3|

These are censored observations, not four successful sustained-throughput
measurements. They show that isolated-request results do not justify a
sustained deployment recommendation under the current cooling arrangement.
They do not show that the hardware is incapable of longer operation under
different cooling or power settings. No thermal-throttling claim is made:
the observed events are stops imposed by the experiment's policy.

## Super resolution: graph lifetime changes the preferred engine

The CPU label means one QNN worker process, not one core. A short affinity audit found five active compute helpers expanding to cores 0–7 while the main thread remained on core 7. The launch mask did not constrain the complete backend thread pool; all CPU replication results must be interpreted as worker-process counts.

Seven new processes per setting confirm the original service/cold distinction:

| Setting | Image-service span, ms | Four-image cold throughput, images/s |
|---|---:|---:|
|Whole-image CPU (one worker)|165.42±0.65|5.032±0.088|
|Whole-image GPU|55.04±0.68|4.409±0.067|
|Whole-image NPU|18.21±0.94|2.716±0.036|
|64-pixel cores,8-pixel halo, NPU|34.94±1.58|3.448±0.056|
|64-pixel cores,8-pixel halo, GPU+NPU|58.37±5.43|4.194±0.138|

Whole-image NPU service is 9.08 times faster than CPU (one worker), while CPU (one worker) cold
throughput is 1.85 times higher. The respective paired bootstrap ratio intervals
are [8.748,9.409] and[1.834,1.871]. For 64/8 tiling, combining GPU and NPU increases
cold throughput by about 22% while increasing image-service span by about 67%.
The span includes dependent worker progress and queueing, so its reciprocal
is not the measured throughput.

Three new processes per reuse count directly test setup amortization:

| Images per prepared process | CPU (one worker) images/s | GPU images/s | NPU images/s |
|---:|---:|---:|---:|
|4|5.054±0.036|4.455±0.031|2.709±0.006|
|16|5.795±0.001|10.416±0.101|9.321±0.176|
|64|Thermal stop|Thermal stop|23.916±0.341|

CPU (one worker) is preferred for four-image cold batches, GPU for the tested 16-image
batches, and NPU is the only engine to complete all three 64-image processes.
This supports a graph-lifetime explanation instead of a universal fastest-engine
claim. No 64-image speedup over CPU/GPU is calculated because their timings are
censored. Reuse count is sequential batch-one inference, not a larger tensor
batch dimension. Only one output per worker is retained for checking, and host
preprocessing/assembly are excluded; these rates are not file-to-file application
throughput exporting every processed image.

## Natural inputs: overlap is a content-dependent fidelity tradeoff

All 21 board checks passed numerical agreement with their matching ONNX
references. The following measured NPU PSNR values compare the assembled
result with full-image ONNX output:

| Image |64/0 core/halo|64/8 core/halo|32/8 core/halo|
|---|---:|---:|---:|
|Astronaut|36.37 dB|64.17 dB|47.80 dB|
|Coffee|41.82 dB|64.84 dB|51.58 dB|
|Chelsea|44.78 dB|69.20 dB|52.93 dB|

Zero-halo 64-pixel tiling fails the predefined 40 dB budget on Astronaut but
passes on the other photographs. A conclusion based only on mean fidelity or
one image would miss that failure. An eight-pixel halo passes on all three
inputs, with 56.25% extra leading convolution work for 64-pixel cores and 125%
extra for 32-pixel cores. These observations support halo recomputation as a
reference-preservation strategy on the tested inputs, not a universal guarantee
or a perceptual-quality result against high-resolution ground truth.

## Real text: strong agreement does not mean identical generation

Fifteen valid captures cover three prompts on CPU, GPU, NPU, mixed placement,
and NPU with Q8 KV. All 12 non-CPU cases agree with CPU on the first-step
highest-logit token. Full-vocabulary cosine similarity ranges from 0.999589
to 0.999940, while relative logit L2 differences range from 1.23% to 3.52%.
Nine of twelve non-CPU sequences match all 32 generated CPU tokens; three
Factual Summary sequences match the first 12 tokens before diverging.

Within the requested NPU backend, Q8 versus FP16 KV changes first-step logits
by approximately 1.07–1.38% in relative L2, but produces identical 32-token
sequences on these three prompts. This does not establish equal perplexity or
general language quality. Per-operator routing is not verified, so differences
cannot be attributed solely to the arithmetic precision of the cache.

Real-text validity means successful capture, expected vocabulary shape and
finite logits. There is no post-hoc numerical pass threshold or language-quality
certification. The raw synthetic-prompt-count field is unused for these CLI
cases: the recorded prompt file and command define the actual real-text input.

## Report conclusions and remaining limits

The additional data support three conclusions: configuration choice
depends on workload phase; startup amortization changes SR engine preference;
and thermal feasibility must be checked separately from timing variation.
Reference fidelity adds another constraint to tiled SR. The real-text checks
also prevent claiming bitwise-equivalent outputs from synthetic performance
tests alone.

Energy, joules/token or image, hardware utilization and physical DRAM traffic
remain unmeasured. No energy frontier, energy-weighted winner or measured
heterogeneous roofline is supported. The natural-image sample is small, the
reuse experiment has three process repetitions per completed setting, and the
seven-run confirmation intervals remain conditional on this board, input and
runtime protocol. Cooler operation or controlled accelerator power modes would
be needed to evaluate longer LLM sequences within the same guard.
