# Real ESRGAN super resolution

Pretrained Real-ESRGAN-General-x4v3 converts a float32 RGB image from
`[1,3,128,128]` to `[1,3,512,512]`, both NCHW. The included `model.dlc` was
converted with QAIRT 2.40.0.251030 and checked on the lab SM8850 board using
the CPU, GPU and Hexagon v81 NPU backends.

## Files

- `model.dlc`: converted FP32 model, usable by all three backends.
- `onnx/`: pretrained ONNX graph, external weights and upstream metadata.
- `in.raw`, `l_in.txt`: fixed synthetic RGB input and runtime input list.
- `reference.raw`: float32 ONNX Runtime output for that input.
- `manifest.json`: asset hashes, provenance and shapes.
- `LICENSE`: upstream BSD-3-Clause notice for the model.

Qualcomm runtime executables and libraries are supplied by the installed SDK;
they are not included in this folder.

## Deploy and check

Run inside the lab container with the board connected and no other benchmark
running:

```bash
python workloads/6_super_resolution/run.py --deploy --check
```

Deployment uses the installed QAIRT SDK and places the model and runtime in
`/data/local/tmp/part2_sr_probe`. Set `QAIRT_SDK_ROOT` if the SDK is installed
elsewhere. The supplied deployment targets Hexagon v81.

The check runs one inference per engine after cooling to at most 38 C. It uses
the independent board watchdog and host monitor with a 65 C stop threshold,
then restores the original CPU clock ceilings. Results are saved under
`results/lab4_part2_candidate/`.

## Rebuild

Install the handout's conversion dependencies once:

```bash
apt-get update
apt-get install -y libc++1-14 libc++abi1-14 libunwind-14
python -m pip install numpy==1.26.4 onnx==1.16.1 onnxruntime
python workloads/6_super_resolution/export_super_resolution.py
```

Conversion retains FP32 storage so the CPU backend can load the same DLC.
The NPU may use lower precision internally. `--reference-only` regenerates
the fixed input and reference without running the converter. Reference output
bits can vary with ONNX Runtime version and CPU implementation.

## Verification scope

The original single-image check passed on all three engines. Relative L2 errors
against the ONNX Runtime reference were CPU `5.02e-7`, GPU `4.82e-7`, and NPU
`4.45e-4`, below the predefined `0.01` limit. Outputs also passed shape and
finite-value checks. These results verify numerical agreement for one fixed
input; they do not establish restoration quality over a dataset.

## Reproduce the Part 2 study

After deployment and checking, run:

```bash
python workloads/6_super_resolution/run.py --time
python workloads/6_super_resolution/run.py --sweep
python workloads/6_super_resolution/summarize.py
python workloads/6_super_resolution/verify_results.py
python workloads/6_super_resolution/plot_results.py
```

`--time` runs the three whole-image baselines; `--sweep` resumes the full
33-setting, three-repetition study without duplicating successful repetitions.
Use a fresh results folder for an independent reproduction. Install Matplotlib
for plotting. The Android NDK API 31 compiler is found through
`ANDROID_NDK_ROOT`, `ANDROID_NDK_HOME`, or the lab's `.toolchain/android-ndk-r27d`.
The coordinator and independent thermal guard are built/deployed automatically.
Only this workload should be running. Root ADB access is required for affinity,
clock limits and the thermal process-group guard.

The preparation script regenerates static tile models (32, 48, 64, 80 and 128
input pixels), references, and trunk/tail models from the committed ONNX weights.
Generated duplicate model files are temporary; `assets.json` records hashes,
converter commands, tile geometry and algorithm-only reference fidelity.

The matrix contains 24 tiling placements and all nine CPU/GPU/NPU trunk/tail
placements. Tile core/halo pairs are 128/0, 64/0, 64/8, 32/0 and 32/8.
CPU1, CPU4 and CPU8 count independent worker processes, not strictly confined
cores or QNN thread settings. The launch requests main-thread affinities, but a
follow-up audit found five active CPU compute helpers expanding to cores 0–7.
The QNN CPU backend therefore manages a multithreaded pool even for CPU1.
Mixed workers receive tiles round-robin. The split materializes a 3 MiB
intermediate per image, then launches the output stage; no free handoff is assumed.

Each case processes four copies of the fixed image and has three independent
process repetitions. The first image per worker/stage is excluded only from
the post-initial-image graph metrics. Cold-batch wall time includes all four,
process creation, setup, file I/O and shutdown. Image-service span is earliest
graph-call start to latest dependent completion; split spans include queueing,
file handoff and late tail-process setup. It is not pure warmed pipeline latency.
Host tile extraction and output assembly are outside board timing. Native graph
work is the sum of QNN execute durations, not parallel latency.

All cases use CPU ceilings of 2.112 GHz, automatic accelerator clocks and QNN
balanced mode. Cases wait until the hottest monitored sensor is at most 38 C.
An independent board guard stops the whole process group at 65 C; original
CPU ceilings are restored afterward. This guard was separately tested using
a harmless sleeping process and a synthetic over-limit sensor.

Raw records, QNN logs, summaries, stage timings, numerical checks, thermal
samples, clock restoration and the experiment protocol are retained in
`results/lab4_super_resolution/`. Report source and vector figures are in
`reports/lab4_part2/`. Backend accuracy is checked against the matching tiled
ONNX output; selection separately requires at least 40 dB fidelity to the full
image ONNX output. An output can pass numerical checks yet fail that budget.
Energy, accelerator utilization and heterogeneous memory traffic are unmeasured;
no assumed power is reported as a measurement.

Focused confirmation, graph-reuse and natural-image follow-ups are retained in
`results/lab4_confirmation/`. Their findings distinguish isolated timing from
thermal feasibility, and correct the earlier interpretation of CPU1 as one core.

## Sources

- [Qualcomm model card and pretrained exports](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3)
- [Original Real-ESRGAN project](https://github.com/xinntao/Real-ESRGAN)
- [Model license](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)

The fixed test image is generated locally from gradients and a checkerboard;
no external image dataset is redistributed.
