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

This package contains the whole-image compatibility prototype. Tiling, overlap,
multi-engine scheduling and the full Part 2 study are not implemented yet.

## Sources

- [Qualcomm model card and pretrained exports](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3)
- [Original Real-ESRGAN project](https://github.com/xinntao/Real-ESRGAN)
- [Model license](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)

The fixed test image is generated locally from gradients and a checkerboard;
no external image dataset is redistributed.
