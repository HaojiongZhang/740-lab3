# Natural-image follow-up inputs

Three photographs are fetched from the pinned scikit-image v0.25.2 data tree:

- `astronaut.png`: NASA portrait of Eileen Collins; public domain.
- `coffee.png`: Rachel Michetti, courtesy of Pikolo Espresso Bar; CC0.
- `chelsea.png`: Stefan van der Walt; CC0.

The upstream [data documentation](https://scikit-image.org/docs/0.25.x/api/skimage.data.html)
describes these credits and permissions. `prepare_natural.py` records exact
source URLs and SHA-256 hashes. It takes the central square crop, resizes to
128×128 with Pillow bicubic sampling, and converts RGB bytes to FP32 NCHW values
in [0,1]. The prepared PNGs and compressed input/full ONNX-reference arrays are
retained with the manifest in `natural_inputs/`.

Full, 64/0, 64/8 and 32/8 ONNX outputs are evaluated separately. A seam diagnostic
uses a 16-output-pixel band on both sides of each internal tile boundary. These
checks quantify preservation of full-image model output, not restoration quality
against a high-resolution ground-truth dataset. The 40 dB selection budget is
the study's predefined tolerance, not an industry-standard quality guarantee.
