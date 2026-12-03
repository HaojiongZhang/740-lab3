"""Rebuild the fixed input, ONNX reference and FP32 DLC using the bundled ONNX."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference-only',action='store_true')
    args = ap.parse_args()
    import numpy as np
    import onnx
    import onnxruntime as ort
    here = Path(__file__).resolve().parent
    model = here/'onnx/real_esrgan_general_x4v3.onnx'
    onnx.checker.check_model(onnx.load(str(model)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
    yy,xx = np.mgrid[:128,:128]
    image = np.stack([xx/127,yy/127,.25+.5*((xx//8+yy//8)%2)],axis=-1).astype(np.float32)
    data = np.ascontiguousarray(np.transpose(image,(2,0,1))[None])
    reference = session.run(None,{'image':data})[0]
    assert reference.shape==(1,3,512,512)
    data.tofile(here/'in.raw')
    reference.astype(np.float32).tofile(here/'reference.raw')
    (here/'l_in.txt').write_text('in.raw\n')
    if not args.reference_only:
        sdk = Path(os.environ.get('QAIRT_SDK_ROOT','/opt/qcom/aistack/qairt/2.40.0.251030'))
        command = f'source {shlex.quote(str(sdk/"bin/envsetup.sh"))} && qairt-converter --input_network {shlex.quote(str(model))} -d image 1,3,128,128 --output_path {shlex.quote(str(here/"model.dlc"))}'
        subprocess.run(['bash','-lc',command],check=True)
    print('Wrote fixed NCHW float32 input and ONNX Runtime reference'+('' if args.reference_only else ', and converted FP32 DLC'))


if __name__=='__main__':
    main()
