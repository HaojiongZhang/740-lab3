"""Prepare a pretrained super-resolution candidate and test QAIRT conversion.

Uses Qualcomm's public float ONNX export. No training or benchmark sweep.
Model assets stay in a temporary folder, not Git.
"""
import hashlib
import json
import shlex
import subprocess
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

WORK = Path('/tmp/lab4_sr_probe')
OUT = Path('results/lab4_part2_candidate')
URL = ('https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/'
       'real_esrgan_general_x4v3/releases/v0.68.0/real_esrgan_general_x4v3-onnx-float.zip')
SDK = '/opt/qcom/aistack/qairt/2.40.0.251030'


def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    archive = WORK/'model.zip'
    if not archive.exists():
        urllib.request.urlretrieve(URL,archive)
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            if not (WORK/entry.filename).resolve().is_relative_to(WORK.resolve()):
                raise ValueError('Unsafe archive path')
        z.extractall(WORK)
    models = list(WORK.rglob('*.onnx'))
    if len(models)!=1:
        raise RuntimeError(f'Expected one ONNX model, found {models}')
    import numpy as np
    import onnx
    import onnxruntime as ort
    modelpath = models[0]
    model = onnx.load(str(modelpath))
    onnx.checker.check_model(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(modelpath),sess_options=options,providers=['CPUExecutionProvider'])
    inp = session.get_inputs()[0]
    shape = inp.shape
    if len(shape)!=4 or any(not isinstance(d,int) for d in shape):
        raise ValueError(f'Expected fixed image input, got {shape}')
    nchw = shape[1]==3
    h,w = shape[-2:] if nchw else shape[1:3]
    yy,xx = np.mgrid[:h,:w]
    image = np.stack([xx/max(w-1,1),yy/max(h-1,1),.25+.5*((xx//8+yy//8)%2)],axis=-1).astype(np.float32)
    data = np.transpose(image,(2,0,1))[None] if nchw else image[None]
    data = np.ascontiguousarray(data,dtype=np.float32)
    reference = session.run(None,{inp.name:data})
    if len(reference)!=1:
        raise ValueError('Expected one image output')
    data.tofile(WORK/'in.raw')
    reference[0].astype(np.float32).tofile(WORK/'reference.raw')
    (WORK/'l_in.txt').write_text('in.raw\n')
    report = dict(model='Real-ESRGAN-General-x4v3',download_url=URL,
                  archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  onnx_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),
                  input_name=inp.name,input_shape=shape,input_layout='NCHW' if nchw else 'NHWC',
                  output_name=session.get_outputs()[0].name,output_shape=list(reference[0].shape),
                  graph_ops=dict(Counter(n.op_type for n in model.graph.node)),
                  opset=[dict(domain=o.domain,version=o.version) for o in model.opset_import],
                  initializer_elements=sum(int(np.prod(t.dims)) for t in model.graph.initializer),
                  onnx_runtime_reference=True,reference_input='Deterministic synthetic RGB gradients and checkerboard; generated locally',
                  code_and_model_license='BSD-3-Clause, retain upstream notices',
                  upstream_license='https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE',
                  installed_sdk='QAIRT 2.40.0.251030',backend_checks_pending=True)
    (OUT/'conversion_check.json').write_text(json.dumps(report,indent=2))
    command = f'source {shlex.quote(SDK+"/bin/envsetup.sh")} && qairt-converter --input_network {shlex.quote(str(modelpath))} -d {shlex.quote(inp.name)} {",".join(map(str,shape))} --output_path {shlex.quote(str(WORK/"model.dlc"))}'
    result = subprocess.run(['bash','-lc',command],capture_output=True,text=True,timeout=240)
    (OUT/'converter.stdout').write_text(result.stdout)
    (OUT/'converter.stderr').write_text(result.stderr)
    report.update(converter_command=command,converter_exit_code=result.returncode,
                  conversion_passed=result.returncode==0 and (WORK/'model.dlc').exists())
    if report['conversion_passed']:
        report['dlc_bytes'] = (WORK/'model.dlc').stat().st_size
        report['dlc_sha256'] = hashlib.sha256((WORK/'model.dlc').read_bytes()).hexdigest()
    (OUT/'conversion_check.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if not report['conversion_passed']:
        print(result.stderr[-3000:],flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    main()
