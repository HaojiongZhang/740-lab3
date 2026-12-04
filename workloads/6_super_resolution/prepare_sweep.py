"""Build fixed tile DLCs and ONNX references for the Part 2 study."""
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = Path('/tmp/lab4_sr_sweep')
OUT = ROOT/'results/lab4_super_resolution'
SDK = Path('/opt/qcom/aistack/qairt/2.40.0.251030')


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])


def convert(path,inputs):
    dlc = path.with_suffix('.dlc')
    command = f'source {shlex.quote(str(SDK/"bin/envsetup.sh"))} && qairt-converter --input_network {shlex.quote(str(path))}'
    for name,shape in inputs.items():
        command += f' -d {shlex.quote(name)} {",".join(map(str,shape))}'
    command += ' --output_path '+shlex.quote(str(dlc))
    if not dlc.exists():
        result = subprocess.run(['bash','-lc',command],capture_output=True,text=True,timeout=180)
        (OUT/(path.stem+'_convert.stdout')).write_text(result.stdout)
        (OUT/(path.stem+'_convert.stderr')).write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr[-2500:])
    return dict(path=str(dlc),sha256=hashlib.sha256(dlc.read_bytes()).hexdigest(),command=command)


def quality(a,b):
    diff = a.astype(np.float64)-b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff*diff)))
    return dict(rmse=rmse,psnr_db=(float(-20*np.log10(rmse)) if rmse else None),
                relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(b.astype(np.float64)),1e-30)))


def main():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    parent = np.fromfile(HERE/'in.raw',dtype=np.float32).reshape(1,3,128,128)
    full_ref = np.fromfile(HERE/'reference.raw',dtype=np.float32).reshape(1,3,512,512)
    parent.tofile(WORK/'parent.raw')
    original = onnx.load(str(HERE/'onnx/real_esrgan_general_x4v3.onnx'))
    onnx.external_data_helper.convert_model_from_external_data(original)
    models = {}
    for size in (32,48,64,80,128):
        model = onnx.ModelProto()
        model.CopyFrom(original)
        for value,dim in ((model.graph.input[0],size),(model.graph.output[0],size*4)):
            value.type.tensor_type.shape.dim[2].dim_value = dim
            value.type.tensor_type.shape.dim[3].dim_value = dim
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model)
        path = WORK/f'sr_{size}.onnx'
        onnx.save(model,str(path))
        onnx.checker.check_model(model)
        if size==128 and not path.with_suffix('.dlc').exists():
            shutil.copyfile(HERE/'model.dlc',path.with_suffix('.dlc'))
        models[size] = convert(path,{'image':[1,3,size,size]})
        print('MODEL_READY',size,flush=True)
    variants = []
    for core,halo in ((128,0),(64,0),(64,8),(32,0),(32,8)):
        name = f't{core}_h{halo}'
        folder = WORK/name
        folder.mkdir(exist_ok=True)
        size = core+2*halo
        sess = session(WORK/f'sr_{size}.onnx')
        assembled = np.empty_like(full_ref)
        tiles = []
        for y in range(0,128,core):
            for x in range(0,128,core):
                y0 = max(0,min(y-halo,128-size))
                x0 = max(0,min(x-halo,128-size))
                data = np.ascontiguousarray(parent[:,:,y0:y0+size,x0:x0+size])
                index = len(tiles)
                data.tofile(folder/f'tile_{index}.raw')
                prediction = sess.run(None,{'image':data})[0]
                dy,dx = (y-y0)*4,(x-x0)*4
                assembled[:,:,y*4:(y+core)*4,x*4:(x+core)*4] = prediction[:,:,dy:dy+core*4,dx:dx+core*4]
                tiles.append(dict(index=index,x=x,y=y,x0=x0,y0=y0,size=size,core=core))
        assembled.tofile(folder/'reference.raw')
        q = quality(assembled,full_ref)
        variants.append(dict(name=name,core=core,halo=halo,input_size=size,tiles=tiles,
                             work_multiplier=(size/core)**2,quality_vs_whole_onnx=q,
                             model=models[size]))
        print('TILING_READY',name,q,flush=True)
    # Split immediately before pixel shuffle: convolution trunk + bandwidth-heavy tail.
    model = onnx.shape_inference.infer_shapes(original)
    split = next(n.input[0] for n in model.graph.node if n.op_type=='DepthToSpace')
    extractor = onnx.utils.Extractor(model)
    a = extractor.extract_model(['image'],[split])
    b = extractor.extract_model([split,'image'],['upscaled_image'])
    onnx.save(a,str(WORK/'trunk.onnx'))
    onnx.save(b,str(WORK/'tail.onnx'))
    trunk = convert(WORK/'trunk.onnx',{'image':[1,3,128,128]})
    tail = convert(WORK/'tail.onnx',{split:[1,48,128,128],'image':[1,3,128,128]})
    feature = session(WORK/'trunk.onnx').run(None,{'image':parent})[0]
    combined = session(WORK/'tail.onnx').run(None,{split:feature,'image':parent})[0]
    assert quality(combined,full_ref)['relative_l2']<1e-5
    feature.tofile(WORK/'features_reference.raw')
    assets = dict(parent_shape=[1,3,128,128],output_shape=[1,3,512,512],variants=variants,
                  models=models,split_tensor=split,trunk=trunk,tail=tail,
                  split_reference_check=quality(combined,full_ref),
                  boundary_policy='Fixed patches shift within the image at edges; no input padding beyond the original image',
                  quality_peak_value=1.0)
    (OUT/'assets.json').write_text(json.dumps(assets,indent=2))
    (WORK/'assets.json').write_text(json.dumps(assets,indent=2))
    print('ASSETS_READY',flush=True)


if __name__=='__main__':
    main()
