"""Prepare licensed natural images and separate full/tiled ONNX references."""
import hashlib,json,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image,__version__ as pillow_version
from prepare_sweep import session,quality

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/lab4_confirmation/natural_images'
ASSETS=HERE/'natural_inputs'
WORK=Path('/tmp/lab4_sr_natural')

def main():
    for p in (OUT,ASSETS,WORK):p.mkdir(parents=True,exist_ok=True)
    records=[]
    for name,credit in [('astronaut','NASA; public domain'),('coffee','Rachel Michetti; CC0'),('chelsea','Stefan van der Walt; CC0')]:
        url=f'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/{name}.png'
        source=ASSETS/(name+'.png')
        if not source.exists():urllib.request.urlretrieve(url,source)
        image=Image.open(source).convert('RGB');w,h=image.size;k=min(w,h)
        crop=image.crop(((w-k)//2,(h-k)//2,(w+k)//2,(h+k)//2)).resize((128,128),Image.Resampling.BICUBIC)
        crop.save(ASSETS/(name+'_128.png'))
        parent=np.ascontiguousarray(np.asarray(crop,dtype=np.float32).transpose(2,0,1)[None]/255)
        dest=WORK/name;dest.mkdir(exist_ok=True)
        parent.tofile(dest/'parent.raw')
        full=session('/tmp/lab4_sr_sweep/sr_128.onnx').run(None,{'image':parent})[0]
        variants=[]
        for t,h in [(128,0),(64,0),(64,8),(32,8)]:
            size=t+2*h;vname=f't{t}_h{h}';folder=dest/vname;folder.mkdir(exist_ok=True)
            sess=session(f'/tmp/lab4_sr_sweep/sr_{size}.onnx');assembled=np.empty_like(full);tiles=[]
            for y in range(0,128,t):
                for x in range(0,128,t):
                    y0=max(0,min(y-h,128-size));x0=max(0,min(x-h,128-size));idx=len(tiles)
                    patch=np.ascontiguousarray(parent[:,:,y0:y0+size,x0:x0+size]);patch.tofile(folder/f'tile_{idx}.raw')
                    a=sess.run(None,{'image':patch})[0];dy,dx=4*(y-y0),4*(x-x0)
                    assembled[:,:,4*y:4*(y+t),4*x:4*(x+t)]=a[:,:,dy:dy+4*t,dx:dx+4*t]
                    tiles.append(dict(index=idx,x=x,y=y,x0=x0,y0=y0,size=size,core=t))
            assembled.tofile(folder/'reference.raw')
            # Emphasize seams: a 16-output-pixel band on both sides of each internal core boundary.
            band=np.zeros((512,512),dtype=bool)
            for b in range(t*4,512,t*4):band[max(0,b-16):min(512,b+16),:]=True;band[:,max(0,b-16):min(512,b+16)]=True
            q=quality(assembled,full)
            if band.any():q['seam_band_rmse']=float(np.sqrt(np.mean((assembled-full)[:,:,band].astype(np.float64)**2)))
            variants.append(dict(name=vname,core=t,halo=h,input_size=size,tiles=tiles,quality_vs_whole_onnx=q))
        np.savez_compressed(ASSETS/(name+'_reference.npz'),input=parent,full_reference=full)
        records.append(dict(name=name,source=url,license_credit=credit,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(parent.tobytes()).hexdigest(),preprocessing='Central square crop, Pillow bicubic resize to 128x128, RGB uint8 /255, FP32 NCHW',variants=variants))
        print('NATURAL_READY',name,flush=True)
    manifest=dict(images=records,pillow_version=pillow_version,license_source='https://scikit-image.org/docs/0.25.x/api/skimage.data.html',scope='Agreement with full-image pretrained ONNX output, not restoration accuracy against HR ground truth')
    (ASSETS/'manifest.json').write_text(json.dumps(manifest,indent=2));(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
