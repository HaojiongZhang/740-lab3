"""Deploy, verify and time the Part 2 super-resolution workload."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOARD_DIR = '/data/local/tmp/part2_sr_probe'

# Register the whole-image baseline as required by the Part 2 framework.
sys.path.insert(0,str(ROOT))
from profiler import MODELS
MODELS['sr128'] = dict(dir='part2_sr_probe',dlc='model.dlc',list='l_in.txt',macs=19808649216)


def task_check(board,reference):
    """Check output-image fidelity against the matching ONNX image."""
    import numpy as np
    a=np.asarray(board,dtype=np.float64).reshape(-1)
    b=np.asarray(reference,dtype=np.float64).reshape(-1)
    if a.size!=b.size or not np.isfinite(a).all():return False,'Output shape or finite-value failure'
    rmse=float(np.sqrt(np.mean((a-b)**2)))
    psnr=float(-20*np.log10(rmse)) if rmse else float('inf')
    return psnr>=40,f'image PSNR {psnr:.2f} dB versus ONNX reference (40 dB required)'


def run(*args):
    return subprocess.run(args,check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--deploy',action='store_true')
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--time',action='store_true',help='Time the three whole-image baselines with repeated guarded batches')
    ap.add_argument('--sweep',action='store_true',help='Run the complete tiling and stage-placement study')
    args = ap.parse_args()
    if not (args.deploy or args.check or args.time or args.sweep):
        ap.error('Use --deploy, --check, --time, or --sweep')
    if args.deploy:
        sdk = Path(os.environ.get('QAIRT_SDK_ROOT','/opt/qcom/aistack/qairt/2.40.0.251030'))
        runtime = [sdk/'bin/aarch64-android/qnn-net-run']
        runtime += [sdk/'lib/aarch64-android'/name for name in (
            'libQnnCpu.so','libQnnGpu.so','libQnnHtp.so','libQnnHtpPrepare.so',
            'libQnnHtpV81Stub.so','libQnnSystem.so')]
        # This port targets the lab's SM8850 / Hexagon v81 board.
        skeleton = list((sdk/'lib').glob('hexagon-v81/**/libQnnHtpV81Skel.so'))
        signed = [p for p in skeleton if 'signed' in p.parts]
        unsigned = [p for p in skeleton if 'unsigned' in p.parts]
        if not (unsigned or signed):
            raise SystemExit('QAIRT v81 skeleton not found')
        runtime.append((unsigned or signed)[0])
        for path in runtime:
            if not path.is_file():
                raise SystemExit(f'Runtime file missing: {path}')
        run('adb','shell','mkdir','-p',BOARD_DIR)
        for path in [HERE/'model.dlc',HERE/'in.raw',HERE/'l_in.txt',*runtime]:
            run('adb','push',str(path),BOARD_DIR+'/')
        for name in ('llm_supervise.sh','llm_thermal_guard.sh'):
            run('adb','push',str(ROOT/'scripts'/name),'/data/local/tmp/'+name)
        run('adb','shell','chmod','755',BOARD_DIR+'/qnn-net-run')
    if args.check:
        run(sys.executable,str(HERE/'check_outputs.py'),'--assets',str(HERE))
        import numpy as np
        ref=np.fromfile(HERE/'reference.raw',dtype=np.float32)
        for engine in ('cpu','gpu','npu'):
            actual=np.fromfile(ROOT/'results/lab4_part2_candidate'/(engine+'_output.raw'),dtype=np.float32)
            ok,message=task_check(actual,ref)
            print(engine,message,'PASS' if ok else 'FAIL')
            if not ok:raise SystemExit(1)
    if args.time or args.sweep:
        flags=[] if args.sweep else ['--baseline-only']
        run(sys.executable,str(HERE/'prepare_sweep.py'))
        run(sys.executable,str(HERE/'sweep.py'),*flags)
        run(sys.executable,str(HERE/'summarize.py'))


if __name__=='__main__':
    main()
