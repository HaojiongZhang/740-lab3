"""Deploy the converted candidate or check one inference on each engine."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOARD_DIR = '/data/local/tmp/part2_sr_probe'


def run(*args):
    return subprocess.run(args,check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--deploy',action='store_true')
    ap.add_argument('--check',action='store_true')
    args = ap.parse_args()
    if not (args.deploy or args.check):
        ap.error('Use --deploy, --check, or both')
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
        run(sys.executable,str(ROOT/'scripts/check_lab4_super_resolution.py'),'--assets',str(HERE))


if __name__=='__main__':
    main()
