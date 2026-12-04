"""One guarded correctness inference per backend for the Part 2 candidate."""
import json
import argparse
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,TimeoutError
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from profiler import Profiler
from scripts import sweep_lab4_llm as sweep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets',type=Path,default=Path('/tmp/lab4_sr_probe'))
    args = ap.parse_args()
    out = Path('results/lab4_part2_candidate')
    out.mkdir(parents=True,exist_ok=True)
    p = Profiler()
    folder = '/data/local/tmp/part2_sr_probe'
    pidfile = folder+'/probe.pid'
    reference = np.fromfile(args.assets/'reference.raw',dtype=np.float32)
    policies = [f'/sys/devices/system/cpu/cpufreq/policy{i}/scaling_max_freq' for i in (0,6)]
    originals = {path:sweep.shell(p,'cat '+path).strip() for path in policies}
    results = []
    def kill_owned():
        pid = p.device.shell('cat '+pidfile,timeout=5)[0].strip()
        if pid.isdigit():
            p.device.shell('su 0 kill -KILL '+pid,timeout=5)
    try:
        for path in policies:
            sweep.shell(p,'su 0 sh -c '+shlex.quote('echo 2112000 > '+path))
        for engine,lib in [('cpu','libQnnCpu.so'),('gpu','libQnnGpu.so'),('npu','libQnnHtp.so')]:
            temps = sweep.temperature(p)
            while max(temps.values())>38:
                print('Cooling',max(temps.values()),flush=True)
                time.sleep(5)
                temps = sweep.temperature(p)
            samples = [temps]
            guard = folder+'/guard_'+engine+'.log'
            sweep.shell(p,'rm -f '+guard+' '+pidfile)
            command = f'cd {folder} && echo $$ > {pidfile} && exec env LD_LIBRARY_PATH={folder} ADSP_LIBRARY_PATH={folder} ./qnn-net-run --dlc_path model.dlc --backend {lib} --input_list l_in.txt --output_dir check_{engine} --num_inferences 1'
            supervised = 'sh /data/local/tmp/llm_supervise.sh '+' '.join(map(shlex.quote,[guard,'65000',' '.join(p._thermal._paths),command]))
            begin = time.monotonic()
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(p.device.shell,supervised,timeout=90)
                try:
                    while True:
                        try:
                            stdout,stderr,rc = future.result(timeout=.4)
                            break
                        except TimeoutError:
                            temps = sweep.temperature(p)
                            samples.append(temps)
                            if max(temps.values())>=65 or time.monotonic()-begin>60:
                                kill_owned()
                                stdout,stderr,rc = future.result(timeout=10)
                                break
                except BaseException:
                    kill_owned()
                    raise
            (out/(engine+'.stdout')).write_text(stdout)
            (out/(engine+'.stderr')).write_text(stderr)
            guard_log = p.device.shell('cat '+guard,timeout=5)[0]
            record = dict(engine=engine,exit_code=rc,guard_log=guard_log,temperatures=samples,
                          peak_sampled_c=max(max(t.values()) for t in samples),
                          command=command,relative_l2_limit=.01)
            if rc==0 and not guard_log.startswith('STOP'):
                names = sweep.shell(p,f'ls {folder}/check_{engine}/Result_0/*.raw').split()
                if len(names)!=1:
                    raise RuntimeError(f'Unexpected outputs: {names}')
                path = out/(engine+'_output.raw')
                subprocess.run(['adb','pull',names[0],str(path)],check=True,capture_output=True)
                actual = np.fromfile(path,dtype=np.float32)
                valid = actual.shape==reference.shape and bool(np.isfinite(actual).all())
                if valid:
                    diff = actual.astype(np.float64)-reference.astype(np.float64)
                    record.update(relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(reference.astype(np.float64)),1e-30)),
                                  max_abs_error=float(np.abs(diff).max()),rmse=float(np.sqrt(np.mean(diff*diff))),
                                  output_elements=actual.size)
                    record['passed'] = record['relative_l2']<=.01
                else:
                    record.update(passed=False,reason='Output shape or finite-value check failed')
            else:
                record.update(passed=False,reason='Backend or thermal failure')
            results.append(record)
            (out/'backend_checks.json').write_text(json.dumps(results,indent=2))
            print(json.dumps({k:v for k,v in record.items() if k!='temperatures'},indent=2),flush=True)
            time.sleep(5)
    finally:
        for path,v in originals.items():
            sweep.shell(p,'su 0 sh -c '+shlex.quote('echo '+v+' > '+path))
        restored = {path:sweep.shell(p,'cat '+path).strip() for path in policies}
        report = dict(all_three_passed=len(results)==3 and all(r['passed'] for r in results),
                      engines=[{k:r[k] for k in ('engine','passed','relative_l2','max_abs_error') if k in r} for r in results],
                      clock_limits_restored=restored==originals,original_clock_limits=originals,
                      correctness_scope='One deterministic synthetic image, 1% relative L2 tolerance. This checks backend numerical agreement, not image restoration quality or performance.')
        (out/'compatibility_summary.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
    if not report['all_three_passed']:
        raise SystemExit('At least one backend failed verification')


if __name__=='__main__':
    main()
