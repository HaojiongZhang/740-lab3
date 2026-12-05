"""Sequence follow-ups after the active confirmation process restores clocks."""
import json,os,signal,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab4_confirmation'
child=None
def stop(signum,frame):
    if child and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
    raise SystemExit(130)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
def run(args,log):
    global child
    print('START',args,flush=True)
    with (OUT/log).open('a') as f:
        child=subprocess.Popen([sys.executable,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        rc=child.wait()
    print('FINISHED',args,'rc',rc,flush=True)
    if rc:raise SystemExit(rc)
while True:
    if (OUT/'STOP').exists():raise SystemExit('STOP requested')
    restored=OUT/'clock_restore.json'
    if (OUT/'CONFIRMATION_FINISHED').exists() and restored.exists() and json.loads(restored.read_text())['verified']:break
    time.sleep(5)
if not (OUT/'thermal_alternatives/CONFIRMATION_FINISHED').exists():
    run(['scripts/confirm_lab4.py','--thermal-alternatives'],'thermal_alternatives.log')
for phase in ('sr-reuse','natural-sr','llm-reuse','real-text'):
    if not (OUT/'supplemental'/(phase+'_FINISHED')).exists():
        run(['scripts/supplement_lab4.py','--phase',phase],phase+'.log')
(OUT/'ALL_FOLLOWUPS_FINISHED').write_text('All scheduled phases completed; inspect valid counts and thermal exclusions.\n')
