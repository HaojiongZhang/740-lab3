"""Focused, separate-session confirmation of prespecified Lab 4 finalists."""
import hashlib,importlib.util,json,random,shlex,signal,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from profiler import Profiler
from scripts import sweep_lab4_llm as llm
SR=ROOT/'workloads/6_super_resolution'
sys.path.insert(0,str(SR))
spec=importlib.util.spec_from_file_location('sr_confirmation_runtime',SR/'sweep.py')
sr=importlib.util.module_from_spec(spec);spec.loader.exec_module(sr)
OUT=ROOT/'results/lab4_confirmation'

def key(c):return json.dumps(c,sort_keys=True)
def read(path):return [json.loads(s) for s in path.read_text().splitlines(keepends=True) if s.endswith('\n') and s.strip()] if path.exists() else []
def selections():
    fine=llm.fine_settings()
    selected=[dict(workload='llm',config=c,source='results/lab4_llm_fine') for c in fine if c['threads']==4 and c['cache_k']=='f16']
    for p,n,t in ((512,64,8),(64,512,4)):
        for e in ('cpu','gpu'):
            selected.append(dict(workload='llm',config=llm.configuration(e,t,0 if e=='cpu' else 4,p,n),source='results/lab4_llm_short'))
    for v,m in [('t128_h0','cpu1'),('t128_h0','gpu'),('t128_h0','npu'),('t64_h8','npu'),('t64_h8','gpu+npu')]:
        selected.append(dict(workload='super_resolution',config=dict(mode='tiles',variant=v,mapping=m),source='results/lab4_super_resolution'))
    assert len(selected)==13
    return selected

def thermal_alternatives():
    c=next(c for c in llm.fine_settings() if c['engine']=='gpu+npu' and c['threads']==1 and c['ubatch']==64 and c['cache_k']=='f16')
    return [dict(workload='llm',config=c,source='results/lab4_llm_fine'),
            dict(workload='llm',config=llm.configuration('npu',4,4,64,512),source='results/lab4_llm_short')]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    llm.OUT=OUT/'llm';sr.OUT=OUT/'super_resolution'
    for path in (llm.OUT,sr.OUT):path.mkdir(exist_ok=True)
    jobs=selections()
    planned=len(jobs)*7
    provenance=[]
    for j in jobs:
        source=ROOT/j['source']/'raw.jsonl'
        prior=[r for r in read(source) if r['ok'] and not r['validation'] and key(r['config'])==key(j['config'])]
        assert len(prior)==3,(j,len(prior))
        provenance.append(dict(**j,prior_reps=[r['rep'] for r in prior],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    (OUT/'selection.json').write_text(json.dumps(provenance,indent=2))
    adaptive=OUT.name=='thermal_alternatives'
    protocol=dict(client_date='2026-12-05' if adaptive else '2026-12-04',purpose='Confirm lower-thread and partial-offload alternatives after observed thermal stops' if adaptive else 'Confirm selected configurations in a separate session; retain old exploration separately',
                  settings=len(jobs),new_independent_runs=planned,new_repetition_ids=list(range(4,11)),shuffle_seed=741,
                  cooling_start_c=38,stop_c=65,cpu_ceiling_khz=2112000,
                  analysis='New seven-run cohort is the confirmation evidence; pooled ten-run estimates are descriptive and labeled',
                  energy='Unmeasured: no verified external supply telemetry',
                  hypotheses=['Prior LLM finalists preserve their ranking beyond the selection session',
                              'Whole-image NPU minimizes SR graph service while CPU wins four-image cold throughput',
                              '64/8 GPU+NPU trades higher service span for higher cold throughput than NPU alone'])
    if adaptive:
        protocol['selection_note']='Adaptive follow-up selected after three original finalists stopped at65C. Alternatives were already successful in the old exploration; their new seven-run cohort is retained separately.'
        protocol['hypotheses']=['One-thread mixed offload may retain a decode advantage with more thermal headroom than four-thread mixed offload',
                                'Partial NPU offload may outperform the GPU-offload baseline while remaining within the fixed temperature limit']
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    assets=json.loads((ROOT/'results/lab4_super_resolution/assets.json').read_text())
    (sr.OUT/'assets.json').write_text(json.dumps(assets,indent=2))
    p=Profiler()
    assert not llm.shell(p,'pidof llama-bench llama-cli qnn-net-run || true').strip(),'Another experiment is active'
    policies=[f'/sys/devices/system/cpu/cpufreq/policy{i}/scaling_max_freq' for i in (0,6)]
    original={s:llm.shell(p,'cat '+s).strip() for s in policies}
    (OUT/'clock_backup.json').write_text(json.dumps(original,indent=2))
    def stop(sig=None,frame=None):
        sr.stop_owned(p);llm.force_stop(p)
        if sig:raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    begun=time.time();blocked=set()
    prior={w:read(OUT/w/'raw.jsonl') for w in ('llm','super_resolution')}
    done={(w,key(r['config']),r['rep']) for w,rr in prior.items() for r in rr if r['ok']}
    blocked={(w,key(r['config'])) for w,rr in prior.items() for r in rr if not r['ok']}
    try:
        for s in policies:llm.shell(p,'su 0 sh -c '+shlex.quote('echo 2112000 > '+s))
        rng=random.Random(741)
        for rep in range(4,11):
            order=jobs[:];rng.shuffle(order)
            for j in order:
                w,c=j['workload'],j['config']
                if (w,key(c),rep) in done or (w,key(c)) in blocked:continue
                if (OUT/'STOP').exists():raise KeyboardInterrupt
                r=llm.measure(p,c,rep) if w=='llm' else sr.measure(p,c,rep,assets)
                if r['ok']:done.add((w,key(c),rep))
                else:blocked.add((w,key(c)))
                progress=dict(valid_new_runs=len(done),planned_new_runs=planned,blocked_settings=len(blocked),elapsed_minutes=(time.time()-begun)/60)
                (OUT/'progress.json').write_text(json.dumps(progress,indent=2));print('PROGRESS '+json.dumps(progress),flush=True)
        (OUT/'CONFIRMATION_FINISHED').write_text(json.dumps(dict(valid=len(done),blocked=len(blocked))))
    finally:
        stop()
        for s,v in original.items():llm.shell(p,'su 0 sh -c '+shlex.quote('echo '+v+' > '+s))
        restored={s:llm.shell(p,'cat '+s).strip() for s in policies}
        (OUT/'clock_restore.json').write_text(json.dumps(dict(original=original,restored=restored,verified=restored==original),indent=2))

if __name__=='__main__':
    if '--thermal-alternatives' in sys.argv:
        OUT=OUT/'thermal_alternatives';selections=thermal_alternatives
    main()
