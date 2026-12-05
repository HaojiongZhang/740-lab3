"""Summarize new confirmation separately from selected exploratory measurements."""
import argparse,csv,json,statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab4_confirmation'
def read(p):return [json.loads(s) for s in p.read_text().splitlines(keepends=True) if s.endswith('\n') and s.strip()] if p.exists() else []
def key(c):return json.dumps(c,sort_keys=True)
def interval(v,rng):
    if len(v)<3:return (None,None)
    means=np.mean(rng.choice(v,(10000,len(v)),replace=True),axis=1)
    return tuple(float(x) for x in np.percentile(means,[2.5,97.5]))
def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=OUT);OUT=ap.parse_args().output
    chosen=json.loads((OUT/'selection.json').read_text())
    rng=np.random.default_rng(742);rows=[];groups={};valid=0;failed=0;blocked=0;remaining=0
    for j in chosen:
        w,c=j['workload'],j['config']
        attempts=[r for r in read(OUT/w/'raw.jsonl') if key(r['config'])==key(c)]
        new=[r for r in attempts if r['ok']];failed+=sum(not r['ok'] for r in attempts);valid+=len(new)
        if any(not r['ok'] for r in attempts):blocked+=1
        else:remaining+=max(0,7-len(new))
        old=[r for r in read(ROOT/j['source']/'raw.jsonl') if r['ok'] and not r['validation'] and key(r['config'])==key(c)]
        groups[(w,key(c))]=new
        fields=('latency_s','prefill_tokens_s','decode_tokens_s','first_decode_completion_s','p95_itl_ms') if w=='llm' else ('warm_latency_s','cold_images_s','batch_wall_s','warm_graph_work_s')
        for name,rr in [('confirmation',new),('exploration',old),('pooled_descriptive',old+new)]:
            if not rr:continue
            for metric in fields:
                vals=[r['metrics'][metric] for r in rr];mean=statistics.mean(vals);sd=statistics.stdev(vals) if len(vals)>1 else None
                lo,hi=interval(vals,rng) if name=='confirmation' else (None,None)
                rows.append(dict(workload=w,config=key(c),cohort=name,metric=metric,n=len(vals),mean=mean,sample_sd=sd,cov_pct=100*sd/mean if sd is not None else None,bootstrap95_low=lo,bootstrap95_high=hi))
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    contrasts=[]
    def contrast(label,w,ca,cb,metric):
        aa={r['rep']:r for r in groups.get((w,key(ca)),[])};bb={r['rep']:r for r in groups.get((w,key(cb)),[])}
        reps=sorted(aa.keys()&bb.keys())
        if not reps:return
        a=np.array([aa[r]['metrics'][metric] for r in reps]);b=np.array([bb[r]['metrics'][metric] for r in reps])
        low=high=None
        if len(reps)>=3:
            ids=rng.integers(0,len(reps),(10000,len(reps)));ratios=np.mean(b[ids],axis=1)/np.mean(a[ids],axis=1)
            low,high=[float(x) for x in np.percentile(ratios,[2.5,97.5])]
        contrasts.append(dict(comparison=label,metric=metric,paired_n=len(reps),ratio_of_means=float(b.mean()/a.mean()),bootstrap95_low=low,bootstrap95_high=high))
    for p,n in [(512,64),(64,512)]:
        jobs=[j for j in chosen if j['workload']=='llm' and j['config']['prompt']==p and 'cache_k' in j['config']]
        if len(jobs)!=2:continue
        a,b=sorted(jobs,key=lambda j:j['config']['ubatch'],reverse=True)
        aa={r['rep']:r for r in groups[('llm',key(a['config']))]};bb={r['rep']:r for r in groups[('llm',key(b['config']))]}
        reps=sorted(aa.keys()&bb.keys())
        if reps:
            ratios=[bb[r]['metrics']['latency_s']/aa[r]['metrics']['latency_s'] for r in reps]
            lo,hi=interval(ratios,rng)
            contrasts.append(dict(prompt=p,generated=n,comparison='smaller/larger microbatch request latency; paired by randomized round',paired_n=len(reps),mean_ratio=statistics.mean(ratios),bootstrap95_low=lo,bootstrap95_high=hi))
    if OUT.name!='thermal_alternatives':
        sr=lambda v,m:dict(mode='tiles',variant=v,mapping=m)
        contrast('Whole-image CPU/NPU service span','super_resolution',sr('t128_h0','npu'),sr('t128_h0','cpu1'),'warm_latency_s')
        contrast('Whole-image CPU/NPU cold throughput','super_resolution',sr('t128_h0','npu'),sr('t128_h0','cpu1'),'cold_images_s')
        contrast('64/8 mixed/NPU service span','super_resolution',sr('t64_h8','npu'),sr('t64_h8','gpu+npu'),'warm_latency_s')
        contrast('64/8 mixed/NPU cold throughput','super_resolution',sr('t64_h8','npu'),sr('t64_h8','gpu+npu'),'cold_images_s')
        safe=next((j['config'] for j in chosen if j['workload']=='llm' and j['config']['engine']=='npu' and j['config']['ubatch']==128),None)
        gpu=next((j['config'] for j in chosen if j['workload']=='llm' and j['config']['engine']=='gpu' and j['config']['prompt']==512),None)
        if safe and gpu:contrast('Prompt-heavy GPU/NPU128 request latency','llm',safe,gpu,'latency_s')
    (OUT/'contrasts.json').write_text(json.dumps(contrasts,indent=2))
    result=dict(valid_confirmation_runs=valid,planned=len(chosen)*7,failed_or_stopped_attempts=failed,thermally_or_backend_blocked_settings=blocked,remaining_eligible_runs=remaining,complete_settings=sum(len(v)==7 for v in groups.values()),
                inference='Seven new independent processes per setting are the confirmation cohort. Prior selected data are pooled only descriptively. Bootstrap intervals are percentile intervals over process-level samples, not token-level samples.')
    (OUT/'analysis_status.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
