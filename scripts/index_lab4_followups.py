"""Index accepted cohorts, censoring and conditional mean-based frontiers."""
import csv,json,re,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab4_confirmation'
def read(p):return [json.loads(s) for s in p.read_text().splitlines(keepends=True) if s.endswith('\n') and s.strip()] if p.exists() else []
def key(c):return json.dumps(c,sort_keys=True)
def peak(r):
    values=[]
    for s in r['temperatures']:values.extend(v for v in s.get('sensors',s).values() if isinstance(v,(int,float)))
    m=re.search(r'max_millic=(-?\d+)',r.get('guard_log',''))
    if m and int(m.group(1))>-40000:values.append(int(m.group(1))/1000)
    return max(values)
def main():
    events=[];counts={};confirmed=[];attempts=valid=0
    for cohort in (OUT,OUT/'thermal_alternatives'):
        for workload in ('llm','super_resolution'):
            rr=read(cohort/workload/'raw.jsonl');groups={}
            for r in rr:groups.setdefault(key(r['config']),[]).append(r)
            for c,rows in groups.items():
                ok=[r for r in rows if r['ok']]
                if len(ok)==7 and all(r['ok'] for r in rows):
                    config=json.loads(c);fields=('latency_s','decode_tokens_s','prefill_tokens_s') if workload=='llm' else ('warm_latency_s','cold_images_s')
                    confirmed.append(dict(workload=workload,cohort='adaptive' if cohort!=OUT else 'initial',config=config,new_independent_processes=7,pooled_descriptive_processes=10,**{m:statistics.mean(r['metrics'][m] for r in ok) for m in fields}))
    locations=[((c/w).relative_to(OUT).as_posix(),c/w/'raw.jsonl') for c in (OUT,OUT/'thermal_alternatives') for w in ('llm','super_resolution')]
    locations +=[(p,OUT/'supplemental'/p/'raw.jsonl') for p in ('sr_reuse','natural_sr','llm_reuse','real_text')]
    setup_errors=0
    for name,path in locations:
        rr=read(path);attempts+=len(rr);valid+=sum(r['ok'] for r in rr)
        counts[name]=dict(attempts=len(rr),valid=sum(r['ok'] for r in rr),thermal_stops=sum(r['thermal_stop'] for r in rr))
        for r in rr:
            if r['thermal_stop']:events.append(dict(phase=name,config=key(r['config']),rep=r['rep'],observed_peak_c=peak(r),guard_log=r['guard_log'].strip()))
            elif not r['ok']:setup_errors+=1
    with (OUT/'thermal_events.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
    frontiers={}
    for prompt,generated in [(512,64),(64,512)]:
        candidates=[r for r in confirmed if r['workload']=='llm' and r['config']['prompt']==prompt]
        def dominates(a,b):return a['latency_s']<=b['latency_s'] and a['decode_tokens_s']>=b['decode_tokens_s'] and (a['latency_s']<b['latency_s'] or a['decode_tokens_s']>b['decode_tokens_s'])
        frontiers[f'p{prompt}_g{generated}']=[b for b in candidates if not any(dominates(a,b) for a in candidates)]
    rank=dict(confirmed_settings=confirmed,llm_mean_based_frontiers=frontiers,
              eligibility='Seven new successful independent processes and no observed stop for the setting. Frontier is descriptive, limited to the confirmed shortlist.',
              comparison_limit='Adaptive alternatives were measured in a later phase; they are not paired contemporaneous controls for the first-phase baselines.',
              continued_use='All four tested three-request sequences stopped at the policy threshold; no sustained winner is established. CPU-only continued-use sequences were not tested.',
              energy='Unavailable; no energy frontier or three-metric average winner is inferred',
              cpu_labels='SR cpu1/cpu4/cpu8 count QNN worker processes, not confined CPU cores')
    (OUT/'feasible_rankings.json').write_text(json.dumps(rank,indent=2))
    result=dict(finished=(OUT/'ALL_FOLLOWUPS_FINISHED').exists(),recorded_case_attempts=attempts,successful_measured_or_diagnostic_cases=valid,
                thermal_stop_cases=len(events),excluded_setup_errors=setup_errors,fully_confirmed_settings=len(confirmed),
                new_processes_per_fully_confirmed_setting=7,pooled_descriptive_processes_per_confirmed_setting=10,
                extra_affinity_diagnostics=2,initial_observer_probe_excluded=True,observed_max_c=max(e['observed_peak_c'] for e in events),counts=counts)
    (OUT/'completion.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
