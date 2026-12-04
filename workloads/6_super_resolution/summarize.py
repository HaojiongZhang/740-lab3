"""Summarize independent process repetitions and validate retained SR records."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/lab4_super_resolution'


def main():
    records=[]
    if (OUT/'raw.jsonl').exists():
        for line in (OUT/'raw.jsonl').open():
            if line.endswith('\n') and line.strip():
                r=json.loads(line)
                if not r['validation']:records.append(r)
    matrix=json.loads((OUT/'matrix.json').read_text())
    identity=lambda c:json.dumps(c,sort_keys=True)
    accepted={}
    errors=[]
    for r in records:
        if not r['ok']:continue
        key=(identity(r['config']),r['rep'])
        if key in accepted:errors.append('Duplicate accepted repetition')
        accepted[key]=r
        if not (r['backend_check']['relative_l2']<=.01 and r['backend_check']['psnr_db']>=40):errors.append('Incorrect retained output')
        if max(r['temperatures'][0].values())>38:errors.append('Warm dispatch')
        if r['thermal_stop'] or any(r['timer']['exit_codes']):errors.append('Failed retained process')
        timer=r['timer'];profiles=r['profiles']
        for pr in profiles:
            if not pr['clock_alignment_verified']:errors.append('Clock alignment not verified')
            if len(pr['executions'])!=pr['executions_per_image']*4:errors.append('Execution count mismatch')
            if not all(timer['start_ns']-2000000<=s['start_ns']<s['end_ns']<=timer['end_ns']+2000000 for s in pr['executions']):errors.append('Execution span outside batch clock')
        if not math.isclose(r['metrics']['cold_images_s'],4/r['metrics']['batch_wall_s'],rel_tol=1e-10):errors.append('Cold throughput arithmetic mismatch')
    groups=defaultdict(list)
    for (key,rep),r in accepted.items():groups[key].append(r)
    summaries=[]
    metrics=('batch_wall_s','cold_images_s','warm_latency_s','warm_images_s','warm_graph_work_s')
    for key,runs in groups.items():
        row=json.loads(key);row['repetitions']=len(runs)
        for field in metrics:
            values=[r['metrics'][field] for r in runs]
            mean=statistics.mean(values);sd=statistics.stdev(values) if len(values)>1 else None
            row.update({field+'_mean':mean,field+'_sd':sd,field+'_cov_pct':100*sd/mean if sd is not None else None})
        row['min_psnr_vs_whole_db']=min(r['fidelity_to_whole']['psnr_db'] for r in runs)
        row['max_backend_relative_l2']=max(r['backend_check']['relative_l2'] for r in runs)
        row['quality_budget_met']=all(r['quality_budget_met'] for r in runs)
        row['peak_c']=max(r['peak_c'] for r in runs)
        summaries.append(row)
    summaries.sort(key=lambda r:(r['mode'],r['variant'],r['mapping']))
    if summaries:
        with (OUT/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    stages=[]
    for r in accepted.values():
        for i,pr in enumerate(r['profiles']):
            count=pr['executions_per_image']
            native=sum(s['duration_ns'] for s in pr['executions'][count:])/3/1e9
            stages.append(dict(mode=r['config']['mode'],variant=r['config']['variant'],mapping=r['config']['mapping'],rep=r['rep'],worker=i,
                               engine=r['assignments'][i]['engine'],stage=r['assignments'][i].get('stage','whole/tile'),
                               native_graph_per_image_s=native,**{k.lower().replace(' ','_')+'_s':pr['setup_s'].get(k,0) for k in ('INIT','COMPOSE GRAPHS','FINALIZE','DE-INIT')}))
    if stages:
        with (OUT/'stage_times.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(stages[0]));w.writeheader();w.writerows(stages)
    eligible=[r for r in summaries if r['repetitions']==3 and r['quality_budget_met']]
    ranking=dict(quality_constraint='At least 40 dB PSNR against full-image ONNX output; numerical checks required',
                 image_service_span_ranking=sorted(eligible,key=lambda r:r['warm_latency_s_mean']),
                 cold_batch_throughput_ranking=sorted(eligible,key=lambda r:r['cold_images_s_mean'],reverse=True),
                 interpretation='Image service spans derive from actual QNN execution timestamps. Split spans include inter-stage file handoff and late tail-process setup; they are not isolated kernel times.')
    ranking['latency_cold_throughput_pareto_frontier']=[r for r in eligible if not any(
        a['warm_latency_s_mean']<=r['warm_latency_s_mean'] and a['cold_images_s_mean']>=r['cold_images_s_mean']
        and (a['warm_latency_s_mean']<r['warm_latency_s_mean'] or a['cold_images_s_mean']>r['cold_images_s_mean']) for a in eligible)]
    ranking['energy_ranking']='Unavailable: no verified full-board energy measurement'
    (OUT/'ranking.json').write_text(json.dumps(ranking,indent=2))
    done=len(accepted)
    stopped={identity(r['config']) for r in records if not r['ok']}
    complete=sum(r['repetitions']==3 for r in summaries)
    remaining=sum(max(0,3-len(groups[identity(c)])) for c in matrix if identity(c) not in stopped)
    elapsed=records[-1]['timestamp']-records[0]['timestamp'] if len(records)>1 else 0
    per_case=elapsed/(len(records)-1) if len(records)>1 else 20
    progress=dict(planned_settings=len(matrix),planned_runs=len(matrix)*3,valid_runs=done,attempts=len(records),
                  fully_repeated_settings=complete,failed_or_stopped_settings=len(stopped),remaining_runs=remaining,
                  estimated_remaining_minutes=remaining*per_case/60,finished=(OUT/'SWEEP_FINISHED').exists())
    (OUT/'progress.json').write_text(json.dumps(progress,indent=2))
    (OUT/'audit.json').write_text(json.dumps(dict(passed=not errors,errors=errors,**progress),indent=2))
    print(json.dumps(progress),flush=True)
    if errors:raise SystemExit('; '.join(errors))


if __name__=='__main__':main()
