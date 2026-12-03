"""Check the collected records independently of the sweep controller."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=Path('results/lab4_llm_short'))
    root = ap.parse_args().output
    key = lambda c:json.dumps(c,sort_keys=True)
    targets = {key(c) for c in json.loads((root/'matrix.json').read_text())}
    accepted = {}
    thermal = set()
    errors = []
    excluded = 0
    for line in (root/'raw.jsonl').open():
        if not line.endswith('\n'):
            continue
        r = json.loads(line)
        c = r['config']
        k = key(c)
        if k not in targets or r.get('validation'):
            continue
        if r['thermal_stop']:
            thermal.add(k)
        if not r['ok']:
            excluded += 1
            continue
        tag = f'{c} rep={r["rep"]}'
        def check(condition,message):
            if not condition:
                errors.append(tag+': '+message)
        check(len(r['rows'])==1,'one native CSV row required')
        native = r['rows'][0]
        expected = dict(n_prompt=c['prompt'],n_gen=c['generated'],n_threads=c['threads'],
                        n_gpu_layers=c['ngl'],n_batch=c['batch'],n_ubatch=c['ubatch'],flash_attn=1,cpu_strict=1)
        for field,v in expected.items():
            check(int(native[field])==v,field+' mismatch')
        check(native['type_k']==c.get('cache_k','f16') and native['type_v']==c.get('cache_v','f16'),'KV type mismatch')
        check(native['cpu_mask']==('80' if c['threads']==1 else 'ff'),'CPU mask mismatch')
        check(native['build_commit']=='8642541b2','build mismatch')
        check(int(native['model_n_params'])==1235814432,'model parameter count mismatch')
        check(native['devices']=={'cpu':'none','gpu':'GPUOpenCL','npu':'HTP0','gpu+npu':'GPUOpenCL/HTP0'}[c['engine']],'device mismatch')
        t = r['trace']
        ends = t['token_end_ns']
        check(len(ends)==c['generated'],'decode completion count mismatch')
        check(all(b>a for a,b in zip(ends,ends[1:])),'nonmonotonic completions')
        check(t['start_ns']<=t['prefill_end_ns']<=t['decode_start_ns']<=ends[0],'phase order mismatch')
        m = r['metrics']
        check(abs(m['trace_latency_s']/m['latency_s']-1)<=.02,'native/trace disagreement')
        check(math.isclose(m['prefill_tokens_s'],c['prompt']/m['prefill_s'],rel_tol=1e-10),'prefill rate mismatch')
        check(math.isclose(m['decode_tokens_s'],c['generated']/m['decode_s'],rel_tol=1e-10),'decode rate mismatch')
        check(max(r['temperatures'][0]['sensors'].values())<=38,'warm dispatch')
        check(r['thermal_limit_c']==65,'stop policy mismatch')
        accepted[(k,r['rep'])] = r
    energy = {}
    for line in ((root/'energy.jsonl').open() if (root/'energy.jsonl').exists() else []):
        if line.endswith('\n'):
            r = json.loads(line)
            energy[(key(r['config']),r['rep'])] = r
    for run,e in energy.items():
        if run not in accepted or not e.get('available'):
            continue
        if 'npu' in e['config']['engine']:
            errors.append('Unsupported NPU energy was supplied')
        if not math.isclose(e['energy_j'],e['power_w']*accepted[run]['metrics']['latency_s'],rel_tol=1e-10):
            errors.append('Energy/latency product mismatch')
    summaries = list(csv.DictReader((root/'summary.csv').open(newline='')))
    for row in summaries:
        config = next(json.loads(k) for k in targets if all(str(json.loads(k)[field] if json.loads(k)[field] is not None else '')==row[field] for field in json.loads(k)))
        runs = [r for (k,rep),r in accepted.items() if k==key(config)]
        if int(row['repetitions'])!=len(runs):
            errors.append('Repetition count mismatch')
        for metric in ('latency_s','prefill_tokens_s','decode_tokens_s'):
            if not math.isclose(float(row[metric+'_mean']),statistics.mean(r['metrics'][metric] for r in runs),rel_tol=1e-10):
                errors.append(metric+' summary mean mismatch')
    completed = sum(int(r['repetitions'])==3 for r in summaries)
    report = dict(passed=not errors,errors=errors,planned_configurations=len(targets),
                  accepted_runs=len(accepted),fully_repeated_configurations=completed,
                  thermally_limited_configurations=len(thermal),excluded_attempts=excluded,
                  sweep_finished=(root/'SWEEP_FINISHED').exists(),
                  scope='Recorded configuration fields, phase timing, summary means and estimated energy arithmetic; not language-model accuracy.')
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    raise SystemExit(bool(errors))


if __name__=='__main__':
    main()
