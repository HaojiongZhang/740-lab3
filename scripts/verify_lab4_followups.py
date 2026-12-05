"""Recompute timing and check provenance of the new Lab 4 measurement packet."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab4_confirmation'
def read(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.exists() else []
def close(a,b):assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10),(a,b)
def check_sr(r,images):
    timer=r['timer'];pieces=[]
    for p in r['profiles']:
        assert p['clock_alignment_verified'] and len(p['executions'])==images*p['executions_per_image']
        for e in p['executions']:
            assert timer['start_ns']-2000000<=e['start_ns']<e['end_ns']<=timer['end_ns']+2000000
    spans=[];starts=[];ends=[];work=0
    for i in range(1,images):
        pieces=[e for p in r['profiles'] for e in p['executions'][i*p['executions_per_image']:(i+1)*p['executions_per_image']]]
        starts.append(min(e['start_ns'] for e in pieces));ends.append(max(e['end_ns'] for e in pieces))
        spans.append((ends[-1]-starts[-1])/1e9);work+=sum(e['duration_ns'] for e in pieces)/1e9/(images-1)
    close(sum(spans)/len(spans),r['metrics']['warm_latency_s']);close(work,r['metrics']['warm_graph_work_s'])
    close(images/r['metrics']['batch_wall_s'],r['metrics']['cold_images_s'])
    assert r['backend_check']['relative_l2']<=.01 and r['backend_check']['psnr_db']>=40
def check_llm(r):
    c=r['config'];row=r['rows'][0];t=r['trace'];ends=t['token_end_ns']
    assert len(r['rows'])==1 and len(ends)==c['generated'] and int(row['flash_attn'])==1
    assert all(b>a for a,b in zip(ends,ends[1:]))
    assert t['start_ns']<=t['prefill_end_ns']<=t['decode_start_ns']<=ends[0]
    close(float(row['avg_ns'])/1e9,r['metrics']['latency_s'])
    close(c['prompt']/((t['prefill_end_ns']-t['start_ns'])/1e9),r['metrics']['prefill_tokens_s'])
    close(c['generated']/((ends[-1]-t['decode_start_ns'])/1e9),r['metrics']['decode_tokens_s'])
    assert abs((ends[-1]-t['start_ns'])/1e9/r['metrics']['latency_s']-1)<.02

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    counts={};stops=[]
    for cohort in (OUT,OUT/'thermal_alternatives'):
        if not (cohort/'selection.json').exists():continue
        for j in json.loads((cohort/'selection.json').read_text()):
            source=ROOT/j['source']/'raw.jsonl'
            raw=source.read_bytes()
            assert j['source_sha256'] in (hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()),'Exploratory source changed beyond newline encoding'
        for w in ('llm','super_resolution'):
            rows=read(cohort/w/'raw.jsonl');counts[(cohort/w).relative_to(OUT).as_posix()]=dict(attempts=len(rows),valid=sum(r['ok'] for r in rows))
            accepted=set()
            for r in rows:
                samples=r['temperatures'];initial=samples[0]['sensors'] if w=='llm' else samples[0]
                assert max(initial.values())<=38
                if r['thermal_stop']:stops.append(dict(cohort=cohort.relative_to(OUT).as_posix(),config=r['config'],guard=r['guard_log']))
                if not r['ok']:continue
                assert not r['thermal_stop'];identity=(json.dumps(r['config'],sort_keys=True),r['rep']);assert identity not in accepted;accepted.add(identity)
                check_llm(r) if w=='llm' else check_sr(r,4)
    supplemental=OUT/'supplemental'
    partial_completed_requests=0
    for phase in ('sr_reuse','natural_sr','llm_reuse','real_text'):
        rows=read(supplemental/phase/'raw.jsonl');counts[phase]=dict(attempts=len(rows),valid=sum(r['ok'] for r in rows))
        for r in rows:
            assert max(r['temperatures'][0].values())<=38
            if r['thermal_stop']:stops.append(dict(cohort=phase,config=r['config'],guard=r['guard_log']))
            if phase=='llm_reuse':
                for t in r['trials']:
                    ends=t['token_end_ns'];assert len(ends)==r['config']['generated']
                    assert t['start_ns']<=t['prefill_end_ns']<=t['decode_start_ns']<=ends[0]
                    assert all(b>a for a,b in zip(ends,ends[1:]))
                    if not r['ok']:partial_completed_requests+=1
            if not r['ok']:continue
            assert not r['thermal_stop']
            if phase in ('sr_reuse','natural_sr'):check_sr(r,r['config'].get('images_per_batch',2))
            if phase=='llm_reuse':
                assert len(r['trials'])==3
                values=[]
                for t in r['trials']:
                    ends=t['token_end_ns'];assert len(ends)==r['config']['generated']
                    assert r['timer']['start_ns']<=t['start_ns']<ends[-1]<=r['timer']['end_ns']
                    values.append((ends[-1]-t['start_ns'])/1e9)
                assert abs(np.mean(values)/(float(r['native_rows'][0]['avg_ns'])/1e9)-1)<.02
            if phase=='real_text':
                p=supplemental/'real_text'/(r['prompt_name']+'_'+r['backend_name'])/'first_token_logits.npz'
                a=np.load(p)['logits'];assert a.size==r['vocabulary_size'] and np.isfinite(a).all()
    restores=[]
    for p in [OUT/'clock_restore.json',OUT/'thermal_alternatives/clock_restore.json',supplemental/'clock_restore.json',supplemental/'affinity/clock_restore.json']:
        if p.exists():
            r=json.loads(p.read_text());assert r['verified'] and r['original']==r['restored'];restores.append(p.relative_to(OUT).as_posix())
    finished=(OUT/'ALL_FOLLOWUPS_FINISHED').exists()
    if not args.partial:assert finished,'Scheduled follow-ups are not yet finished'
    affinity=None
    if (supplemental/'affinity/summary.json').exists():
        affinity=json.loads((supplemental/'affinity/summary.json').read_text())
        assert affinity['expanded_active_helpers']>0 and not affinity['performance_data_included']
    result=dict(passed=True,finished=finished,counts=counts,thermal_stops=stops,clock_restore_records=restores,
                provenance_verified=True,independent_timing_recomputation=True,completed_requests_in_censored_sequences=partial_completed_requests,
                affinity_correction_verified=affinity is not None,
                scope='Valid records and numerical diagnostics are verified. Thermal exclusions remain censored observations. This does not certify language-model quality or measure energy.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(passed=True,finished=finished,counts=counts,thermal_stop_count=len(stops))))
if __name__=='__main__':main()
