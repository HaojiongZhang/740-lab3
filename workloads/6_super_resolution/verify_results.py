"""Independently recompute metrics and summary arithmetic without running hardware."""
import csv,json,math,statistics
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/lab4_super_resolution'
def main():
    records=[json.loads(s) for s in (OUT/'raw.jsonl').read_text().splitlines()]
    rr=[r for r in records if not r['validation']]
    assert len(rr)==99 and all(r['ok'] and not r['thermal_stop'] for r in rr)
    counts=Counter(json.dumps(r['config'],sort_keys=True) for r in rr)
    assert len(counts)==33 and set(counts.values())=={3}
    assert len({(json.dumps(r['config'],sort_keys=True),r['rep']) for r in rr})==99
    for r in rr:
        assert max(r['temperatures'][0].values())<=38 and r['peak_c']<65
        assert r['backend_check']['relative_l2']<=.01 and r['backend_check']['psnr_db']>=40
        spans=[];starts=[];ends=[];work=0
        for i in (1,2,3):
            pieces=[]
            for p in r['profiles']:
                n=p['executions_per_image'];group=p['executions'][i*n:(i+1)*n]
                assert len(p['executions'])==4*n and p['clock_alignment_verified']
                pieces.extend(group)
            spans.append((max(p['end_ns'] for p in pieces)-min(p['start_ns'] for p in pieces))/1e9)
            starts.append(min(p['start_ns'] for p in pieces));ends.append(max(p['end_ns'] for p in pieces))
            work+=sum(p['duration_ns'] for p in pieces)/1e9/3
        assert math.isclose(statistics.mean(spans),r['metrics']['warm_latency_s'],rel_tol=1e-10)
        assert math.isclose(work,r['metrics']['warm_graph_work_s'],rel_tol=1e-10)
        assert math.isclose(3e9/(max(ends)-min(starts)),r['metrics']['warm_images_s'],rel_tol=1e-10)
        wall=r['timer']['batch_wall_ns']/1e9
        assert math.isclose(wall,r['metrics']['batch_wall_s'],rel_tol=1e-10)
        assert math.isclose(4/wall,r['metrics']['cold_images_s'],rel_tol=1e-10)
    rows=list(csv.DictReader((OUT/'summary.csv').open()))
    for row in rows:
        group=[r for r in rr if all(r['config'][k]==row[k] for k in ('mapping','mode','variant'))]
        for k in ('batch_wall_s','cold_images_s','warm_latency_s','warm_images_s','warm_graph_work_s'):
            values=[r['metrics'][k] for r in group]
            assert math.isclose(statistics.mean(values),float(row[k+'_mean']),rel_tol=1e-10)
            assert math.isclose(statistics.stdev(values),float(row[k+'_sd']),rel_tol=1e-10,abs_tol=1e-14)
    restore=json.loads((OUT/'clock_restore.json').read_text())
    assert restore['verified'] and restore['original']==restore['restored']
    result=dict(passed=True,valid_runs=99,settings=33,repetitions=3,independent_metric_recomputation=True,
                summary_means_and_sample_sd_verified=True,clock_restoration_verified=True,
                peak_c=max(r['peak_c'] for r in rr),thermal_stops=0,
                quality_eligible_settings=sum(row['quality_budget_met']=='True' for row in rows),
                scope='Numerical checks validate each retained assembled result. Performance is for the documented on-board file/batch protocol; energy is unmeasured.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=='__main__':main()
