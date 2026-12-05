"""Plot independent confirmation cohorts without hiding thermal exclusions."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab4_confirmation'
def main():
    rows=list(csv.DictReader((OUT/'summary.csv').open()))
    extra=OUT/'thermal_alternatives/summary.csv'
    if extra.exists():rows+=list(csv.DictReader(extra.open()))
    blocked=set()
    for parent in (OUT,OUT/'thermal_alternatives'):
        for workload in ('llm','super_resolution'):
            path=parent/workload/'raw.jsonl'
            if path.exists():
                for line in path.read_text().splitlines(keepends=True):
                    if not line.endswith('\n'):continue
                    r=json.loads(line)
                    if not r['ok']:blocked.add(json.dumps(r['config'],sort_keys=True))
    selected=[r for r in rows if r['cohort']=='confirmation' and int(r['n'])>=3 and r['config'] not in blocked]
    fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    for ax,p,n in zip(axes,[512,64],[64,512]):
        rr=[r for r in selected if r['workload']=='llm' and r['metric']=='latency_s' and json.loads(r['config'])['prompt']==p]
        rr.sort(key=lambda r:float(r['mean']))
        labels=[]
        for r in rr:
            c=json.loads(r['config']);labels.append(f"{c['engine']}\nt{c['threads']} / ngl{c['ngl']}\nub{c['ubatch']} (n={r['n']})")
        ax.bar(np.arange(len(rr)),[float(r['mean']) for r in rr],yerr=[float(r['sample_sd'] or 0) for r in rr],capsize=3,color='#4c78a8')
        ax.set(xticks=np.arange(len(rr)),xticklabels=labels,ylabel='Native request latency (s)',title=f'{p} prompt / {n} generated tokens')
        ax.tick_params(axis='x',labelsize=7)
    fig.suptitle('New confirmation cohorts; means ± sample SD\nThermally stopped settings are excluded from timing rankings',fontsize=10)
    fig.tight_layout();save(fig,'llm_confirmation')
    fig,axes=plt.subplots(1,2,figsize=(8,3.2))
    for ax,metric,scale,label in [(axes[0],'warm_latency_s',1000,'Image-service span (ms)'),(axes[1],'cold_images_s',1,'Cold-batch throughput (images/s)')]:
        rr=[r for r in selected if r['workload']=='super_resolution' and r['metric']==metric]
        rr.sort(key=lambda r:(json.loads(r['config'])['variant'],json.loads(r['config'])['mapping']))
        labels=[json.loads(r['config'])['mapping'].replace('cpu1','CPU worker')+'\n'+json.loads(r['config'])['variant']+f"\n(n={r['n']})" for r in rr]
        ax.bar(range(len(rr)),[float(r['mean'])*scale for r in rr],yerr=[float(r['sample_sd'] or 0)*scale for r in rr],capsize=3,color='#54a24b')
        ax.set(xticks=range(len(rr)),xticklabels=labels,ylabel=label);ax.tick_params(axis='x',labelsize=7)
    fig.suptitle('Super-resolution confirmation; means ± sample SD',fontsize=10);fig.tight_layout();save(fig,'sr_confirmation')
def save(fig,name):
    folder=OUT/'plots';folder.mkdir(exist_ok=True)
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight');fig.savefig(folder/(name+'.png'),bbox_inches='tight',dpi=170);plt.close(fig)
if __name__=='__main__':main()
