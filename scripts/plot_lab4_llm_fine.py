"""Plot validated fine-grained tuning results, including repetition counts."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def main():
    root = Path('results/lab4_llm_fine')
    subprocess.run([sys.executable,str(Path(__file__).with_name('summarize_lab4_llm.py')),
                    '--output',str(root)],check=True)
    rows = list(csv.DictReader((root/'summary.csv').open(newline='')))
    progress = json.loads((root/'progress.json').read_text())
    stamp = datetime.now(ZoneInfo('America/New_York')).strftime('%b %d, %I:%M %p ET')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','pdf.fonttype':42})
    colors = {'f16':'#3568a8','q8_0':'#df862f'}
    fig,axes = plt.subplots(2,3,figsize=(17,10))
    winners = {}
    pairing_winners = []
    for i,(p,n) in enumerate(((512,64),(64,512))):
        group = sorted([r for r in rows if int(r['prompt'])==p and int(r['generated'])==n],
                       key=lambda r:(-int(r['ngl']),int(r['threads']),-int(r['ubatch']),r['cache_k']))
        labels = [('CPU+NPU' if r['engine']=='npu' else 'CPU+GPU+NPU')+
                  f" t{r['threads']}/L{r['ngl']} · u{r['ubatch']} · "+
                  ('FP16' if r['cache_k']=='f16' else 'Q8')+f" [n={r['repetitions']}]" for r in group]
        for j,(metric,title) in enumerate((('latency_s','Request latency (s) ↓'),
                                           ('prefill_tokens_s','Prefill throughput (tokens/s) ↑'),
                                           ('decode_tokens_s','Decode throughput (tokens/s) ↑'))):
            ax = axes[i,j]
            for index,r in enumerate(group):
                v = float(r[metric+'_mean'])
                sd = float(r[metric+'_sd'] or 0)
                ax.barh(index,v,color=colors[r['cache_k']],alpha=.87,
                        hatch='//' if int(r['repetitions'])<3 else None,
                        edgecolor='#333333',linewidth=.5,xerr=sd,
                        error_kw={'capsize':2,'elinewidth':.8})
                ax.annotate(f'{v:.3f}' if j==0 else f'{v:.1f}',(v+sd,index),
                            xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
            ax.set_yticks(np.arange(len(group)),labels if j==0 else [])
            ax.set_ylim(len(group)-.2,-.8)
            ax.set_xlim(0,max(float(r[metric+'_mean'])+float(r[metric+'_sd'] or 0) for r in group)*1.19)
            ax.set_title(title,loc='left',fontsize=12,pad=14)
            ax.xaxis.grid(alpha=.17)
            ax.set_axisbelow(True)
        axes[i,0].text(0,1.13,f'{p} prompt + {n} generated tokens',transform=axes[i,0].transAxes,
                       fontsize=13,weight='bold')
        candidates = [r for r in group if int(r['repetitions'])==3]
        if candidates:
            low = min(float(r['latency_s_mean']) for r in candidates)
            high = max(float(r['decode_tokens_s_mean']) for r in candidates)
            ranked = sorted(candidates,key=lambda r:(float(r['decode_tokens_s_mean'])/high*low/float(r['latency_s_mean']))**.5,reverse=True)
            winners[f'p{p}_n{n}'] = ranked
            bases = sorted({(r['engine'],r['threads'],r['ngl']) for r in candidates})
            for engine,threads,ngl in bases:
                family = [r for r in ranked if (r['engine'],r['threads'],r['ngl'])==(engine,threads,ngl)]
                best = dict(family[0])
                baseline = next((r for r in family if r['cache_k']=='f16' and int(r['ubatch'])==(512 if p==512 else 64)),None)
                best['latency_reduction_vs_fp16_baseline_pct'] = (100*(1-float(best['latency_s_mean'])/float(baseline['latency_s_mean'])) if baseline else None)
                best['decode_gain_vs_fp16_baseline_pct'] = (100*(float(best['decode_tokens_s_mean'])/float(baseline['decode_tokens_s_mean'])-1) if baseline else None)
                pairing_winners.append(best)
    complete = (root/'SWEEP_FINISHED').exists()
    fig.suptitle(f"{'Completed' if complete else 'Preliminary'} fine-grained sweep · {progress['accepted_runs']}/48 valid timing runs · {stamp}",fontsize=17,y=.98)
    fig.legend(handles=[Patch(facecolor=colors['f16'],label='FP16 K/V'),Patch(facecolor=colors['q8_0'],label='Q8_0 K/V'),
                        Patch(facecolor='white',edgecolor='#333333',hatch='//',label='Fewer than three repetitions')],
               loc='lower center',bbox_to_anchor=(.6,.055),ncol=3,frameon=False)
    fig.text(.025,.03,'Bars: means; error bars: sample SD when n > 1. t = CPU threads; L = offloaded transformer layers; u = microbatch. Flash attention on; logical batch 2048.',fontsize=9)
    fig.text(.025,.01,'Synthetic prompt+decode timing excludes model loading, tokenization and sampling. Cache precision can change backend operator routing. Energy is not collected.',fontsize=9)
    fig.subplots_adjust(left=.25,right=.98,top=.86,bottom=.15,wspace=.13,hspace=.5)
    out = root/'plots'
    out.mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'fine_metrics.{ext}',dpi=170,facecolor='white')
    plt.close(fig)
    (root/'fine_ranking.json').write_text(json.dumps(dict(
        ranking='Equal-weight geometric score of normalized decode throughput and inverse request latency, separately per token pair; n=3 required',
        energy_included=False,results=winners,best_by_pairing=pairing_winners),indent=2))
    if pairing_winners:
        fields = ['engine','threads','ngl','prompt','generated','ubatch','cache_k','cache_v','repetitions',
                  'latency_s_mean','latency_s_cov_pct','prefill_tokens_s_mean','prefill_tokens_s_cov_pct',
                  'decode_tokens_s_mean','decode_tokens_s_cov_pct','latency_reduction_vs_fp16_baseline_pct','decode_gain_vs_fp16_baseline_pct']
        with (root/'best_by_pairing.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(pairing_winners)
    print(json.dumps(dict(progress=progress,plots=str(out.resolve()))))


if __name__=='__main__':
    main()
