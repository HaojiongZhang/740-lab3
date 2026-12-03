"""Plot a weight-only work/intensity proxy; no measured hardware roofline."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    root = Path('results/lab4_llm_short')
    rows = list(csv.DictReader((root/'summary.csv').open(newline='')))
    params = 1235814432
    weights = 765194368
    ops = 2*params
    colors = ['#23947e','#3568a8','#9863b2','#d78028']
    choices = [(512,64,'npu',4,16),(512,64,'npu',8,4),
               (64,512,'gpu+npu',4,16),(64,512,'gpu+npu',1,16)]
    fig,ax = plt.subplots(figsize=(11,6.5))
    points = []
    handles = []
    for color,(p,n,e,t,l) in zip(colors,choices):
        r = next(r for r in rows if (int(r['prompt']),int(r['generated']),r['engine'],int(r['threads']),int(r['ngl']))==(p,n,e,t,l))
        name = ('CPU+NPU' if e=='npu' else 'CPU+GPU+NPU')+f' t{t}/L{l} ({p}/{n})'
        handles.append(Line2D([0],[0],color=color,marker='o',ls='none',label=name))
        for phase,marker,tokens,rate in [('prefill','s',p,float(r['prefill_tokens_s_mean'])),
                                         ('decode','o',1,float(r['decode_tokens_s_mean']))]:
            intensity = ops*tokens/weights
            performance = ops*rate/1e9
            ax.scatter(intensity,performance,s=90,marker=marker,color=color,edgecolor='white',linewidth=.7)
            points.append(dict(config=name,phase=phase,modeled_ops_per_byte=intensity,
                               modeled_gop_s=performance,measured_tokens_s=rate))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1,4000)
    ax.set_ylim(30,10000)
    ax.set_xlabel('Modeled weight-only intensity (operation equivalents / byte)')
    ax.set_ylabel('Modeled useful work rate (Goperation equivalents/s)')
    ax.set_title('Existing LLM runs: roofline inputs approximation',loc='left',fontsize=16,pad=32,weight='bold')
    ax.text(0,1.025,'Not a measured roofline: hardware ceilings and actual memory traffic were not collected.',
            transform=ax.transAxes,fontsize=10,color='#666666')
    ax.grid(True,which='major',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    for x,label in [(ops/weights,'Decode'),(ops*64/weights,'64-token prefill'),(ops*512/weights,'512-token prefill')]:
        ax.axvline(x,color='#888888',ls=':',lw=.8,zorder=0)
        ax.text(x,7000,label,ha='center',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    handles += [Line2D([0],[0],color='#333333',marker='s',ls='none',label='Prefill'),
                Line2D([0],[0],color='#333333',marker='o',ls='none',label='Decode')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.13),ncol=2,frameon=False,fontsize=9)
    fig.text(.03,.075,'Assumptions: ~2P operation equivalents/token; one model-weight pass per prefill, one per decoded token.',fontsize=9)
    fig.text(.03,.047,'P = 1.236B parameters; model tensors = 765.2 MB. Attention/KV traffic, activations, cache effects, repacking and transfers omitted.',fontsize=9)
    fig.text(.03,.019,'Three timing repetitions per setting. Q4 weights; rates are algorithmic work estimates, not measured FP16 FLOP/s or engine utilization.',fontsize=9)
    fig.subplots_adjust(left=.12,right=.97,top=.83,bottom=.33)
    out = root/'plots'
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'roofline_proxy.{ext}',dpi=180,facecolor='white')
    (out/'roofline_proxy.json').write_text(json.dumps(dict(
        measured_roofline=False,parameters=params,weight_bytes=weights,points=points,
        missing=['Actual memory traffic','Matching per-engine bandwidth ceilings','Matching compute ceilings']),indent=2))
    print(json.dumps(points,indent=2))


if __name__=='__main__':
    main()
