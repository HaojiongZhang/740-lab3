"""Render a dated snapshot of the validated LLM measurements."""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

COLORS = {'cpu': '#3568a8', 'gpu': '#d78028', 'npu': '#23947e', 'gpu+npu': '#9863b2'}
NAMES = {'cpu': 'CPU', 'gpu': 'CPU+GPU', 'npu': 'CPU+NPU', 'gpu+npu': 'CPU+GPU+NPU'}


def label(r):
    return NAMES[r['engine']] + f"  t{r['threads']}" + (f" / L{r['ngl']}" if r['engine'] != 'cpu' else '') + (' †' if r.get('thermal_limited') else '')


def value(r, metric, suffix='mean'):
    return float(r.get(f'{metric}_{suffix}') or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=Path('results/lab4_llm_short'))
    args = ap.parse_args()
    root = args.output
    # Rebuild summaries after copying a live folder: raw records may be newer
    # than the container's last periodic summary.
    subprocess.run([sys.executable,str(Path(__file__).with_name('summarize_lab4_llm.py')),
                    '--output',str(root)],check=True)
    rows = list(csv.DictReader((root/'summary.csv').open(newline='')))
    def key(r):
        return tuple(str(r[k]) for k in ('engine','threads','ngl','prompt','generated'))
    thermal = set()
    accepted = {}
    for line in (root/'raw.jsonl').open():
        if line.endswith('\n'):
            r = json.loads(line)
            if r.get('thermal_stop') and not r.get('validation'):
                thermal.add(key(r['config']))
            if r.get('ok') and not r.get('validation'):
                accepted[(key(r['config']),r['rep'])] = r
    for r in rows:
        r['thermal_limited'] = key(r) in thermal
    progress = json.loads((root/'progress.json').read_text())
    stamp = datetime.now(ZoneInfo('America/New_York')).strftime('%b %d, %I:%M %p ET')
    plots = root/'plots'
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    shapes = [(512, 64), (64, 512)]
    fig, axes = plt.subplots(2, 3, figsize=(18, 13))
    for row_idx, (p, n) in enumerate(shapes):
        group = sorted([r for r in rows if int(r['prompt']) == p and int(r['generated']) == n],
                       key=lambda r: value(r, 'latency_s'))
        y = np.arange(len(group))
        specs = [('latency_s', 'Request latency (s) — lower is better'),
                 ('decode_tokens_s', 'Decode throughput (tokens/s) — higher is better'),
                 ('energy_j', 'Estimated whole-board energy (J/request) — lower is better')]
        for col, (metric, title) in enumerate(specs):
            ax = axes[row_idx, col]
            for idx, r in enumerate(group):
                if not r.get(f'{metric}_mean'):
                    why = 'NPU model unavailable' if 'npu' in r['engine'] else 'Thermal power-window stop' if 'thermal' in r['energy_status'] else 'Unavailable'
                    ax.text(.02, idx, why, transform=ax.get_yaxis_transform(), va='center', color='#777777', fontsize=8)
                    continue
                v, sd = value(r, metric), value(r, metric, 'sd')
                bar = ax.barh(idx, v, height=.68, color=COLORS[r['engine']], alpha=.85,
                             edgecolor='#333333', linewidth=.6,
                             hatch='//' if int(r['repetitions']) < 3 else None,
                             xerr=sd, error_kw={'capsize': 2, 'elinewidth': .8})
                ax.annotate(f'{v:.2f}', (v+sd, idx), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8)
            ax.set_yticks(y, [label(r) + f"  [n={r['repetitions']}]" for r in group] if col == 0 else [])
            ax.set_ylim(len(group)-.3, -.7)
            ax.set_xlim(0, max([value(r,metric)+value(r,metric,'sd') for r in group] or [1])*1.2 or 1)
            ax.set_title(title, fontsize=11, loc='left', pad=12)
            ax.xaxis.grid(True, alpha=.16)
            ax.set_axisbelow(True)
        axes[row_idx, 0].text(0, 1.09, f'{p} prompt + {n} generated tokens', transform=axes[row_idx,0].transAxes,
                              fontsize=13, weight='bold')
    fig.suptitle(f"Preliminary LLM sweep · {progress['accepted_runs']} valid timing runs · {stamp}", fontsize=17, y=.985)
    legend = [Patch(facecolor=c, label=NAMES[e]) for e,c in COLORS.items()]
    legend += [Patch(facecolor='white', edgecolor='#333333', hatch='//', label='Fewer than 3 timing repetitions')]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5,.045), ncol=5, frameon=False)
    fig.text(.02,.024, 'Bars: validated means; error bars: sample SD when n > 1. † = configuration stopped by temperature in another trial; t = threads; L = offloaded layers. Flash attention on.', fontsize=9)
    fig.text(.02,.008, 'Energy uses the supplied board-power model, one capture per configuration × request latency; power uncertainty is not shown. Thermally stopped trials are excluded.', fontsize=9)
    fig.subplots_adjust(left=.18, right=.975, top=.89, bottom=.12, hspace=.38, wspace=.12)
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(plots/f'preliminary_metrics.{extension}', dpi=170, facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(15,13))
    for row_idx,(p,n) in enumerate(shapes):
        group = sorted([r for r in rows if int(r['prompt'])==p and int(r['generated'])==n],
                       key=lambda r:value(r,'prefill_tokens_s'),reverse=True)
        for idx,r in enumerate(group):
            hatch = '//' if int(r['repetitions'])<3 else None
            rate,sd = value(r,'prefill_tokens_s'),value(r,'prefill_tokens_s','sd')
            axes[row_idx,0].barh(idx,rate,color=COLORS[r['engine']],alpha=.85,hatch=hatch,
                edgecolor='#333333',linewidth=.6,xerr=sd,error_kw={'capsize':2,'elinewidth':.8})
            axes[row_idx,0].annotate(f'{rate:.1f}',(rate+sd,idx),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
            trials = [a for (k,rep),a in accepted.items() if k==key(r)]
            pp = np.mean([a['metrics']['prefill_s'] for a in trials])
            tg = np.mean([a['metrics']['decode_s'] for a in trials])
            ax = axes[row_idx,1]
            ax.barh(idx,pp,color='#4588b5',hatch=hatch,edgecolor='#333333',linewidth=.5)
            ax.barh(idx,tg,left=pp,color='#e3a14e',hatch=hatch,edgecolor='#333333',linewidth=.5)
            ax.text(pp+tg+.08,idx,f'{pp:.2f} + {tg:.2f}',va='center',fontsize=8)
        for col in (0,1):
            ax = axes[row_idx,col]
            ax.set_yticks(np.arange(len(group)),[label(r)+f" [n={r['repetitions']}]" for r in group] if col==0 else [])
            ax.set_ylim(len(group)-.3,-.7)
            ax.xaxis.grid(alpha=.16)
            ax.set_axisbelow(True)
        axes[row_idx,0].set_xlim(0,max(value(r,'prefill_tokens_s')+value(r,'prefill_tokens_s','sd') for r in group)*1.15)
        axes[row_idx,1].set_xlim(0,max(value(r,'latency_s') for r in group)*1.27)
        axes[row_idx,0].set_title(f'{p} prompt + {n} generated: prefill throughput',loc='left',weight='bold')
        axes[row_idx,0].set_xlabel('Prompt tokens/s — higher is better')
        axes[row_idx,1].set_title('Request time split: prefill + decode',loc='left',weight='bold')
        axes[row_idx,1].set_xlabel('Seconds — lower is better; labels give prefill + decode times')
    fig.suptitle(f"Prefill and decode phases · {progress['accepted_runs']} valid timing runs · {stamp}",fontsize=16,y=.98)
    fig.legend(handles=[Patch(facecolor='#4588b5',label='Prefill time'),Patch(facecolor='#e3a14e',label='Decode time'),
                        Patch(facecolor='white',edgecolor='#333333',hatch='//',label='Fewer than 3 repetitions')],
               loc='lower center',bbox_to_anchor=(.6,.055),ncol=3,frameon=False)
    fig.text(.02,.027,'Means of validated on-board phase timings; prefill error bars show sample SD when n > 1. Flash attention on; t = threads; L = offloaded transformer layers.',fontsize=9)
    fig.text(.02,.009,'† Configuration hit the temperature limit in another trial. Failed trials excluded. Phase times exclude model loading, tokenization and sampling.',fontsize=9)
    fig.subplots_adjust(left=.22,right=.98,top=.91,bottom=.13,hspace=.3,wspace=.12)
    for extension in ('png','pdf','svg'):
        fig.savefig(plots/f'preliminary_prefill_decode.{extension}',dpi=170,facecolor='white')
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(16,7))
    for ax,(p,n) in zip(axes,shapes):
        group = [r for r in rows if int(r['prompt'])==p and int(r['generated'])==n]
        eligible = [r for r in group if not r['thermal_limited']]
        frontier = [a for a in eligible if not any(value(b,'latency_s') <= value(a,'latency_s') and
                    value(b,'decode_tokens_s') >= value(a,'decode_tokens_s') and
                    (value(b,'latency_s') < value(a,'latency_s') or value(b,'decode_tokens_s') > value(a,'decode_tokens_s')) for b in eligible)]
        annotated = [min([r for r in eligible if r['engine']==e],key=lambda r:value(r,'latency_s'))
                     for e in COLORS if any(r['engine']==e for r in eligible)]
        for r in group:
            x,y = value(r,'latency_s'),value(r,'decode_tokens_s')
            ax.errorbar(x,y,xerr=value(r,'latency_s','sd'),yerr=value(r,'decode_tokens_s','sd'),
                        fmt='none',ecolor=COLORS[r['engine']],alpha=.65,capsize=2)
            if r['thermal_limited']:
                ax.scatter(x,y,s=60,color=COLORS[r['engine']],marker='x',linewidths=1.5)
            else:
                ax.scatter(x,y,s=60,edgecolors=COLORS[r['engine']],
                           facecolors=COLORS[r['engine']] if int(r['repetitions'])>=3 else 'white',linewidths=1.5)
            if r in annotated or (r['engine']=='cpu' and int(r['threads'])==1):
                ax.annotate(label(r),(x,y),xytext=(5,8),textcoords='offset points',fontsize=8)
        f = sorted(frontier,key=lambda r:value(r,'latency_s'))
        ax.plot([value(r,'latency_s') for r in f],[value(r,'decode_tokens_s') for r in f],
                color='#222222',ls='--',lw=1,label='Provisional mean frontier')
        ax.scatter([value(r,'latency_s') for r in f],[value(r,'decode_tokens_s') for r in f],
                   s=180,facecolors='none',edgecolors='#222222',linewidths=.9)
        ax.set_title(f'{p} prompt + {n} generated tokens', weight='bold')
        ax.set_xlabel('Request latency (s) — lower is better')
        ax.set_ylabel('Decode throughput (tokens/s) — higher is better')
        ax.grid(alpha=.15)
        ax.margins(x=.17,y=.19)
    fig.suptitle(f'Preliminary throughput–latency trade-off · {stamp}',fontsize=16)
    handles = [Line2D([0],[0],marker='o',color='none',markerfacecolor=c,markeredgecolor=c,label=NAMES[e]) for e,c in COLORS.items()]
    handles += [Line2D([0],[0],marker='o',color='none',markerfacecolor='white',markeredgecolor='#333333',label='n < 3'),
                Line2D([0],[0],marker='x',color='none',markeredgecolor='#333333',label='Thermally limited setting'),
                Line2D([0],[0],marker='o',color='none',markerfacecolor='none',markeredgecolor='#222222',markersize=10,label='Provisional mean frontier')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.065),ncol=4,frameon=False,fontsize=9)
    fig.text(.025,.025,'Provisional frontier excludes thermally limited settings; incomplete repetition sets included. Labels identify each family’s lowest latency. Error bars: sample SD.',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.93))
    for extension in ('png','pdf','svg'):
        fig.savefig(plots/f'preliminary_tradeoff.{extension}',dpi=170,facecolor='white')
    plt.close(fig)
    (plots/'snapshot.json').write_text(json.dumps(dict(generated_at=stamp,progress=progress,source='summary.csv',
        caveat='Preliminary; incomplete repetition sets included; failed thermal trials excluded; energy modeled.'),indent=2))
    print(json.dumps(dict(plots=str(plots.resolve()),valid_runs=progress['accepted_runs'])))


if __name__ == '__main__':
    main()
