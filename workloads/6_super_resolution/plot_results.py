"""Create vector figures and compact report statistics from retained records."""
import csv,json,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/lab4_super_resolution'
FIG=ROOT/'reports/lab4_part2/figures'
FIG.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((OUT/'summary.csv').open()))
raw=[json.loads(s) for s in (OUT/'raw.jsonl').read_text().splitlines()]
raw=[r for r in raw if r['ok'] and not r['validation']]
def row(v,m,mode='tiles'):
    return next(r for r in rows if r['variant']==v and r['mapping']==m and r['mode']==mode)
def val(r,k):return float(r[k+'_mean'])
def sd(r,k):return float(r[k+'_sd'] or 0)
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(name):
    plt.savefig(FIG/(name+'.pdf'),bbox_inches='tight')
    plt.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight');plt.close()

variants=['t128_h0','t64_h0','t64_h8','t32_h0','t32_h8']
labels=['128 / 0','64 / 0*','64 / 8','32 / 0*','32 / 8']
fig,ax=plt.subplots(figsize=(6.8,2.25))
for i,(m,c) in enumerate(zip(['cpu1','gpu','npu'],['#4c78a8','#f58518','#54a24b'])):
    rs=[row(v,m) for v in variants];x=np.arange(5)+(i-1)*.25
    ax.bar(x,[val(r,'warm_latency_s')*1000 for r in rs],.24,color=c,label='CPU (1 worker)' if m=='cpu1' else m.upper(),yerr=[sd(r,'warm_latency_s')*1000 for r in rs],capsize=2)
ax.set(xticks=np.arange(5),xticklabels=labels,ylabel='Image-service span (ms)',xlabel='Core tile / halo (input pixels); * below 40 dB fidelity budget')
ax.legend(ncol=3,frameon=False);save('tiling')

maps=['cpu1','cpu4','gpu','npu','cpu+gpu','cpu+npu','gpu+npu','cpu+gpu+npu']
fig,axs=plt.subplots(1,2,figsize=(6.8,2.5))
for ax,k,scale,label in [(axs[0],'warm_latency_s',1000,'Image-service span (ms)'),(axs[1],'cold_images_s',1,'Cold-batch throughput (images/s)')]:
    rs=[row('t64_h8',m) for m in maps]
    ax.bar(np.arange(len(maps)),[val(r,k)*scale for r in rs],color='#4c78a8',yerr=[sd(r,k)*scale for r in rs],capsize=2)
    ax.set(xticks=np.arange(len(maps)),xticklabels=[m.upper().replace('+','\n+') for m in maps],ylabel=label)
    ax.tick_params(axis='x',labelsize=6)
fig.tight_layout();save('placement')

fig,ax=plt.subplots(figsize=(3.2,2.25))
eng=['cpu','gpu','npu']
a=np.array([[1000*val(row('t128_h0',x+'>'+y,'split'),'warm_latency_s') for y in eng] for x in eng])
im=ax.imshow(a,cmap='YlOrRd')
for x in range(3):
    for y in range(3):
        spread=1000*sd(row('t128_h0',eng[x]+'>'+eng[y],'split'),'warm_latency_s')
        ax.text(y,x,f'{a[x,y]:.0f}\n'+r'$\pm$'+f'{spread:.0f}',ha='center',va='center',color='white' if a[x,y]>900 else 'black',fontsize=8)
ax.set(xticks=range(3),xticklabels=[e.upper() for e in eng],yticks=range(3),yticklabels=[e.upper() for e in eng],xlabel='Tail engine',ylabel='Trunk engine')
fig.colorbar(im,ax=ax,label='Image-service span (ms)');save('split')

fig,ax=plt.subplots(figsize=(3.2,2.25))
parts=[]
for m in eng:
    rr=[r for r in raw if r['config']==dict(mode='tiles',variant='t128_h0',mapping=('cpu1' if m=='cpu' else m))]
    graph=statistics.mean(sum(s['duration_ns'] for s in r['profiles'][0]['executions'])/1e9 for r in rr)
    # INIT includes COMPOSE and FINALIZE; adding its children double counts.
    setup=statistics.mean(sum(r['profiles'][0]['setup_s'].get(k,0) for k in ('INIT','DE-INIT')) for r in rr)
    wall=statistics.mean(r['metrics']['batch_wall_s'] for r in rr)
    parts.append([graph,setup,wall-graph-setup])
bottom=np.zeros(3)
for i,(label,color) in enumerate(zip(['Graph calls','QNN setup / teardown','Other lifecycle / I/O'],['#54a24b','#f58518','#4c78a8'])):
    values=np.array(parts)[:,i]*1000;ax.bar(range(3),values,bottom=bottom,label=label,color=color);bottom+=values
ax.set(xticks=range(3),xticklabels=['CPU worker','GPU','NPU'],ylabel='Four-image cold batch (ms)')
ax.errorbar(range(3),bottom,yerr=[1000*sd(row('t128_h0',m),'batch_wall_s') for m in ('cpu1','gpu','npu')],fmt='none',ecolor='black',capsize=2)
ax.legend(fontsize=6,frameon=False);save('startup')

eligible=[r for r in rows if r['quality_budget_met']=='True' and r['repetitions']=='3']
best=min(eligible,key=lambda r:val(r,'warm_latency_s')) if eligible else None
fast=max(eligible,key=lambda r:val(r,'cold_images_s')) if eligible else None
stats=dict(completed=len(raw),settings=len(rows),peak_c=max(r['peak_c'] for r in raw),max_relative_l2=max(r['backend_check']['relative_l2'] for r in raw),best_service=best,best_cold_throughput=fast,baseline_breakdown_s=dict(zip(eng,parts)))
(OUT/'report_statistics.json').write_text(json.dumps(stats,indent=2))
tex=[]
def macro(name,value):tex.append('\\newcommand{\\'+name+'}{'+str(value)+'}')
macro('RunCount',len(raw));macro('PeakTemp',f"{stats['peak_c']:.1f}")
macro('MaxError',f"{stats['max_relative_l2']:.6f}")
for m,title in [('cpu1','CPU'),('gpu','GPU'),('npu','NPU')]:
    r=row('t128_h0',m)
    for k,suffix,scale in [('warm_latency_s','Span',1000),('cold_images_s','Rate',1),('batch_wall_s','Batch',1000)]:
        macro(title+suffix,f'{val(r,k)*scale:.2f}')
    macro(title+'GraphFraction',f'{100*parts[["cpu1","gpu","npu"].index(m)][0]/val(r,"batch_wall_s"):.1f}')
if best:
    macro('BestName',('whole-image '+best['mapping'].upper()) if best['variant']=='t128_h0' else best['mapping'].upper()+' '+best['variant'].replace('_',r'\_'))
    macro('BestSpan',f'{val(best,"warm_latency_s")*1000:.2f}')
if fast:
    macro('ColdName',('whole-image '+fast['mapping'].upper()) if fast['variant']=='t128_h0' else fast['mapping'].upper()+' '+fast['variant'].replace('_',r'\_'))
    macro('ColdRate',f'{val(fast,"cold_images_s"):.2f}')
(FIG.parent/'numbers.tex').write_text('\n'.join(tex)+'\n')
table=['\\begin{tabular}{lrrr}\\toprule','Engine & Trunk (ms) & Tail (ms) & Trunk share \\\\ \\midrule']
for e in eng:
    rr=[r for r in raw if r['config']==dict(mode='split',variant='t128_h0',mapping=e+'>'+e)]
    samples=[[sum(s['duration_ns'] for s in r['profiles'][i]['executions'][1:])/3/1e6 for r in rr] for i in (0,1)]
    times=[statistics.mean(v) for v in samples]
    spread=[statistics.stdev(v) if len(v)>1 else 0 for v in samples]
    table.append(f'{e.upper()} & {times[0]:.2f} $\\pm$ {spread[0]:.2f} & {times[1]:.2f} $\\pm$ {spread[1]:.2f} & {100*times[0]/sum(times):.1f}\\% \\\\')
table.append('\\bottomrule\\end{tabular}')
(FIG.parent/'stages.tex').write_text('\n'.join(table)+'\n')
table=['\\begin{tabular}{lrrr}\\toprule','Configuration & Span (ms) & Cold images/s & PSNR (dB) \\\\ \\midrule']
selected=[row('t128_h0',m) for m in ('cpu1','gpu','npu')]+[row('t64_h8',m) for m in ('npu','gpu+npu','cpu+gpu+npu')]+[row('t32_h8','cpu8')]
for r in selected:
    label=r['mapping'].upper()+' '+r['variant'].replace('_',r'\_')
    table.append(f'{label} & {1000*val(r,"warm_latency_s"):.2f} $\\pm$ {1000*sd(r,"warm_latency_s"):.2f} & {val(r,"cold_images_s"):.2f} $\\pm$ {sd(r,"cold_images_s"):.2f} & {float(r["min_psnr_vs_whole_db"]):.1f} \\\\')
table.append('\\bottomrule\\end{tabular}')
(FIG.parent/'comparison.tex').write_text('\n'.join(table)+'\n')
print(json.dumps(stats,indent=2))
