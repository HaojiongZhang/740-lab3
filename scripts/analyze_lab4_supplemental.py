"""Analyze graph reuse, repeated requests and fixed-input numerical diagnostics."""
import argparse,csv,hashlib,json,re,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab4_confirmation/supplemental'
def read(p):return [json.loads(x) for x in p.read_text().splitlines(keepends=True) if x.endswith('\n') and x.strip()] if p.exists() else []
def stats(v):return dict(n=len(v),mean=statistics.mean(v),sample_sd=statistics.stdev(v) if len(v)>1 else None)
def observed_peak(r):
    values=[float(r.get('peak_c',-40))]
    match=re.search(r'max_millic=(-?\d+)',r.get('guard_log',''))
    if match and int(match.group(1))>-40000:values.append(int(match.group(1))/1000)
    return max(values)
def table(name,rows):
    if rows:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plots',action='store_true');args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);result={};srrows=[];llmrows=[];natural=[];text=[];attempts=[]
    rr=read(OUT/'sr_reuse/raw.jsonl');groups=defaultdict(list)
    for r in rr:
        if r['ok']:groups[(r['config']['mapping'],r['config']['images_per_batch'])].append(r)
    for (engine,images),runs in sorted(groups.items()):
        row=dict(engine=engine,images=images,processes=len(runs))
        for metric in ('batch_wall_s','cold_images_s','warm_latency_s','warm_graph_work_s'):
            row.update({metric+'_'+k:v for k,v in stats([r['metrics'][metric] for r in runs]).items()})
        srrows.append(row)
    result['sr_reuse']=dict(attempts=len(rr),valid=sum(r['ok'] for r in rr),thermal_stops=sum(r['thermal_stop'] for r in rr),observed_peak_c=max((observed_peak(r) for r in rr),default=None))
    table('sr_reuse_summary.csv',srrows)
    rr=read(OUT/'llm_reuse/raw.jsonl');groups=defaultdict(list)
    for r in rr:
        attempts.append(dict(config=json.dumps(r['config'],sort_keys=True),rep=r['rep'],completed_requests=len(r['trials']),target_requests=3,ok=r['ok'],thermal_stop=r['thermal_stop'],observed_peak_c=observed_peak(r)))
        if r['ok']:groups[json.dumps(r['config'],sort_keys=True)].append(r)
    for config,runs in groups.items():
        for i in range(3):
            values=[r['metrics']['request_latency_s'][i] for r in runs]
            llmrows.append(dict(config=config,request_index=i+1,**stats(values)))
    result['llm_reuse']=dict(attempts=len(rr),valid=sum(r['ok'] for r in rr),thermal_stops=sum(r['thermal_stop'] for r in rr),interpretation='Each plotted request index is averaged across independent processes. Three requests in one process are correlated observations, not three independent replicates.')
    table('llm_reuse_summary.csv',llmrows)
    table('llm_reuse_attempts.csv',attempts)
    rr=read(OUT/'natural_sr/raw.jsonl')
    for r in rr:
        if not r['ok']:continue
        q=r['backend_check'];f=r['fidelity_to_whole']
        natural.append(dict(input=r['input_name'],variant=r['config']['variant'],mapping=r['config']['mapping'],backend_relative_l2=q['relative_l2'],backend_psnr_db=q['psnr_db'],full_reference_psnr_db=f['psnr_db'],fidelity40_met=r['quality_budget_met']))
    table('natural_image_checks.csv',natural)
    result['natural_sr']=dict(attempts=len(rr),valid=sum(r['ok'] for r in rr),scope='Backend numerical agreement and preservation of full-image ONNX output, not ground-truth restoration quality')
    rr=read(OUT/'real_text/raw.jsonl');reference={r['prompt_name']:r for r in rr if r['ok'] and r['backend_name']=='cpu'}
    for r in rr:
        if not r['ok'] or r['prompt_name'] not in reference:continue
        ref=reference[r['prompt_name']]
        folder=OUT/'real_text'/(r['prompt_name']+'_'+r['backend_name'])
        base=OUT/'real_text'/(r['prompt_name']+'_cpu')
        a=np.load(folder/'first_token_logits.npz')['logits'].astype(np.float64)
        b=np.load(base/'first_token_logits.npz')['logits'].astype(np.float64)
        assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
        prompt_bytes=(folder/'prompt.txt').read_bytes();assert prompt_bytes==(base/'prompt.txt').read_bytes()
        rel=float(np.linalg.norm(a-b)/np.linalg.norm(b));cos=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
        ids=r['sampled_token_ids'];expected=ref['sampled_token_ids'];prefix=0
        for x,y in zip(ids,expected):
            if x!=y:break
            prefix+=1
        text.append(dict(prompt=r['prompt_name'],backend=r['backend_name'],prompt_utf8_bytes=len(prompt_bytes),prompt_sha256=hashlib.sha256(prompt_bytes).hexdigest(),vocabulary_size=len(a),first_step_relative_l2=rel,first_step_cosine=cos,first_step_top1_match=int(a.argmax())==int(b.argmax()),top10_overlap=len(set(np.argsort(a)[-10:])&set(np.argsort(b)[-10:])),matching_greedy_prefix_tokens=prefix,sampled_tokens=len(ids),cpu_sampled_tokens=len(expected)))
    table('real_text_checks.csv',text)
    cache=[]
    for prompt in reference:
        f16=next((r for r in rr if r['ok'] and r['prompt_name']==prompt and r['backend_name']=='npu'),None)
        q8=next((r for r in rr if r['ok'] and r['prompt_name']==prompt and r['backend_name']=='npu_q8'),None)
        if not (f16 and q8):continue
        a=np.load(OUT/'real_text'/(prompt+'_npu_q8')/'first_token_logits.npz')['logits'].astype(np.float64)
        b=np.load(OUT/'real_text'/(prompt+'_npu')/'first_token_logits.npz')['logits'].astype(np.float64)
        cache.append(dict(prompt=prompt,q8_vs_f16_relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(b)),q8_vs_f16_cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))),generated_token_ids_identical=q8['sampled_token_ids']==f16['sampled_token_ids'],scope='Requested NPU backend, identical model/prompt/options except KV precision; per-operator routing is unverified'))
    table('cache_precision_checks.csv',cache)
    result['real_text']=dict(attempts=len(rr),valid=sum(r['ok'] for r in rr),scope='First-step logits share exactly the same real prompt. Later generated sequences can diverge, so subsequent logits are not compared. No perplexity or corpus-level quality claim.')
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
        figs=OUT/'plots';figs.mkdir(exist_ok=True)
        def save(name):
            plt.savefig(figs/(name+'.pdf'),bbox_inches='tight');plt.savefig(figs/(name+'.png'),bbox_inches='tight',dpi=180);plt.close()
        if srrows:
            fig,ax=plt.subplots(figsize=(5.3,3))
            for engine in ('cpu1','gpu','npu'):
                rows=sorted([r for r in srrows if r['engine']==engine],key=lambda r:r['images'])
                ax.errorbar([r['images'] for r in rows],[r['cold_images_s_mean'] for r in rows],yerr=[r['cold_images_s_sample_sd'] or 0 for r in rows],marker='o',capsize=3,label='CPU (1 worker)' if engine=='cpu1' else engine.upper())
            ax.set(xlabel='Images per prepared process',ylabel='Cold-batch throughput (images/s)',xticks=[4,16,64]);ax.legend()
            if result['sr_reuse']['thermal_stops']:ax.text(.98,.03,'Missing points are thermal stops, not zero throughput',transform=ax.transAxes,ha='right',fontsize=7,color='firebrick')
            save('sr_reuse')
        if llmrows:
            fig,ax=plt.subplots(figsize=(5.3,3))
            for config in sorted(set(r['config'] for r in llmrows)):
                c=json.loads(config);rows=[r for r in llmrows if r['config']==config]
                label=f"{c['engine']} t{c['threads']} ngl{c['ngl']} p{c['prompt']}/g{c['generated']}"
                ax.errorbar([r['request_index'] for r in rows],[r['mean'] for r in rows],yerr=[r['sample_sd'] or 0 for r in rows],marker='o',capsize=3,label=label)
            ax.set(xlabel='Request index in loaded process',ylabel='Native request latency (s)',xticks=[1,2,3]);ax.legend(fontsize=6);save('llm_reuse')
        if attempts:
            fig,ax=plt.subplots(figsize=(6,3))
            labels=[]
            for r in attempts:
                c=json.loads(r['config']);labels.append(f"{c['engine']} t{c['threads']}\nngl{c['ngl']} p{c['prompt']}/g{c['generated']}\nprocess {r['rep']}")
            ax.bar(range(len(attempts)),[r['completed_requests'] for r in attempts],color=['firebrick' if r['thermal_stop'] else '#54a24b' for r in attempts])
            ax.axhline(3,color='black',linestyle='--');ax.set(xticks=range(len(attempts)),xticklabels=labels,yticks=[0,1,2,3],ylim=(0,3.4),ylabel='Completed requests (target: 3)',title='Loaded-model sequence completion; red indicates thermal stop');ax.tick_params(axis='x',labelsize=6);fig.tight_layout();save('llm_sequence_completion')
        if natural:
            fig,ax=plt.subplots(figsize=(5.3,3))
            for variant in ('t64_h0','t64_h8','t32_h8'):
                rows=[r for r in natural if r['variant']==variant and r['mapping']=='npu']
                ax.plot([r['input'] for r in rows],[r['full_reference_psnr_db'] for r in rows],marker='o',label=variant)
            ax.axhline(40,color='black',linestyle='--',label='40 dB fidelity budget');ax.set(ylabel='PSNR vs full-image ONNX (dB)');ax.legend(fontsize=7);save('natural_fidelity')

if __name__=='__main__':main()
