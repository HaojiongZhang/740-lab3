"""Guarded reuse, natural-image and real-prompt checks after confirmation."""
import argparse,json,random,shlex,signal,statistics,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,TimeoutError
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.confirm_lab4 import ROOT,OUT,llm,sr,key,read
from scripts.confirm_lab4 import thermal_alternatives
from profiler import Profiler

BASE=OUT/'supplemental'
REMOTE='/data/local/tmp/lab4_followup'

def guarded(p,name,command):
    folder=BASE/name;folder.mkdir(parents=True,exist_ok=True)
    remote=REMOTE+'/'+name.replace('/','_');llm.shell(p,'mkdir -p '+remote)
    initial=llm.temperature(p)
    while max(initial.values())>38:
        print('COOLING',max(initial.values()),flush=True);time.sleep(5);initial=llm.temperature(p)
    pidfile=remote+'/pid';sr.ACTIVE=pidfile;guard=remote+'/guard.log'
    batch='echo $$ > '+pidfile+' && exec /data/local/tmp/part2_sr_sweep/sr_batch_runner 120 '+shlex.quote(command)
    wrapped='sh /data/local/tmp/sr_supervise.sh '+' '.join(map(shlex.quote,[guard,'65000',' '.join(p._thermal._paths),batch]))
    samples=[initial];begun=time.monotonic();stopped=False
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(p.device.shell,wrapped,timeout=145)
            while True:
                try:stdout,stderr,rc=future.result(timeout=.4);break
                except TimeoutError:
                    sample=llm.temperature(p);samples.append(sample)
                    if max(sample.values())>=65 or time.monotonic()-begun>130:
                        stopped=True;sr.stop_owned(p);stdout,stderr,rc=future.result(timeout=10);break
    finally:
        sr.stop_owned(p);sr.ACTIVE=None
    guardlog=p.device.shell('cat '+guard,timeout=5)[0]
    stopped=stopped or guardlog.startswith('STOP')
    record=dict(ok=rc==0 and not stopped,thermal_stop=stopped,guard_log=guardlog,temperatures=samples,
                peak_c=max(max(s.values()) for s in samples),command=wrapped,stdout=stdout,stderr=stderr,host_wall_s=time.monotonic()-begun,timestamp=time.time())
    if record['ok']:
        record['timer']=json.loads(next(s for s in stdout.splitlines() if s.startswith('{')))
        record['ok']=not any(record['timer']['exit_codes'])
    return record,remote,folder

def append(path,r):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps({k:r.get(k) for k in ('kind','config','rep','ok','thermal_stop','peak_c','metrics')}),flush=True)

def reuse_llm(p):
    configs=[c for c in llm.fine_settings() if c['cache_k']=='f16' and c['threads']==4 and ((c['engine']=='npu' and c['ubatch']==128) or (c['engine']=='gpu+npu' and c['ubatch']==64))]
    configs += [llm.configuration('gpu',t,4,pr,n) for pr,n,t in ((512,64,8),(64,512,4))]
    configs += [j['config'] for j in thermal_alternatives()]
    dest=BASE/'llm_reuse/raw.jsonl';existing=read(dest)
    done={(key(r['config']),r['rep']) for r in existing};blocked={key(r['config']) for r in existing if r['thermal_stop']}
    blocked.update(key(r['config']) for r in read(OUT/'llm/raw.jsonl') if r['thermal_stop'])
    blocked.update(key(r['config']) for r in read(OUT/'thermal_alternatives/llm/raw.jsonl') if r['thermal_stop'])
    (BASE/'llm_reuse/thermally_excluded.json').parent.mkdir(parents=True,exist_ok=True)
    (BASE/'llm_reuse/thermally_excluded.json').write_text(json.dumps(sorted(blocked),indent=2))
    rng=random.Random(743)
    for rep in range(1,4):
        order=configs[:];rng.shuffle(order)
        for i,c in enumerate(order):
            if (key(c),rep) in done or key(c) in blocked:continue
            case='llm_reuse/'+str(configs.index(c))+f'_r{rep}';remote=REMOTE+'/'+case.replace('/','_')
            llm.shell(p,'mkdir -p '+remote)
            trace=remote+'/traces.jsonl';llm.shell(p,'rm -f '+trace)
            command=llm.benchmark_command(c,trace).replace('/data/local/tmp/libllm_phase_trace.so','/data/local/tmp/libllm_reuse_trace.so').replace('-r 1 ','-r 3 ')
            command+=' > '+remote+'/bench.stdout 2> '+remote+'/bench.stderr'
            r,remote,folder=guarded(p,case,command)
            r.update(kind='llm_reuse',config=c,rep=rep,requests_planned=3)
            output=p.device.shell('cat '+remote+'/bench.stdout',timeout=10)[0]
            errors=p.device.shell('cat '+remote+'/bench.stderr',timeout=10)[0]
            traces=p.device.shell('cat '+trace,timeout=10)[0]
            (folder/'benchmark.stdout').write_text(output);(folder/'benchmark.stderr').write_text(errors);(folder/'traces.jsonl').write_text(traces)
            r['trials']=[json.loads(s) for s in traces.splitlines(keepends=True) if s.startswith('{') and s.endswith('\n')]
            r['incomplete_trace_tail']=bool(traces and not traces.endswith('\n'))
            durations=[(t['token_end_ns'][-1]-t['start_ns'])/1e9 for t in r['trials'] if len(t['token_end_ns'])==c['generated']]
            rows=llm.parse_rows(output);r['native_rows']=rows
            if r['ok']:
                r['ok']=len(durations)==3 and len(rows)==1 and abs(statistics.mean(durations)/(float(rows[0]['avg_ns'])/1e9)-1)<.02
                if r['ok']:
                    r['ok']=int(rows[0]['flash_attn'])==1 and int(rows[0]['n_threads'])==c['threads'] and int(rows[0]['n_gpu_layers'])==c['ngl'] and int(rows[0]['n_ubatch'])==c['ubatch'] and rows[0]['type_k']==c.get('cache_k','f16') and rows[0]['type_v']==c.get('cache_v','f16')
            r['metrics']=dict(request_latency_s=durations,first_request_s=durations[0] if durations else None,later_request_mean_s=statistics.mean(durations[1:]) if len(durations)>1 else None)
            append(dest,r)
            if r['thermal_stop']:blocked.add(key(c))
            elif not r['ok']:raise RuntimeError('Reuse trace validation failed; inspect '+str(folder))
            time.sleep(5)

def reuse_sr(p):
    assets=json.loads((ROOT/'results/lab4_super_resolution/assets.json').read_text())
    settings=[(images,m) for images in (4,16,64) for m in ('cpu1','gpu','npu')]
    dest=BASE/'sr_reuse/raw.jsonl';existing=read(dest);done={(key(r['config']),r['rep']) for r in existing};blocked={key(r['config']) for r in existing if not r['ok']}
    rng=random.Random(744)
    for rep in range(1,4):
        order=settings[:];rng.shuffle(order)
        for images,m in order:
            c=dict(mode='tiles',variant='t128_h0',mapping=m,images_per_batch=images,tag='reuse'+str(images))
            if (key(c),rep) in done or key(c) in blocked:continue
            sr.IMAGES=images;sr.OUT=BASE/'sr_reuse'/str(images);sr.OUT.mkdir(parents=True,exist_ok=True)
            r=sr.measure(p,c,rep,assets);r['kind']='sr_reuse';append(dest,r)
            if not r['ok']:blocked.add(key(c))
    sr.IMAGES=4

def natural_sr(p):
    manifest=json.loads((ROOT/'workloads/6_super_resolution/natural_inputs/manifest.json').read_text())
    dest=BASE/'natural_sr/raw.jsonl';done={(r['input_name'],key(r['config'])) for r in read(dest)}
    settings=[('t128_h0',m) for m in ('cpu1','gpu','npu')]+[(v,'npu') for v in ('t64_h0','t64_h8','t32_h8')]+[('t64_h8','gpu+npu')]
    for image in manifest['images']:
        name=image['name'];sr.WORK=Path('/tmp/lab4_sr_natural')/name
        sr.OUT=BASE/'natural_sr'/name;sr.OUT.mkdir(parents=True,exist_ok=True)
        sr.BOARD='/data/local/tmp/part2_sr_natural';llm.shell(p,'mkdir -p '+sr.BOARD)
        llm.shell(p,'cp /data/local/tmp/part2_sr_sweep/sr_*.dlc /data/local/tmp/part2_sr_sweep/qnn-net-run /data/local/tmp/part2_sr_sweep/lib* /data/local/tmp/part2_sr_sweep/sr_batch_runner '+sr.BOARD+'/')
        for variant in image['variants']:sr.push(sr.WORK/variant['name'],sr.BOARD+'/')
        assets=dict(variants=image['variants'],full_reference_path=str(sr.WORK/'t128_h0/reference.raw'))
        sr.IMAGES=2
        for v,m in settings:
            c=dict(mode='tiles',variant=v,mapping=m,tag=name)
            if (name,key(c)) in done:continue
            r=sr.measure(p,c,1,assets);r.update(kind='natural_sr',input_name=name,input_sha256=image['input_sha256'])
            append(dest,r)
            if not r['ok'] and not r['thermal_stop']:raise RuntimeError('Natural-image numerical check failed')
    sr.IMAGES=4;sr.BOARD='/data/local/tmp/part2_sr_sweep'

def real_text(p):
    prompts=json.loads((ROOT/'scripts/lab4_text_prompts.json').read_text())['prompts']
    configurations=[('cpu',llm.configuration('cpu',4,0,0,32)),('gpu',llm.configuration('gpu',4,4,0,32)),
                    ('npu',llm.configuration('npu',4,16,0,32)),('mixed',llm.configuration('gpu+npu',1,16,0,32)),
                    ('npu_q8',llm.configuration('npu',4,16,0,32))]
    for name,c in configurations:c.update(ubatch=128,cache_k='q8_0' if name=='npu_q8' else 'f16',cache_v='q8_0' if name=='npu_q8' else 'f16')
    dest=BASE/'real_text/raw.jsonl';done={(r['prompt_name'],r['backend_name']) for r in read(dest) if r['ok'] or r['thermal_stop']};blocked=set()
    for prompt in prompts:
        for name,c in configurations:
            if (prompt['name'],name) in done or name in blocked:continue
            case='real_text/'+prompt['name']+'_'+name;remote=REMOTE+'/'+case.replace('/','_')
            folder=BASE/case;folder.mkdir(parents=True,exist_ok=True)
            (folder/'prompt.txt').write_text(prompt['text']);llm.shell(p,'mkdir -p '+remote)
            sr.push(folder/'prompt.txt',remote+'/prompt.txt')
            llm.shell(p,'rm -f '+remote+'/logits.raw '+remote+'/tokens.txt')
            device={'cpu':'none','gpu':'GPUOpenCL','npu':'HTP0','gpu+npu':'GPUOpenCL,HTP0'}[c['engine']]
            env='LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib CDSP_LIBRARY_PATH=./lib LD_PRELOAD=/data/local/tmp/libllm_logits_check.so '
            env+='LLM_LOGITS_FILE='+remote+'/logits.raw LLM_TOKENS_FILE='+remote+'/tokens.txt'
            if 'npu' in c['engine']:env+=' GGML_HEXAGON_DEVICES=HTP0 GGML_HEXAGON_OPPOLL=1'
            command=f'cd {llm.BASE} && exec env {env} ./bin/llama-cli -m {llm.MODEL} -f {remote}/prompt.txt -n 32 -c 1024 --single-turn --no-display-prompt --no-warmup --seed 740 --temp 0 --color off -fa on -b 2048 -ub 128 -ngl {c["ngl"]} -t {c["threads"]} -C {"80" if c["threads"]==1 else "ff"} --cpu-strict 1 --device {device} -ctk {c["cache_k"]} -ctv {c["cache_v"]}'
            if c['split']:command+=' -ts 1,1 -sm layer'
            command+=' > '+remote+'/generated.txt 2> '+remote+'/runtime.stderr'
            r,remote,folder=guarded(p,case,command)
            r.update(kind='real_text',config=c,prompt_name=prompt['name'],backend_name=name,rep=1)
            for source in ('generated.txt','runtime.stderr','tokens.txt'):
                (folder/source).write_text(p.device.shell('cat '+remote+'/'+source,timeout=10)[0])
            if r['ok']:
                sr.run('adb','pull',remote+'/logits.raw',str(folder/'logits.raw'))
                values=np.fromfile(folder/'logits.raw',dtype=np.float32)
                r['ok']=values.size==128256 and bool(np.isfinite(values).all())
                r['vocabulary_size']=int(values.size)
                r['sampled_token_ids']=[int(x) for x in (folder/'tokens.txt').read_text().split()]
                np.savez_compressed(folder/'first_token_logits.npz',logits=values)
                (folder/'logits.raw').unlink()
            append(dest,r)
            if r['thermal_stop']:blocked.add(name)
            elif not r['ok']:raise RuntimeError('Real-text check failed; inspect '+str(folder))
            time.sleep(5)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=('llm-reuse','sr-reuse','natural-sr','real-text'));args=ap.parse_args()
    assert (OUT/'CONFIRMATION_FINISHED').exists(),'Confirmation must finish before another board experiment'
    p=Profiler();assert not llm.shell(p,'pidof llama-bench llama-cli qnn-net-run || true').strip()
    BASE.mkdir(parents=True,exist_ok=True)
    (BASE/'protocol.json').write_text(json.dumps(dict(client_date='2026-12-05',
        llm_reuse='Three back-to-back timed synthetic requests after standard warmup, same loaded model/context; three independently launched processes per eligible setting. Context is cleared between requests.',
        llm_reuse_hypothesis='Short isolated-request rankings may change under repeated use and temperature limits; exclude previously thermally stopped settings from retries.',
        sr_reuse='4,16,64 images per process on whole-image CPU1/GPU/NPU; three process repetitions, randomized order seed744; first graph call excluded only from service/work metrics. As in exploration, one output per worker is retained for checking; cold throughput is not file-to-file application throughput exporting every image.',
        sr_reuse_hypothesis='Graph setup amortization reverses the cold-batch engine ranking as image count grows.',
        natural_images='Three pinned publicly usable photographs, central square crop and bicubic resize to128; compare full and tiled ONNX references and on-board backends. Two identical images per case; correctness diagnostic, not a repeated timing study.',
        real_text='Three fixed prompts, 32 greedy output tokens maximum, seed740, FA on; compare first-step shared-context full-vocabulary logits and sampled token IDs with CPU. Not a standardized quality benchmark or perplexity test.',
        thermal='Start at most38C, stop at65C, independent process-group kill guard plus host backup; restore CPU ceilings after phase.',
        energy='Unmeasured; no verified external supply telemetry.'),indent=2))
    policies=[f'/sys/devices/system/cpu/cpufreq/policy{i}/scaling_max_freq' for i in (0,6)]
    original={s:llm.shell(p,'cat '+s).strip() for s in policies}
    def stop(sig=None,frame=None):
        sr.stop_owned(p);llm.force_stop(p)
        if sig:raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        for s in policies:llm.shell(p,'su 0 sh -c '+shlex.quote('echo 2112000 > '+s))
        phases=[args.phase] if args.phase else ['llm-reuse','sr-reuse','natural-sr','real-text']
        for phase in phases:
            {'llm-reuse':reuse_llm,'sr-reuse':reuse_sr,'natural-sr':natural_sr,'real-text':real_text}[phase](p)
            (BASE/(phase+'_FINISHED')).write_text('finished\n')
    finally:
        stop()
        for s,v in original.items():llm.shell(p,'su 0 sh -c '+shlex.quote('echo '+v+' > '+s))
        restored={s:llm.shell(p,'cat '+s).strip() for s in policies}
        (BASE/'clock_restore.json').write_text(json.dumps(dict(original=original,restored=restored,verified=restored==original),indent=2))

if __name__=='__main__':main()
