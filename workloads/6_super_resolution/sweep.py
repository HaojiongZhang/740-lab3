"""Paced Part 2 sweep: actual tile concurrency and real split-stage handoffs."""
import argparse
import os
import csv
import io
import json
import random
import shlex
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,TimeoutError
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from profiler import Profiler
from scripts.sweep_lab4_llm import shell,temperature
from prepare_sweep import quality

OUT = ROOT/'results/lab4_super_resolution'
WORK = Path('/tmp/lab4_sr_sweep')
BOARD = '/data/local/tmp/part2_sr_sweep'
VIEWER = '/opt/qcom/aistack/qairt/2.40.0.251030/bin/x86_64-linux-clang/qnn-profile-viewer'
IMAGES = 4
ACTIVE = None


def configs():
    rows = []
    for core,halo in ((128,0),(64,0),(64,8),(32,0),(32,8)):
        for mapping in ('cpu1','gpu','npu')+(() if core==128 else ('cpu4',)):
            rows.append(dict(mode='tiles',variant=f't{core}_h{halo}',mapping=mapping))
    rows.append(dict(mode='tiles',variant='t32_h8',mapping='cpu8'))
    for mapping in ('cpu+gpu','cpu+npu','gpu+npu','cpu+gpu+npu'):
        rows.append(dict(mode='tiles',variant='t64_h8',mapping=mapping))
    for a in ('cpu','gpu','npu'):
        for b in ('cpu','gpu','npu'):
            rows.append(dict(mode='split',variant='t128_h0',mapping=a+'>'+b))
    assert len(rows)==33
    return rows


def run(*args):
    return subprocess.run(args,check=True,capture_output=True,text=True)


def push(path,dest):
    run('adb','push',str(path),dest)


def stop_owned(p):
    if ACTIVE:
        pid = p.device.shell('cat '+ACTIVE,timeout=5)[0].strip()
        if pid.isdigit():
            p.device.shell('su 0 sh -c '+shlex.quote('kill -KILL -'+pid+'; kill -KILL '+pid),timeout=5)


def deploy(p,assets):
    ndk=Path(os.environ.get('ANDROID_NDK_ROOT',os.environ.get('ANDROID_NDK_HOME',str(ROOT/'.toolchain/android-ndk-r27d'))))
    candidates=list(ndk.glob('toolchains/llvm/prebuilt/linux-*/bin/aarch64-linux-android31-clang'))
    if not candidates:
        candidates=list(Path('/opt').glob('**/bin/aarch64-linux-android31-clang'))
    if not candidates:raise SystemExit('Android NDK API 31 compiler required; set ANDROID_NDK_ROOT')
    subprocess.run([str(candidates[0]),'-O2','-Wall','-Wextra',str(HERE/'sr_batch_runner.c'),'-o','/tmp/sr_batch_runner'],check=True)
    for name in ('sr_supervise.sh','sr_thermal_guard.sh'):
        push(HERE/name,'/data/local/tmp/'+name)
    shell(p,'mkdir -p '+BOARD)
    for name in ('qnn-net-run','libQnnCpu.so','libQnnGpu.so','libQnnHtp.so',
                 'libQnnHtpPrepare.so','libQnnHtpV81Stub.so','libQnnSystem.so','libQnnHtpV81Skel.so'):
        shell(p,'cp /data/local/tmp/part2_sr_probe/'+name+' '+BOARD+'/'+name)
    for model in list(assets['models'].values())+[assets['trunk'],assets['tail']]:
        push(model['path'],BOARD+'/')
    push(WORK/'parent.raw',BOARD+'/parent.raw')
    for v in assets['variants']:
        push(WORK/v['name'],BOARD+'/'+v['name'])
    push('/tmp/sr_batch_runner',BOARD+'/sr_batch_runner')
    shell(p,'chmod 755 '+BOARD+'/sr_batch_runner '+BOARD+'/qnn-net-run')


def qnn(engine,mask,model,inputlist,dest,count,keep):
    lib = dict(cpu='libQnnCpu.so',gpu='libQnnGpu.so',npu='libQnnHtp.so')[engine]
    return (f'env LD_LIBRARY_PATH={BOARD} ADSP_LIBRARY_PATH={BOARD} taskset {mask} {BOARD}/qnn-net-run '
            f'--dlc_path {BOARD}/{model} --backend {lib} --input_list {inputlist} '
            f'--output_dir {dest} --num_inferences {count} --keep_num_outputs {keep} '
            f'--profiling_level basic --perf_profile balanced --synchronous '
            f'> {dest}.stdout 2> {dest}.stderr')


def workers_for(mapping):
    if mapping=='cpu1': return [('cpu','80')]
    if mapping=='cpu4': return [('cpu',f'{1<<i:x}') for i in (4,5,6,7)]
    if mapping=='cpu8': return [('cpu',f'{1<<i:x}') for i in range(8)]
    return [(e,dict(cpu='80',gpu='3',npu='c')[e]) for e in mapping.split('+')]


def profile(p,remote,local,expected,start_ns,end_ns):
    paths = shell(p,'ls '+remote+'/qnn-profiling-data*.log').split()
    if len(paths)!=1:
        raise RuntimeError(f'Unexpected profile logs: {paths}')
    run('adb','pull',paths[0],str(local.with_suffix('.log')))
    result = run(VIEWER,'--input_log',str(local.with_suffix('.log')),'--output',str(local.with_suffix('.csv')))
    local.with_suffix('.viewer.txt').write_text(result.stdout)
    text = local.with_suffix('.csv').read_text()
    lines = text.splitlines()
    index = next(i for i,s in enumerate(lines) if s.startswith('Msg Timestamp,'))
    rows = [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(io.StringIO('\n'.join(lines[index:])))]
    spans = []
    setup = {}
    for r in rows:
        if r['Timing Source']!='NETRUN' or r['Event Level']!='ROOT':
            continue
        if r['Unit of Measurement']!='US':
            continue
        duration_ns = int(round(float(r['Time'])*1000))
        if r['Message']=='EXECUTE':
            end = int(round(float(r['Msg Timestamp'])*1000))
            spans.append(dict(start_ns=end-duration_ns,end_ns=end,duration_ns=duration_ns))
        elif r['Message'] in ('INIT','COMPOSE GRAPHS','FINALIZE','DE-INIT'):
            setup[r['Message']] = setup.get(r['Message'],0)+duration_ns/1e9
    spans.sort(key=lambda r:r['end_ns'])
    if len(spans)!=expected:
        raise RuntimeError(f'Expected {expected} execution spans, got {len(spans)}')
    aligned = all(s['start_ns']>=start_ns-2000000 and s['end_ns']<=end_ns+2000000 for s in spans)
    if not aligned:
        raise RuntimeError('QNN profiling timestamps do not align with the monotonic batch clock')
    return dict(executions=spans,setup_s=setup,clock_alignment_verified=True)


def pull_image(p,remote,index,local,size):
    names = shell(p,f'ls {remote}/Result_{index}/*.raw').split()
    if len(names)!=1:
        raise RuntimeError('Expected one output image: '+str(names))
    run('adb','pull',names[0],str(local))
    a = np.fromfile(local,dtype=np.float32)
    if a.size!=3*size*size or not np.isfinite(a).all():
        raise RuntimeError('Wrong output shape or nonfinite output')
    return a.reshape(1,3,size,size)


def measure(p,c,rep,assets,validation=False):
    global ACTIVE
    key = c['mode']+'_'+c['variant']+'_'+c['mapping'].replace('>','_to_').replace('+','_')+f'_r{rep}'
    if c.get('tag'):key=c['tag']+'_'+key
    if validation: key += '_validation'
    local = OUT/'runs'/key
    local.mkdir(parents=True,exist_ok=True)
    remote = BOARD+'/'+key
    shell(p,'mkdir -p '+remote)
    commands=[]; assignments=[]; phase_specs=[]
    variant = next(v for v in assets['variants'] if v['name']==c['variant'])
    if c['mode']=='tiles':
        workers=workers_for(c['mapping'])
        for i,(engine,mask) in enumerate(workers):
            ids=list(range(i,len(variant['tiles']),len(workers)))
            if not ids: raise RuntimeError('Inactive worker in requested mapping')
            path=local/f'inputs_{i}.txt'
            path.write_text(''.join(f'{BOARD}/{c["variant"]}/tile_{k}.raw\n' for k in ids))
            push(path,remote+'/'+path.name)
            dest=remote+f'/w{i}'
            commands.append(qnn(engine,mask,f'sr_{variant["input_size"]}.dlc',remote+'/'+path.name,dest,len(ids)*IMAGES,len(ids)))
            assignments.append(dict(engine=engine,mask=mask,tile_ids=ids,output=dest))
            phase_specs.append((dest,local/f'w{i}',len(ids)*IMAGES,len(ids)))
    else:
        a,b=c['mapping'].split('>')
        first=local/'trunk_inputs.txt';first.write_text(BOARD+'/parent.raw\n')
        second=local/'tail_inputs.txt'
        second.write_text(''.join(f'{assets["split_tensor"]}:={remote}/trunk/Result_{i}/{assets["split_tensor"]}.raw image:={BOARD}/parent.raw\n' for i in range(IMAGES)))
        push(first,remote+'/'+first.name);push(second,remote+'/'+second.name)
        masks=dict(cpu='80',gpu='3',npu='c')
        command_a=qnn(a,masks[a],'trunk.dlc',remote+'/'+first.name,remote+'/trunk',IMAGES,IMAGES)
        command_b=qnn(b,masks[b],'tail.dlc',remote+'/'+second.name,remote+'/tail',IMAGES,1)
        commands=[command_a+' && '+command_b]
        assignments=[dict(engine=a,mask=masks[a],stage='trunk'),dict(engine=b,mask=masks[b],stage='tail')]
        phase_specs=[(remote+'/trunk',local/'trunk',IMAGES,1),(remote+'/tail',local/'tail',IMAGES,1)]
    initial=temperature(p)
    while max(initial.values())>38:
        print('COOLING',max(initial.values()),flush=True)
        time.sleep(5);initial=temperature(p)
    ACTIVE=remote+'/coordinator.pid'
    guard=remote+'/guard.log'
    batch='cd '+BOARD+' && echo $$ > '+ACTIVE+' && exec ./sr_batch_runner 90 '+' '.join(map(shlex.quote,commands))
    command='sh /data/local/tmp/sr_supervise.sh '+' '.join(map(shlex.quote,[guard,'65000',' '.join(p._thermal._paths),batch]))
    samples=[initial];start=time.monotonic();stopped=False
    with ThreadPoolExecutor(max_workers=1) as pool:
        job=pool.submit(p.device.shell,command,timeout=120)
        try:
            while True:
                try:
                    stdout,stderr,rc=job.result(timeout=.4);break
                except TimeoutError:
                    t=temperature(p);samples.append(t)
                    if max(t.values())>=65 or time.monotonic()-start>100:
                        stopped=True;stop_owned(p);stdout,stderr,rc=job.result(timeout=10);break
        except BaseException:
            stop_owned(p);raise
    wall_host=time.monotonic()-start
    guard_log=p.device.shell('cat '+guard,timeout=5)[0]
    stopped=stopped or guard_log.startswith('STOP')
    (local/'coordinator.stdout').write_text(stdout);(local/'coordinator.stderr').write_text(stderr)
    r=dict(config=c,rep=rep,validation=validation,ok=False,thermal_stop=stopped,guard_log=guard_log,
           temperatures=samples,peak_c=max(max(t.values()) for t in samples),host_wall_s=wall_host,
           assignments=assignments,commands=commands,timestamp=time.time())
    for spec in phase_specs:
        for ext in ('stdout','stderr'):
            raw=p.device.shell('cat '+spec[0]+'.'+ext,timeout=10)[0]
            (spec[1].with_suffix('.'+ext)).write_text(raw)
    if rc or stopped:
        r['errors']=['thermal_stop' if stopped else 'backend_failure']
    else:
        timer=json.loads(next(s for s in stdout.splitlines() if s.startswith('{')))
        if any(timer['exit_codes']):raise RuntimeError('Worker failed despite successful coordinator')
        r['timer']=timer
        profiles=[]
        for dest,path,count,per_image in phase_specs:
            pr=profile(p,dest,path,count,timer['start_ns'],timer['end_ns'])
            pr['executions_per_image']=per_image;profiles.append(pr)
        r['profiles']=profiles
        image_spans=[]
        for img in range(1,IMAGES):
            spans=[s for pr in profiles for s in pr['executions'][img*pr['executions_per_image']:(img+1)*pr['executions_per_image']]]
            image_spans.append(dict(start_ns=min(s['start_ns'] for s in spans),end_ns=max(s['end_ns'] for s in spans)))
        lat=[(s['end_ns']-s['start_ns'])/1e9 for s in image_spans]
        warm_window=(max(s['end_ns'] for s in image_spans)-min(s['start_ns'] for s in image_spans))/1e9
        cold=timer['batch_wall_ns']/1e9
        r['metrics']=dict(batch_wall_s=cold,cold_images_s=IMAGES/cold,warm_latency_s=statistics.mean(lat),
                          warm_latency_samples_s=lat,warm_images_s=(IMAGES-1)/warm_window,
                          warm_graph_work_s=sum(s['duration_ns'] for pr in profiles for s in pr['executions'][pr['executions_per_image']:])/1e9/(IMAGES-1))
        if c['mode']=='tiles':
            assembled=np.empty((1,3,512,512),dtype=np.float32)
            for wi,worker in enumerate(assignments):
                for j,index in enumerate(worker['tile_ids']):
                    tile=variant['tiles'][index]
                    pred=pull_image(p,worker['output'],j,local/'check_output.raw',tile['size']*4)
                    dx,dy=(tile['x']-tile['x0'])*4,(tile['y']-tile['y0'])*4
                    x,y,k=tile['x']*4,tile['y']*4,tile['core']*4
                    assembled[:,:,y:y+k,x:x+k]=pred[:,:,dy:dy+k,dx:dx+k]
            expected=np.fromfile(WORK/c['variant']/'reference.raw',dtype=np.float32).reshape(1,3,512,512)
        else:
            assembled=pull_image(p,remote+'/tail',0,local/'check_output.raw',512)
            expected=np.fromfile(assets.get('full_reference_path',HERE/'reference.raw'),dtype=np.float32).reshape(1,3,512,512)
        check=quality(assembled,expected)
        full=np.fromfile(assets.get('full_reference_path',HERE/'reference.raw'),dtype=np.float32).reshape(1,3,512,512)
        fidelity=quality(assembled,full)
        r['backend_check']=check;r['fidelity_to_whole']=fidelity
        r['quality_budget_met']=bool(fidelity['psnr_db'] is None or fidelity['psnr_db']>=40)
        r['ok']=bool(check['relative_l2']<=.01 and (check['psnr_db'] is None or check['psnr_db']>=40))
        r['errors']=[] if r['ok'] else ['numerical_check_failed']
        # Keep compact checksums, not hundreds of duplicated output tensors.
        import hashlib
        r['assembled_sha256']=hashlib.sha256(assembled.tobytes()).hexdigest()
        (local/'check_output.raw').unlink(missing_ok=True)
    ACTIVE=None
    with (OUT/'raw.jsonl').open('a') as f:f.write(json.dumps(r)+'\n');f.flush()
    (OUT/'status.json').write_text(json.dumps(r,indent=2))
    print(json.dumps({k:r[k] for k in ('config','rep','ok','thermal_stop','peak_c','errors')} | {'metrics':r.get('metrics',{})}),flush=True)
    time.sleep(5)
    return r


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--no-deploy',action='store_true')
    ap.add_argument('--baseline-only',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    assets=json.loads((OUT/'assets.json').read_text())
    p=Profiler()
    if p.device.shell('pidof qnn-net-run llama-bench')[0].strip():
        raise RuntimeError('Another benchmark is running')
    if not args.no_deploy:deploy(p,assets)
    policies=[f'/sys/devices/system/cpu/cpufreq/policy{i}/scaling_max_freq' for i in (0,6)]
    original={path:shell(p,'cat '+path).strip() for path in policies}
    (OUT/'clock_backup.json').write_text(json.dumps(original,indent=2))
    def interrupt(sig,frame):stop_owned(p);raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        for path in policies:shell(p,'su 0 sh -c '+shlex.quote('echo 2112000 > '+path))
        matrix=configs();(OUT/'matrix.json').write_text(json.dumps(matrix,indent=2))
        if args.baseline_only:matrix=[c for c in matrix if c['mode']=='tiles' and c['variant']=='t128_h0']
        if args.pilot:
            measure(p,matrix[0],0,assets,True);return
        prior=[json.loads(s) for s in (OUT/'raw.jsonl').read_text().splitlines()] if (OUT/'raw.jsonl').exists() else []
        key=lambda c:json.dumps(c,sort_keys=True)
        done={(key(r['config']),r['rep']) for r in prior if r['ok'] and not r['validation']}
        blocked={key(r['config']) for r in prior if not r['ok'] and not r['validation']}
        rng=random.Random(740)
        for rep in (1,2,3):
            order=matrix[:];rng.shuffle(order)
            for c in order:
                if key(c) in blocked or (key(c),rep) in done:continue
                r=measure(p,c,rep,assets)
                if not r['ok']:blocked.add(key(c))
        if not args.baseline_only:
            (OUT/'SWEEP_FINISHED').write_text(f'{len(matrix)} settings scheduled; {len(blocked)} settings with a failed or stopped attempt\n')
    finally:
        stop_owned(p)
        for path,v in original.items():shell(p,'su 0 sh -c '+shlex.quote('echo '+v+' > '+path))
        restored={path:shell(p,'cat '+path).strip() for path in policies}
        (OUT/'clock_restore.json').write_text(json.dumps(dict(original=original,restored=restored,verified=restored==original),indent=2))


if __name__=='__main__':
    main()
