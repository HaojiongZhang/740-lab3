"""Short guarded placement diagnostic; its timings are not performance results."""
import json,shlex,sys,threading,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.supplement_lab4 import BASE,ROOT,guarded,llm,sr
from profiler import Profiler

def main():
    p=Profiler();assert not llm.shell(p,'pidof llama-bench llama-cli qnn-net-run || true').strip()
    folder=BASE/'affinity';folder.mkdir(parents=True,exist_ok=True)
    paths=[f'/sys/devices/system/cpu/cpufreq/policy{i}/scaling_max_freq' for i in (0,6)]
    original={s:llm.shell(p,'cat '+s).strip() for s in paths}
    samples=[];stop=threading.Event()
    def observe():
        while not stop.is_set():
            raw=p.device.shell('for p in $(pidof qnn-net-run); do for t in /proc/$p/task/*; do echo THREAD=${t##*/}; cat $t/stat; grep Cpus_allowed_list $t/status; done; done',timeout=5)[0]
            if raw.strip():samples.append(dict(host_time=time.monotonic(),raw=raw))
            stop.wait(.3)
    watcher=threading.Thread(target=observe)
    try:
        for s in paths:llm.shell(p,'su 0 sh -c '+shlex.quote('echo 2112000 > '+s))
        remote='/data/local/tmp/lab4_followup/affinity'
        llm.shell(p,'mkdir -p '+remote)
        original_board='/data/local/tmp/part2_sr_sweep'
        command=f'cd {original_board} && exec env LD_LIBRARY_PATH={original_board} ADSP_LIBRARY_PATH={original_board} taskset 80 ./qnn-net-run --dlc_path sr_128.dlc --backend libQnnCpu.so --input_list t128_h0/inputs_unused.txt --output_dir {remote}/outputs --num_inferences 16 --keep_num_outputs 1 --profiling_level basic --perf_profile balanced --synchronous'
        # A separate input list leaves every benchmark's files unchanged.
        local=folder/'input.txt';local.write_text(original_board+'/t128_h0/tile_0.raw\n');sr.push(local,remote+'/input.txt')
        command=command.replace('t128_h0/inputs_unused.txt',remote+'/input.txt')+' > '+remote+'/qnn.stdout 2> '+remote+'/qnn.stderr'
        watcher.start();r,_,_=guarded(p,'affinity',command)
        r['placement_samples']=samples;r['purpose']='Validate requested core affinity with baseline balanced/synchronous/basic flags; do not include timings in comparisons'
        (folder/'diagnostic.json').write_text(json.dumps(r,indent=2))
    finally:
        stop.set()
        if watcher.is_alive():watcher.join(timeout=6)
        sr.stop_owned(p)
        for s,v in original.items():llm.shell(p,'su 0 sh -c '+shlex.quote('echo '+v+' > '+s))
        restored={s:llm.shell(p,'cat '+s).strip() for s in paths}
        (folder/'clock_restore.json').write_text(json.dumps(dict(original=original,restored=restored,verified=restored==original),indent=2))
    print(json.dumps(dict(ok=r['ok'],thermal_stop=r['thermal_stop'],snapshots=len(samples))))

if __name__=='__main__':main()
