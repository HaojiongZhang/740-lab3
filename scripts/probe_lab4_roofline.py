"""Verify readable telemetry and optionally a tiny guarded NPU PMU dispatch.

Never launches the 48-run sweep. Records raw evidence including failed probes.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from profiler import Profiler
import sweep_lab4_llm as sweep
from llm_roofline_telemetry import RooflineTelemetry,hexagon_profile_command


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--active',action='store_true',help='One tiny guarded NPU diagnostic, not the sweep')
    ap.add_argument('--engine',choices=('npu','gpu+npu'),default='npu')
    args = ap.parse_args()
    out = Path('results/lab4_llm_roofline_probe')
    out.mkdir(parents=True,exist_ok=True)
    p = Profiler()
    results = []
    def capture(name,cmd):
        stdout,stderr,rc = p.device.shell(cmd,timeout=20)
        results.append(dict(name=name,command=cmd,stdout=stdout,stderr=stderr,rc=rc))
        (out/'capabilities_raw.json').write_text(json.dumps(results,indent=2))
        print(json.dumps(dict(name=name,rc=rc,stdout=stdout[:1800],stderr=stderr[:500])),flush=True)
    capture('pmu_sources','ls /sys/bus/event_source/devices')
    capture('llcc_schema','su 0 sh -c '+shlex.quote('cat /sys/bus/event_source/devices/llcc-pmu/type; ls /sys/bus/event_source/devices/llcc-pmu/format /sys/bus/event_source/devices/llcc-pmu/events'))
    capture('cpu_cache_line_bytes','cat /sys/devices/system/cpu/cpu0/cache/index2/coherency_line_size')
    capture('cpu_counter_probe','su 0 simpleperf stat --csv -e cpu-cycles,instructions,raw-l2d-cache-refill,raw-l2d-cache-wb,raw-vfp-spec,raw-stall-backend-mem -- /system/bin/dd if=/dev/zero of=/dev/null bs=1048576 count=128')
    capture('llcc_named_probe','su 0 simpleperf stat --csv -a -e llcc-pmu/event=0x1000/ --duration 0.1')
    sampler = RooflineTelemetry(p,out/'idle_telemetry.jsonl')
    idle = sampler.snapshot()
    (out/'idle_snapshot.json').write_text(json.dumps(idle,indent=2))
    if not args.active:
        return
    if p.device.shell('pidof llama-bench')[0].strip():
        raise RuntimeError('An existing benchmark is running')
    policies = [f'/sys/devices/system/cpu/cpufreq/policy{i}/scaling_max_freq' for i in (0,6)]
    original = {path:sweep.shell(p,'cat '+path).strip() for path in policies}
    (out/'original_clocks.json').write_text(json.dumps(original,indent=2))
    try:
        for path in policies:
            sweep.shell(p,'su 0 sh -c '+shlex.quote('echo 2112000 > '+path))
        original_command = sweep.benchmark_command
        sweep.benchmark_command = lambda c,t:hexagon_profile_command(original_command(c,t),2)
        sweep.OUT = out
        with RooflineTelemetry(p,out/(args.engine+'_active_telemetry.jsonl')):
            result = sweep.measure(p,sweep.configuration(args.engine,4,16,32,8),1,True)
        raw = result['stdout']+'\n'+result['stderr']
        lines = [line for line in raw.splitlines() if 'profile-op' in line]
        pmu = [line for line in lines if 'pmu [' in line]
        report = dict(probe_ok=result['ok'],thermal_stop=result['thermal_stop'],
                      profile_op_lines=len(lines),pmu_lines=len(pmu),sample=pmu[:4],
                      caveat='Per-op cycles/PMU words do not imply measured FLOPs or board DRAM bytes; event semantics and phase attribution require validation.')
        (out/(args.engine+'_profile_check.json')).write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)
    finally:
        sweep.force_stop(p)
        for path,v in original.items():
            sweep.shell(p,'su 0 sh -c '+shlex.quote('echo '+v+' > '+path))
        capture('restored_clocks','cat '+' '.join(policies))


if __name__=='__main__':
    main()
