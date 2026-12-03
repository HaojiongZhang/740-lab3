"""Read-only contextual telemetry for LLM profiling.

These fields are NOT a complete roofline: busy time and bandwidth votes are
not executed operations or measured DRAM bytes. All raw values are retained.
"""
import json
import shlex
import threading
import time
from pathlib import Path

READS = {
    'board_uptime': '/proc/uptime',
    'cpu0_khz': '/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq',
    'cpu6_khz': '/sys/devices/system/cpu/cpufreq/policy6/scaling_cur_freq',
    'gpu_hz': '/sys/class/kgsl/kgsl-3d0/gpuclk',
    'gpu_busy_raw': '/sys/class/kgsl/kgsl-3d0/gpubusy',
    'gpu_thermal_level': '/sys/class/kgsl/kgsl-3d0/thermal_pwrlevel',
    'cdsp_stats': '/sys/kernel/debug/sysmon_subsystem_stats/master_cdsp_stats',
}


class RooflineTelemetry:
    """Opt-in sampler; attach to a future fine sweep without changing its load.

    Sampling brackets are saved so coarse sysfs reads cannot be mistaken for
    exact per-op or per-phase measurements. gpubusy is system-wide and reading
    it can reset its accounting window; never run a second reader concurrently.
    """
    def __init__(self,profiler,output,interval=.2):
        self.profiler = profiler
        self.output = Path(output)
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None

    def snapshot(self):
        script = '\n'.join(f"echo __FIELD__{name}; cat {shlex.quote(path)}; echo __RC__$?" for name,path in READS.items())
        begin = time.monotonic_ns()
        out,err,rc = self.profiler.device.shell('su 0 sh -c '+shlex.quote(script),timeout=5)
        end = time.monotonic_ns()
        return dict(host_begin_ns=begin,host_end_ns=end,stdout=out,stderr=err,rc=rc,
                    scope='System-wide context, not DRAM-byte or operation counters')

    def __enter__(self):
        self.output.parent.mkdir(parents=True,exist_ok=True)
        def sample():
            with self.output.open('a') as f:
                while not self.stop_event.is_set():
                    try:
                        record = self.snapshot()
                    except Exception as exc:
                        record = dict(error=str(exc),host_ns=time.monotonic_ns())
                    f.write(json.dumps(record)+'\n')
                    f.flush()
                    self.stop_event.wait(self.interval)
        self.thread = threading.Thread(target=sample,daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop_event.set()
        self.thread.join(timeout=8)
        if self.thread.is_alive():
            raise RuntimeError('Telemetry sampler did not finish within its timeout')


def hexagon_profile_command(command,mode=2):
    """Extra diagnostic pass: profiler logging changes timing; keep it separate."""
    if mode not in (1,2):
        raise ValueError('Supported probe modes are basic=1 and PMU=2')
    if 'exec env ' not in command:
        raise ValueError('Expected the supplied sweep command layout')
    return command.replace('exec env ',f'exec env GGML_HEXAGON_PROFILE={mode} ',1)+' -v'
