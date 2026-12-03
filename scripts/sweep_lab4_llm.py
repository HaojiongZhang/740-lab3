"""Lab 4 long-context sweep with synchronized on-board timing.

The preload observer timestamps the supplied llama-bench's public calls.
This measures a synthetic prompt followed by decoding in one KV context.
Tokenization, sampling, model load and process setup are outside native latency.
"""

import argparse
import atexit
import csv
import io
import json
import hashlib
import math
import os
import random
import shlex
import signal
import statistics
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profiler import Profiler
from profiler import _default_power_artifact

OUT = Path("results/lab4_llm_long")
MODEL = "/data/local/tmp/gguf/Llama-3.2-1B-Instruct-Q4_0.gguf"
BASE = "/data/local/tmp/llama.cpp"


def configuration(engine, threads, ngl, prompt, generated):
    return dict(engine=engine, threads=threads, ngl=ngl, prompt=prompt,
                generated=generated, flash_attention="on", batch=2048,
                ubatch=512, cpu_cap_khz=2112000, poll="on",
                split="1/1" if engine == "gpu+npu" else None)


def identity(c):
    return json.dumps(c, sort_keys=True)


def settings(mixed, short=False):
    configs = []
    pairs = ((512,64),(64,512)) if short else ((8192,1024),(1024,8192))
    threads_list = (1,4,8) if short else (1,3,5,7,8)
    for prompt, generated in pairs:
        for threads in threads_list:
            configs.append(configuration("cpu", threads, 0, prompt, generated))
            for engine in ("gpu", "npu"):
                for ngl in ((4,16) if short else (4,8,12,16,99)):
                    configs.append(configuration(engine, threads, ngl, prompt, generated))
            if mixed:
                for ngl in ((4,16) if short else (8,99)):
                    configs.append(configuration("gpu+npu", threads, ngl, prompt, generated))
    return configs


def fine_settings():
    configs = []
    for engine,threads,ngl,prompt,generated in (
        ('npu',4,16,512,64), ('npu',8,4,512,64),
        ('gpu+npu',4,16,64,512), ('gpu+npu',1,16,64,512)):
        for ubatch in ((512,128) if prompt==512 else (64,16)):
            for cache in ('f16','q8_0'):
                c = configuration(engine,threads,ngl,prompt,generated)
                c.update(ubatch=ubatch,cache_k=cache,cache_v=cache)
                configs.append(c)
    return configs


def shell(p, cmd, timeout=30):
    for attempt in range(3):
        out, err, rc = p.device.shell(cmd, timeout=timeout)
        if not rc:
            return out
        transient = rc == 124 or any(s in err.lower() for s in ("closed","offline","connection"))
        if not transient or attempt == 2:
            raise RuntimeError(f"{cmd}: {err or out}")
        time.sleep(1)


def temperature(p):
    for attempt in range(3):
        result = p._thermal.read()
        if result:
            return result
        if attempt < 2:
            time.sleep(0.1)
    # A powered-down accelerator sensor can make cat return nonzero even when
    # other sensors returned valid values. Preserve their maximum without
    # assigning potentially shifted lines to sensor names.
    paths = p._thermal._paths or []
    raw, _, _ = p.device.shell("cat "+" ".join(paths),timeout=10)
    values = [int(v)/1000 for v in raw.split() if v.lstrip("-").isdigit()
              and -40000 < int(v) < 200000]
    if values:
        return {"available_sensor_max":max(values)}
    raise RuntimeError("Missing temperature telemetry after three reads")


def parse_rows(out):
    lines = out.splitlines()
    start = next((i for i, line in enumerate(lines) if "avg_ts" in line), None)
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:])))) if start is not None else []


def benchmark_command(c, trace):
    device = {"cpu": "none", "gpu": "GPUOpenCL", "npu": "HTP0",
              "gpu+npu": "GPUOpenCL/HTP0"}[c["engine"]]
    env = ("LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib CDSP_LIBRARY_PATH=./lib "
           "LD_PRELOAD=/data/local/tmp/libllm_phase_trace.so "
           f"LLM_TRACE_FILE={trace} LLM_TRACE_TOKENS={c['generated']}")
    if "npu" in c["engine"]:
        env += " GGML_HEXAGON_DEVICES=HTP0 GGML_HEXAGON_OPPOLL=1"
    mask = "80" if c["threads"] == 1 else "ff"
    args = (f"-m {MODEL} -p 0 -n 0 -pg {c['prompt']},{c['generated']} "
            f"-ngl {c['ngl']} -t {c['threads']} -r 1 -o csv -fa on "
            f"-b {c['batch']} -ub {c['ubatch']} --device {device} "
            f"-C {mask} --cpu-strict 1")
    if c["split"]:
        args += f" -ts {c['split']} -sm layer"
    if 'cache_k' in c:
        args += f" -ctk {c['cache_k']} -ctv {c['cache_v']}"
    return f"cd {BASE} && exec env {env} ./bin/llama-bench {args}"


def force_stop(p):
    """SIGTERM can be ignored by the executable. Escalate directly to SIGKILL."""
    pids = p.device.shell("pidof llama-bench",timeout=5)[0].split()
    for pid in pids:
        if pid.isdigit():
            p.device.shell("su 0 kill -KILL "+pid,timeout=5)


def measure_energy(p, timing, skip_capture_reason=None):
    """Use the supplied estimator's validated-length whole-board power window.

    Request energy is the estimated steady-workload power times that request's
    native latency. This is modeled energy, not a supply-meter measurement.
    """
    c = timing["config"]
    artifact = _default_power_artifact()
    result = dict(config=c,rep=timing["rep"],available=False,power_w=None,
                  energy_j=None,quality="modeled_ballpark",
                  boundary="HDK_12V_supply_input",method="provided_power_estimator",
                  artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                  power_capture_rep=timing["rep"],reused_power_estimate=False,
                  timestamp=time.time())
    if skip_capture_reason:
        result["reason"] = skip_capture_reason
    elif c["engine"] not in ("cpu","gpu"):
        result["reason"] = "Provided SM8850 model has no calibrated NPU/Hexagon term"
    else:
        if shell(p,"pidof llama-bench llama-cli || true").strip():
            raise RuntimeError("Another LLM process is active before energy capture")
        while max(temperature(p).values()) > 38:
            time.sleep(10)
        digest = hashlib.sha256((identity(c)+str(timing["rep"])).encode()).hexdigest()[:14]
        folder = OUT/"power"/digest
        folder.mkdir(parents=True,exist_ok=True)
        guard = f"/data/local/tmp/llm-energy-{digest}.guard"
        trace = f"/data/local/tmp/llm-energy-{digest}.trace"
        shell(p,"rm -f "+shlex.quote(guard))
        latency = timing["metrics"]["latency_s"]
        # Later iterations can be much faster than a first timed request.
        # Keep the resident benchmark alive until the provided power runner
        # closes its window; finally force_stop() reaps the remaining work.
        repeats = max(1000,math.ceil(70/latency)+2)
        workload = benchmark_command(c,trace).replace(" -r 1 ",f" -r {repeats} ")
        job = folder/"workload.sh"
        supervised = "sh /data/local/tmp/llm_supervise.sh "+" ".join(map(shlex.quote,[
            guard,"65000"," ".join(p._thermal._paths),workload]))
        job.write_text("#!/system/bin/sh\n"+supervised+"\n")
        remote = f"/data/local/tmp/llm-energy-{digest}.sh"
        subprocess.run(["adb","push",str(job),remote],check=True,capture_output=True)
        args = [sys.executable,"scripts/power_run.py","--cmd","sh "+remote,
                "--engine",c["engine"],"--label","llm_"+digest,
                "--seconds","35","--artifact",str(artifact),
                "--out",str(folder),"--json"]
        try:
            trial = subprocess.run(args,capture_output=True,text=True,timeout=180)
            (folder/"runner.stdout").write_text(trial.stdout)
            (folder/"runner.stderr").write_text(trial.stderr)
            try:
                estimate = json.loads(trial.stdout)
            except ValueError:
                estimate = {}
            result["estimate"] = estimate
            watts = estimate.get("power_w")
            if watts is not None:
                result.update(available=True,power_w=float(watts),
                              energy_j=float(watts)*latency,
                              reason=None,window_s=35,
                              warnings=estimate.get("warnings",[]))
            else:
                result["reason"] = estimate.get("reason") or trial.stderr[-1200:] or "Provided estimator returned no power estimate"
        except subprocess.TimeoutExpired:
            result["reason"] = "Provided power capture timed out"
        finally:
            force_stop(p)
        guard_log = p.device.shell("cat "+guard,timeout=5)[0].strip()
        result["guard_log"] = guard_log
        if guard_log.startswith("STOP"):
            result.update(available=False,power_w=None,energy_j=None,
                          reason="35-second model capture exceeded thermal limit or lost sensor telemetry")
    with (OUT/"energy.jsonl").open("a") as f:
        result["completed_timestamp"] = time.time()
        result["capture_wall_s"] = result["completed_timestamp"]-result["timestamp"]
        f.write(json.dumps(result)+"\n")
        f.flush()
    print("ENERGY "+json.dumps({k:v for k,v in result.items() if k!="estimate"}),flush=True)
    return result


def measure(p, c, rep, validation=False):
    preparation_start = time.monotonic()
    if shell(p, "pidof llama-bench llama-cli || true").strip():
        raise RuntimeError("Another LLM process is active")
    initial = temperature(p)
    while max(initial.values()) > 38:
        print(f"Cooling {max(initial.values()):.1f} C", flush=True)
        time.sleep(10)
        if (OUT/"STOP").exists():
            raise KeyboardInterrupt
        initial = temperature(p)
    trace_path = f"/data/local/tmp/llm-trace-{os.getpid()}.json"
    guard_path = f"/data/local/tmp/llm-guard-{os.getpid()}.log"
    shell(p, "rm -f "+shlex.quote(trace_path))
    shell(p, "rm -f "+shlex.quote(guard_path))
    benchmark = benchmark_command(c, trace_path)
    cmd = "sh /data/local/tmp/llm_supervise.sh "+" ".join(map(shlex.quote,[
        guard_path,"65000"," ".join(p._thermal._paths),benchmark]))
    start = time.monotonic()
    samples = [dict(t_s=0, sensors=initial)]
    thermal_stop = False
    telemetry_failure = False
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(p.device.shell, cmd, timeout=1800)
        try:
            while True:
                try:
                    stdout, stderr, rc = job.result(timeout=0.4)
                    break
                except TimeoutError:
                    try:
                        temps = temperature(p)
                    except RuntimeError:
                        telemetry_failure = True
                        force_stop(p)
                        stdout, stderr, rc = job.result(timeout=10)
                        break
                    samples.append(dict(t_s=time.monotonic()-start, sensors=temps))
                    thermal_stop = max(temps.values()) >= 65
                    if thermal_stop or (OUT/"STOP").exists():
                        force_stop(p)
                        stdout, stderr, rc = job.result(timeout=10)
                        break
        except BaseException:
            force_stop(p)
            raise
    host_s = time.monotonic()-start
    try:
        samples.append(dict(t_s=host_s, sensors=temperature(p)))
    except RuntimeError:
        telemetry_failure = True
    rows = parse_rows(stdout)
    guard_log = p.device.shell("cat "+guard_path,timeout=5)[0].strip()
    thermal_stop = thermal_stop or guard_log.startswith("STOP")
    if guard_log.startswith("STOP"):
        value = next((s.split("=")[1] for s in guard_log.split() if s.startswith("max_millic=")),None)
        if value is not None:
            samples.append(dict(t_s=None,source="board_watchdog",
                                sensors={"watchdog_max":int(value)/1000}))
    trace = {}
    trace_read_errors = []
    for attempt in range(3):
        raw_trace, trace_err, trace_rc = p.device.shell("cat "+trace_path, timeout=10)
        try:
            trace = json.loads(raw_trace)
            if not trace_rc and trace:
                break
        except ValueError:
            trace = {}
        trace_read_errors.append(dict(rc=trace_rc, stderr=trace_err))
        time.sleep(.25)
    errors = []
    if rc or thermal_stop or len(rows) != 1:
        errors.append("thermal_stop" if thermal_stop else "backend_failed")
    if telemetry_failure and not thermal_stop:
        errors.append("telemetry_failure")
    token_ends = trace.get("token_end_ns", [])
    if len(token_ends) != c["generated"] or not trace.get("start_ns"):
        errors.append("invalid_trace")
    if rows and (int(rows[0]["flash_attn"]) != 1 or
                 int(rows[0]["n_prompt"]) != c["prompt"] or
                 int(rows[0]["n_gen"]) != c["generated"]):
        errors.append("configuration_mismatch")
    if len(rows)==1:
        expected = {'n_threads':c['threads'],'n_gpu_layers':c['ngl'],
                    'n_batch':c['batch'],'n_ubatch':c['ubatch']}
        if any(int(rows[0][k])!=v for k,v in expected.items()) or \
           rows[0]['type_k']!=c.get('cache_k','f16') or \
           rows[0]['type_v']!=c.get('cache_v','f16'):
            errors.append('configuration_mismatch')
    metrics = {}
    if not errors:
        begin, pp_end = trace["start_ns"], trace["prefill_end_ns"]
        tg_begin = trace["decode_start_ns"]
        end = token_ends[-1]
        metrics = dict(
            latency_s=float(rows[0]["avg_ns"])/1e9,
            trace_latency_s=(end-begin)/1e9,
            prefill_s=(pp_end-begin)/1e9,
            decode_s=(end-tg_begin)/1e9,
            first_decode_completion_s=(token_ends[0]-begin)/1e9,
            prefill_tokens_s=c["prompt"]/((pp_end-begin)/1e9),
            decode_tokens_s=c["generated"]/((end-tg_begin)/1e9),
            energy_j=None,
        )
        gaps = [(b-a)/1e6 for a,b in zip(token_ends, token_ends[1:])]
        metrics["mean_itl_ms"] = statistics.mean(gaps)
        metrics["p95_itl_ms"] = sorted(gaps)[min(len(gaps)-1,int(.95*len(gaps)))]
        if abs(metrics["trace_latency_s"]/metrics["latency_s"]-1) > .02:
            errors.append("trace_clock_mismatch")
    record = dict(config=c, rep=rep, validation=validation, ok=not errors,
                  errors=errors, thermal_stop=thermal_stop, metrics=metrics,
                  thermal_limit_c=65,
                  guard_log=guard_log,
                  host_telemetry_interrupted=telemetry_failure,
                  host_wall_s=host_s, rows=rows, trace=trace,
                  trace_read_errors=trace_read_errors,
                  controller_pid=os.getpid(),pre_dispatch_s=start-preparation_start,
                  temperatures=samples, command=cmd, stdout=stdout, stderr=stderr,
                  timestamp=time.time(),
                  energy_status="unavailable: no validated supply energy measurement")
    with (OUT/"raw.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")
        f.flush()
    fields = list(c) + ["rep","validation","ok","errors","latency_s",
                       "prefill_tokens_s","decode_tokens_s","mean_itl_ms",
                       "p95_itl_ms","energy_j","host_wall_s","peak_c"]
    with (OUT/"measurements.csv").open("a",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(dict(c, **metrics, rep=rep, validation=validation,
                             ok=not errors, errors=";".join(errors),
                             host_wall_s=host_s,
                             peak_c=max(max(s["sensors"].values()) for s in samples)))
        f.flush()
    (OUT/"status.json").write_text(json.dumps(
        dict(last_config=c,last_rep=rep,ok=not errors,errors=errors,
             metrics=metrics,timestamp=time.time()),indent=2))
    print(json.dumps(dict(config=c,rep=rep,ok=not errors,errors=errors,
                          metrics=metrics,peak_c=max(max(s["sensors"].values()) for s in samples))),flush=True)
    if (OUT/"STOP").exists():
        raise KeyboardInterrupt
    time.sleep(5)
    return record


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate",action="store_true")
    ap.add_argument("--rounds",type=int,default=3)
    ap.add_argument("--include-mixed",action="store_true")
    ap.add_argument("--profile",choices=("long","short","fine"),default="long")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--energy",action="store_true")
    ap.add_argument("--energy-only",action="store_true")
    ap.add_argument("--max-energy",type=int,default=0)
    a = ap.parse_args()
    OUT = a.output or Path("results/lab4_llm_"+a.profile)
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"STOP").exists():
        raise SystemExit("STOP file exists")
    p = Profiler()
    policies = [f"/sys/devices/system/cpu/cpufreq/policy{i}/" for i in (0,6)]
    original = {path:int(shell(p,"cat "+path+"scaling_max_freq")) for path in policies}
    (OUT/"cpu_clock_backup.json").write_text(json.dumps(original,indent=2))
    def restore():
        for path, value in original.items():
            p.device.shell("su 0 sh -c "+shlex.quote(f"echo {value} > {path}scaling_max_freq"))
    atexit.register(restore)
    def interrupt(signum,frame):
        force_stop(p)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    for path in policies:
        shell(p,"su 0 sh -c "+shlex.quote(f"echo 2112000 > {path}scaling_max_freq"))
        assert int(shell(p,"cat "+path+"scaling_max_freq")) == 2112000
    if a.validate:
        for e in ("cpu","gpu","npu","gpu+npu"):
            measure(p,configuration(e,3,0 if e=="cpu" else 99,32,8),1,True)
        return
    configs = fine_settings() if a.profile=='fine' else settings(a.include_mixed,a.profile=="short")
    (OUT/"matrix.json").write_text(json.dumps(configs,indent=2))
    previous = [json.loads(s) for s in (OUT/"raw.jsonl").read_text().splitlines()] if (OUT/"raw.jsonl").exists() else []
    done = {(identity(r["config"]),r["rep"]) for r in previous if r["ok"] and not r["validation"]}
    timing_records = {(identity(r["config"]),r["rep"]):r for r in previous if r["ok"] and not r["validation"]}
    energy_path = OUT/"energy.jsonl"
    energy_rows = [json.loads(s) for s in energy_path.read_text().splitlines()] if energy_path.exists() else []
    energy_done = {(identity(r["config"]),r["rep"]) for r in energy_rows
                   if r.get("available") or "npu" in r["config"]["engine"]
                   or r.get("guard_log","").startswith("STOP")
                   or "thermal" in (r.get("reason") or "").lower()
                   or "out_of_distribution" in (r.get("reason") or "").lower()}
    power_by_config = {}
    for energy_row in energy_rows:
        if energy_row.get("available"):
            power_by_config.setdefault(identity(energy_row["config"]),energy_row)
    energy_thermal_limited = {identity(r["config"]) for r in energy_rows
                              if r.get("guard_log","").startswith("STOP")}
    energy_count = 0
    thermal_limited = {identity(r["config"]) for r in previous
                       if r["thermal_stop"] and not r["validation"]
                       and (r.get("thermal_limit_c") == 65 or
                            max(max(s["sensors"].values()) for s in r["temperatures"]) >= 65)}
    thermal_limited.intersection_update(identity(c) for c in configs)
    backend_failed = {identity(r['config']) for r in previous
                      if a.profile=='fine' and not r.get('validation')
                      and 'backend_failed' in r['errors'] and not r['thermal_stop']}
    rng = random.Random(740)
    for rep in range(1,a.rounds+1):
        order = configs[:]
        rng.shuffle(order)
        if a.profile == "short" and rep == 1:
            # Measure representative engines and CPU thread counts early to
            # estimate the full sweep duration from actual short-run timings.
            def calibration_priority(c):
                if c["engine"] == "cpu":
                    return 0
                if c["threads"] == 4 and c["ngl"] in (8,99):
                    return 1
                return 2
            order.sort(key=calibration_priority)
        for c in order:
            if identity(c) in thermal_limited or identity(c) in backend_failed:
                continue
            run_key = (identity(c),rep)
            if run_key not in done and not a.energy_only:
                result = measure(p,c,rep)
                if result["thermal_stop"]:
                    thermal_limited.add(identity(c))
                elif not result["ok"]:
                    if a.profile=='fine' and 'backend_failed' in result['errors'] and 'telemetry_failure' not in result['errors']:
                        backend_failed.add(identity(c))
                        print('CONFIGURATION_UNAVAILABLE '+identity(c),flush=True)
                    else:
                        raise RuntimeError("Nonthermal measurement failure; inspect saved diagnostics")
                else:
                    timing_records[run_key] = result
            if (a.energy or a.energy_only) and run_key in timing_records and run_key not in energy_done:
                skip_reason = ("35-second power window previously exceeded the thermal limit"
                               if identity(c) in energy_thermal_limited else None)
                if identity(c) in power_by_config:
                    source = power_by_config[identity(c)]
                    energy_result = dict(source,rep=rep,
                        power_capture_rep=source.get("power_capture_rep",source["rep"]),
                        reused_power_estimate=True,timestamp=time.time(),
                        energy_j=source["power_w"]*timing_records[run_key]["metrics"]["latency_s"])
                    with energy_path.open("a") as f:
                        f.write(json.dumps(energy_result)+"\n")
                    print("ENERGY_REUSED "+json.dumps(dict(config=c,rep=rep,energy_j=energy_result["energy_j"])),flush=True)
                else:
                    energy_result = measure_energy(p,timing_records[run_key],skip_reason)
                    if energy_result.get("available"):
                        power_by_config[identity(c)] = energy_result
                if energy_result.get("guard_log","").startswith("STOP"):
                    energy_thermal_limited.add(identity(c))
                energy_done.add(run_key)
                energy_count += 1
                if a.max_energy and energy_count >= a.max_energy:
                    return
    (OUT/"SWEEP_FINISHED").write_text(
        f"{len(configs)} configurations scheduled; {len(thermal_limited)} thermally limited; {len(backend_failed)} backend failures\n")


if __name__ == "__main__":
    main()
