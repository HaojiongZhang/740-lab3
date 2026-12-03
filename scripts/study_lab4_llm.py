"""Paced, resumable Lab 4 Part 1 measurements using the supplied llama-bench.

Run inside the lab container. Each configuration is a separate process, as in
the supplied bench.py. Raw stdout, stderr, temperatures and commands are saved
after every attempt. Summary statistics use independent process repetitions.
"""

import argparse
import atexit
import csv
import io
import json
import random
import shlex
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profiler import Profiler

ROOT = "/data/local/tmp/llama.cpp"
MODEL = "/data/local/tmp/gguf/Llama-3.2-1B-Instruct-Q4_0.gguf"
OUT = Path("results/lab4_llm")


def config(engine, threads=6, ngl=99, prompt=128, tokens=32, poll="on", depth=0):
    return dict(engine=engine, threads=threads, ngl=0 if engine == "cpu" else ngl,
                prompt=prompt, tokens=tokens, poll=poll if engine == "npu" else "na",
                depth=depth, cpu_cap_khz=2112000)


def key(c):
    return json.dumps(c, sort_keys=True)


def configurations(part):
    if part == "pilot":
        return [config("cpu", threads=1), config("gpu"), config("npu")]
    if part == "mapping":
        return ([config("cpu", threads=t) for t in (1, 2, 4, 6, 8)]
                + [config("gpu", ngl=n) for n in (4, 8, 12, 16, 99)]
                + [config("npu", ngl=n) for n in (4, 8, 12, 16, 99)]
                + [config("npu", poll="off")])
    if part == "length":
        return [config(e, threads=4 if e == "cpu" else 6, prompt=p, tokens=n)
                for e in ("cpu", "gpu", "npu")
                for p, n in ((32, 32), (512, 32), (128, 128))]
    if part == "context":
        return [config(e, threads=4 if e == "cpu" else 6, prompt=0,
                       tokens=32, depth=d)
                for e in ("cpu", "gpu", "npu") for d in (128, 512)]
    if part == "combined":
        return [dict(config(e, threads=4 if e == "cpu" else 6), combined=True)
                for e in ("cpu", "gpu", "npu")]
    raise ValueError(part)


def command(c):
    device = {"cpu": "none", "gpu": "GPUOpenCL", "npu": "HTP0"}[c["engine"]]
    env = "LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib CDSP_LIBRARY_PATH=./lib"
    if c["engine"] == "npu":
        env += " GGML_HEXAGON_DEVICES=HTP0 GGML_HEXAGON_OPPOLL=" + ("1" if c["poll"] == "on" else "0")
    test = f"-pg {c['prompt']},{c['tokens']} -p 0 -n 0" if c.get("combined") else f"-p {c['prompt']} -n {c['tokens']}"
    return (f"cd {ROOT} && {env} ./bin/llama-bench -m {shlex.quote(MODEL)} "
            f"{test} -d {c['depth']} "
            f"-ngl {c['ngl']} -t {c['threads']} -r 1 -o csv "
            f"--device {device} -ub 512 -C {'80' if c['engine'] == 'cpu' and c['threads'] == 1 else 'ff'} --cpu-strict 1")


def parse_csv(stdout):
    lines = stdout.splitlines()
    start = next((i for i, line in enumerate(lines) if "avg_ts" in line), None)
    if start is None:
        return []
    return list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def temperatures(p):
    readings = p._thermal.read()
    if not readings:
        raise RuntimeError("Temperature telemetry unavailable")
    return readings


def run(p, c, rep, part):
    started = time.monotonic()
    before = temperatures(p)
    while max(before.values()) > 38:
        print(f"Cooling, hottest {max(before.values()):.1f} C", flush=True)
        time.sleep(10)
        before = temperatures(p)
    samples = [dict(elapsed_s=0, sensors=before)]
    cmd = command(c)
    begin = time.monotonic()
    stopped = False
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(p.device.shell, cmd, timeout=600)
        while True:
            try:
                stdout, stderr, rc = job.result(timeout=0.4)
                break
            except TimeoutError:
                t = temperatures(p)
                samples.append(dict(elapsed_s=time.monotonic()-begin, sensors=t))
                if max(t.values()) >= 58:
                    p.device.shell("kill -TERM $(pidof llama-bench)", timeout=10)
                    stopped = True
                    stdout, stderr, rc = job.result(timeout=30)
                    break
    after = temperatures(p)
    samples.append(dict(elapsed_s=time.monotonic()-begin, sensors=after))
    rows = parse_csv(stdout)
    valid = rc == 0 and bool(rows) and not stopped
    record = dict(config=c, rep=rep, part=part, command=cmd, ok=valid,
                  thermal_stop=stopped, returncode=rc, rows=rows,
                  host_wall_s=time.monotonic()-begin,
                  cooldown_s=begin-started, temperatures=samples,
                  stdout=stdout, stderr=stderr, timestamp=time.time())
    with (OUT/"raw.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")
        f.flush()
    with (OUT/"measurements.csv").open("a", newline="") as f:
        fields = ["engine", "threads", "ngl", "prompt", "tokens", "poll", "depth", "cpu_cap_khz", "rep", "phase", "tokens_s", "native_s", "host_wall_s", "peak_c", "ok"]
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        for row in rows:
            writer.writerow(dict({k:v for k,v in c.items() if k != "combined"}, rep=rep,
                phase="combined" if int(row["n_prompt"]) and int(row["n_gen"]) else ("prefill" if int(row["n_prompt"]) else "decode"),
                tokens_s=row["avg_ts"], native_s=float(row["avg_ns"])/1e9,
                host_wall_s=record["host_wall_s"], ok=valid,
                peak_c=max(max(x["sensors"].values()) for x in samples)))
    print(json.dumps(dict(config=c, rep=rep, ok=valid, thermal_stop=stopped,
                          rate=[r.get("avg_ts") for r in rows],
                          wall_s=round(record["host_wall_s"],2),
                          peak_c=max(max(x["sensors"].values()) for x in samples))), flush=True)
    time.sleep(5)
    return valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("pilot", "mapping", "length", "context", "combined"))
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    previous = [json.loads(s) for s in (OUT/"raw.jsonl").read_text().splitlines()] if (OUT/"raw.jsonl").exists() else []
    done = {(key(r["config"]), r["rep"]) for r in previous if r["ok"]}
    p = Profiler()
    policies = ("/sys/devices/system/cpu/cpufreq/policy0/", "/sys/devices/system/cpu/cpufreq/policy6/")
    original = {}
    for policy in policies:
        value, error, rc = p.device.shell("cat "+policy+"scaling_max_freq")
        if rc:
            raise RuntimeError(error)
        original[policy] = int(value)
    def restore():
        for policy, value in original.items():
            p.device.shell("su 0 sh -c "+shlex.quote(f"echo {value} > {policy}scaling_max_freq"))
    atexit.register(restore)
    (OUT/"cpu_clock_backup.json").write_text(json.dumps(original, indent=2))
    for policy in policies:
        _, error, rc = p.device.shell("su 0 sh -c "+shlex.quote(f"echo 2112000 > {policy}scaling_max_freq"))
        value, _, _ = p.device.shell("cat "+policy+"scaling_max_freq")
        if rc or int(value) != 2112000:
            raise RuntimeError("Could not apply CPU ceiling: "+error)
    rng = random.Random(740)
    for rep in range(1, a.rounds+1):
        order = configurations(a.part)
        rng.shuffle(order)
        for c in order:
            if (key(c),rep) in done:
                continue
            if not run(p,c,rep,a.part):
                raise SystemExit("Attempt failed. Saved raw output and stopped for inspection.")


if __name__ == "__main__":
    main()
