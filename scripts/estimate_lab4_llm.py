"""Estimate remaining short-sweep time from observed processes and cooldowns."""

import datetime
import argparse
import json
import statistics
import re
import time
from collections import defaultdict
from pathlib import Path

OUT = Path("results/lab4_llm_short")


def key(c):
    return json.dumps(c, sort_keys=True)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=OUT)
    OUT = ap.parse_args().output
    records = []
    for line in (OUT/"raw.jsonl").open():
        if line.endswith("\n"):
            r = json.loads(line)
            if not r["validation"]:
                records.append(r)
    matrix = json.loads((OUT/"matrix.json").read_text())
    completed = defaultdict(set)
    limited = set()
    observed = defaultdict(list)
    config_by_key = {}
    for r in records:
        k = key(r["config"])
        config_by_key[k] = r["config"]
        if r["ok"]:
            completed[k].add(r["rep"])
            observed[k].append(r["host_wall_s"])
        if r["thermal_stop"] or ('backend_failed' in r.get('errors',[]) and not r['ok']):
            limited.add(k)
    means = {k: statistics.mean(v) for k,v in observed.items()}
    gaps = [5+r["pre_dispatch_s"] for r in records if "pre_dispatch_s" in r]
    for a,b in zip(records,records[1:]):
        if "pre_dispatch_s" in b:
            continue
        a_id = re.search(r"llm-trace-(\d+)",a["command"])
        b_id = re.search(r"llm-trace-(\d+)",b["command"])
        if a_id and b_id and a_id[1] == b_id[1]:
            gaps.append(max(5,b["timestamp"]-a["timestamp"]-b["host_wall_s"]))
    overhead = statistics.mean(gaps) if gaps else 10
    fallback = statistics.mean(means.values()) if means else 20
    remaining_s = 0
    remaining_runs = 0
    for c in matrix:
        k = key(c)
        if k in limited:
            continue
        count = max(0,3-len(completed[k]))
        if not count:
            continue
        if k in means:
            duration = means[k]
        else:
            candidates = []
            for candidate, duration_s in means.items():
                other = config_by_key[candidate]
                if other["engine"] != c["engine"] or other["prompt"] != c["prompt"]:
                    continue
                distance = (2*abs(min(c["ngl"],17)-min(other["ngl"],17))/17
                            + abs(c["threads"]-other["threads"])/8)
                candidates.append((distance,duration_s))
            nearest = sorted(candidates)[:3]
            duration = (sum(t/(d+.1) for d,t in nearest)/sum(1/(d+.1) for d,t in nearest)
                        if nearest else fallback)
        remaining_s += count*(duration+overhead)
        remaining_runs += count
    energy_path = OUT/"energy.jsonl"
    energy_rows = [json.loads(s) for s in energy_path.read_text().splitlines()] if energy_path.exists() else []
    energy_configs = {key(e["config"]) for e in energy_rows if e.get("available")}
    energy_limited = {key(e["config"]) for e in energy_rows if e.get("guard_log","").startswith("STOP")}
    pending_energy = sum(
        key(c) not in energy_configs
        for c in matrix if c["engine"] in ("cpu","gpu") and key(c) not in limited|energy_limited)
    captured = [e["capture_wall_s"] for e in energy_rows
                if e.get("available") and e.get("capture_wall_s")]
    energy_window_s = statistics.mean(captured) if captured else 55
    if energy_rows:
        remaining_s += pending_energy*energy_window_s
    # The in-flight attempt is counted as a complete future attempt, so this
    # deliberately overestimates remaining time by up to one run.
    now = time.time()
    finish = datetime.datetime.fromtimestamp(now+remaining_s,datetime.timezone.utc)
    result = dict(
        accepted_runs=sum(len(completed[key(c)]) for c in matrix),
        thermal_limited_configurations=sum(key(c) in limited for c in matrix),
        remaining_planned_runs=remaining_runs,
        remaining_potential_energy_windows=pending_energy,
        observed_mean_inter_run_overhead_s=overhead,
        estimated_remaining_minutes=remaining_s/60,
        rough_range_minutes=[remaining_s*.7/60,remaining_s*1.4/60],
        estimated_finish_utc=finish.isoformat(timespec="minutes"),
        observed_engine_shape_groups=len({(r["config"]["engine"],r["config"]["prompt"]) for r in records if r["ok"]}),
        scope="Remaining scheduled timing repetitions and any already-requested energy windows.",
        caveat="Heuristic from nearest observed settings and measured cooldown gaps; additional thermal exclusions can reduce the time."
    )
    (OUT/"estimate.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
