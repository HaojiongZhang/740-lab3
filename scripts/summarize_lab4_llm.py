"""Summarize complete, validated sweep records and identify Pareto frontiers.

Energy is required for the requested three-metric ranking. When unavailable,
only a separately named throughput/latency frontier is produced.
"""

import csv
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/lab4_llm_long"


def stats(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    return dict(mean=mean, n=len(values), sd=sd,
                cov_pct=100*sd/mean if sd is not None and mean else None)


def dominates(a, b, energy):
    av = [a["decode_tokens_s_mean"], -a["latency_s_mean"]]
    bv = [b["decode_tokens_s_mean"], -b["latency_s_mean"]]
    if energy:
        av.append(-a["energy_j_mean"])
        bv.append(-b["energy_j_mean"])
    return all(x >= y for x,y in zip(av,bv)) and any(x > y for x,y in zip(av,bv))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=OUT)
    OUT = ap.parse_args().output
    matrix = json.loads((OUT/"matrix.json").read_text()) if (OUT/"matrix.json").exists() else []
    protocol = json.loads((OUT/'protocol.json').read_text()) if (OUT/'protocol.json').exists() else {}
    target_keys = {json.dumps(c,sort_keys=True) for c in matrix}
    energy = {}
    energy_path = OUT/"energy.jsonl"
    if energy_path.exists():
        for line in energy_path.open():
            if line.endswith("\n"):
                e = json.loads(line)
                energy[(json.dumps(e["config"],sort_keys=True),e["rep"])] = e
    accepted = {}
    thermal_stops = 0
    with (OUT/"raw.jsonl").open() as f:
        for line in f:
            if not line.endswith("\n"):
                continue  # The runner may still be appending this record.
            r = json.loads(line)
            if r["validation"]:
                continue
            if json.dumps(r["config"],sort_keys=True) not in target_keys:
                continue
            thermal_stops += bool(r["thermal_stop"])
            if r["ok"]:
                run_key = (json.dumps(r["config"],sort_keys=True),r["rep"])
                metrics = dict(r["metrics"])
                estimate = energy.get(run_key,{})
                if estimate.get("available"):
                    metrics["energy_j"] = estimate["energy_j"]
                accepted[run_key] = dict(
                    config=r["config"], metrics=metrics, rep=r["rep"],
                    energy=estimate,
                    peak_temperature_c=max(max(s["sensors"].values()) for s in r["temperatures"]))
    groups = defaultdict(list)
    for (c,rep),r in accepted.items():
        groups[c].append(r)
    rows = []
    for c, runs in groups.items():
        row = json.loads(c)
        row["repetitions"] = len(runs)
        row["power_captures"] = len({r["energy"].get("power_capture_rep",r["energy"].get("rep"))
                                    for r in runs if r["energy"].get("available")})
        row["energy_status"] = (
            "not_requested" if protocol.get('energy_requested') is False
            else "estimated_board_energy" if all(r["energy"].get("available") for r in runs)
            else "unsupported_NPU_model" if "npu" in row["engine"]
            else "thermal_power_window_unavailable" if any("thermal" in (r["energy"].get("reason") or "").lower() for r in runs)
            else "capture_unavailable" if all(r["energy"] for r in runs)
            else "pending_capture")
        for metric in ("latency_s","prefill_tokens_s","decode_tokens_s",
                       "first_decode_completion_s","mean_itl_ms","p95_itl_ms","energy_j"):
            values = [r["metrics"].get(metric) for r in runs]
            valid = [x for x in values if x is not None]
            for name,value in (stats(valid).items() if valid else {"mean":None,"n":0,"sd":None,"cov_pct":None}.items()):
                row[f"{metric}_{name}"] = value
        row["peak_temperature_c"] = max(r["peak_temperature_c"] for r in runs)
        rows.append(row)
    if rows:
        with (OUT/"summary.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    frontiers = {}
    shapes = sorted({(c["prompt"],c["generated"]) for c in matrix})
    for shape in shapes:
        candidates = [r for r in rows if (r["prompt"],r["generated"]) == shape and r["repetitions"] >= 3]
        energy_candidates = [r for r in candidates if r["energy_j_n"] == r["repetitions"]]
        energy_complete = bool(candidates) and len(energy_candidates) == len(candidates)
        frontier = [a for a in candidates if not any(dominates(b,a,False) for b in candidates)]
        key = f"p{shape[0]}_n{shape[1]}"
        frontiers[key] = dict(
            completed_configurations=len(candidates),
            throughput_latency_frontier=frontier,
            three_metric_frontier=([a for a in candidates if not any(dominates(b,a,True) for b in candidates)] if energy_complete else None),
            three_metric_frontier_supported_subset=[a for a in energy_candidates if not any(dominates(b,a,True) for b in energy_candidates)],
            three_metric_ranking_status="available" if energy_complete else "Global ranking unavailable where provided energy model is unsupported or captures are missing",
        )
        frontiers[key]["placement_family_frontiers"] = {}
        for engine in sorted({r["engine"] for r in candidates}):
            family = [r for r in candidates if r["engine"] == engine]
            frontiers[key]["placement_family_frontiers"][engine] = [
                a for a in family if not any(dominates(b,a,False) for b in family)]
        if candidates:
            qmax = max(r["decode_tokens_s_mean"] for r in candidates)
            lmin = min(r["latency_s_mean"] for r in candidates)
            emin = min(r["energy_j_mean"] for r in energy_candidates) if energy_candidates else None
            for r in candidates:
                r["throughput_latency_score"] = math.sqrt(r["decode_tokens_s_mean"]/qmax*lmin/r["latency_s_mean"])
                r["three_metric_score"] = ((r["decode_tokens_s_mean"]/qmax*lmin/r["latency_s_mean"]*emin/r["energy_j_mean"])**(1/3) if r in energy_candidates else None)
    (OUT/"pareto.json").write_text(json.dumps(frontiers,indent=2))
    paired = defaultdict(dict)
    config_fields = [k for k in matrix[0] if k not in ("prompt","generated")] if matrix else []
    for row in rows:
        if row["repetitions"] >= 3:
            c = {k:row[k] for k in config_fields}
            paired[json.dumps(c,sort_keys=True)][(row["prompt"],row["generated"])] = row
    two_metric = []
    three_metric = []
    for c, points in paired.items():
        if set(points) != set(shapes):
            continue
        two_score = math.prod(r["throughput_latency_score"] for r in points.values())**(1/len(shapes))
        two_metric.append(dict(config=json.loads(c),score=two_score))
        if all(r.get("three_metric_score") is not None for r in points.values()):
            score = math.prod(r["three_metric_score"] for r in points.values())**(1/len(shapes))
            three_metric.append(dict(config=json.loads(c),score=score))
    two_metric.sort(key=lambda r:r["score"],reverse=True)
    three_metric.sort(key=lambda r:r["score"],reverse=True)
    global_three = ((OUT/"SWEEP_FINISHED").exists() and bool(two_metric)
                    and len(two_metric)==len(three_metric))
    (OUT/"ranking.json").write_text(json.dumps(dict(
        metric_weights="Equal, using the geometric mean of normalized metrics",
        workload_weights="Equal geometric mean across both prompt/generation pairs",
        throughput_latency_ranking=two_metric,
        three_metric_ranking_supported_subset=three_metric,
        global_three_metric_ranking_available=global_three,
        global_three_metric_winner=three_metric[0] if global_three else None,
        limitation=('Energy was not requested for this sweep.' if protocol.get('energy_requested') is False else "Provided NPU energy model is unavailable; shared per-configuration power captures do not measure power variation across requests.")
    ),indent=2))
    status = dict(planned_configurations=len(matrix), planned_runs=len(matrix)*3,
                  accepted_runs=len(accepted), completed_configurations=sum(r["repetitions"]>=3 for r in rows),
                  thermal_stops=thermal_stops,
                  energy_estimates=sum(bool(e.get("available")) for (k,rep),e in energy.items() if k in target_keys),
                  power_capture_configurations=len({k for (k,rep),e in energy.items() if k in target_keys and e.get("available")}),
                  energy_status=('Not requested: throughput and latency only' if protocol.get('energy_requested') is False else "Provided model estimates where supported; NPU energy unavailable"),
                  frontier_status="Descriptive frontiers of configuration means; comparisons require repeated measurements")
    (OUT/"progress.json").write_text(json.dumps(status,indent=2))
    print(json.dumps(status))


if __name__ == "__main__":
    main()
