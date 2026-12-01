#!/usr/bin/env python3
"""Summarize two-stream six-model benchmark logs (standard library only)."""
from pathlib import Path
import csv, re, statistics
ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "results" / "six_model_three_scenarios" / "logs"
OUT_DIR = LOG_DIR.parent
PATTERN = re.compile(r"SUMMARY\|model=([^|]+)\|scene=([^|]+)\|frames=(\d+)\|avg_fps=([0-9.]+)\|mean_inference_ms=([0-9.]+)\|mean_pipeline_ms=([0-9.]+)\|p95_pipeline_ms=([0-9.]+)")
rows, failures = [], []
for path in sorted(LOG_DIR.glob("*.log")):
    match = PATTERN.search(path.read_text(encoding="utf-8", errors="replace"))
    parts = path.stem.split("__")
    trial = int(parts[-1].replace("trial", "")) if len(parts) == 3 else 0
    if not match:
        failures.append({"log": path.name, "reason": "SUMMARY line not found"}); continue
    model, scene, frames, fps, infer, pipe, p95 = match.groups()
    rows.append({"model": model, "scenario": scene, "trial": trial, "frames": int(frames),
                 "avg_pipeline_fps": float(fps), "mean_inference_ms": float(infer),
                 "mean_pipeline_ms_per_frame": float(pipe), "p95_pipeline_ms": float(p95), "log_file": path.name})
OUT_DIR.mkdir(parents=True, exist_ok=True)
fields = ["model","scenario","trial","frames","avg_pipeline_fps","mean_inference_ms","mean_pipeline_ms_per_frame","p95_pipeline_ms","log_file"]
with (OUT_DIR / "run_level_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
groups={}
for r in rows: groups.setdefault((r["model"],r["scenario"]),[]).append(r)
summary=[]
for (model,scene),g in sorted(groups.items()):
    def avg(k): return statistics.mean(x[k] for x in g)
    def sd(k): return statistics.stdev(x[k] for x in g) if len(g)>1 else 0.0
    summary.append({"model":model,"scenario":scene,"successful_trials":len(g),
                    "mean_fps":round(avg("avg_pipeline_fps"),3),"sd_fps":round(sd("avg_pipeline_fps"),3),
                    "mean_inference_ms":round(avg("mean_inference_ms"),3),"sd_inference_ms":round(sd("mean_inference_ms"),3),
                    "mean_pipeline_ms":round(avg("mean_pipeline_ms_per_frame"),3),
                    "mean_p95_pipeline_ms":round(avg("p95_pipeline_ms"),3)})
summary_fields=["model","scenario","successful_trials","mean_fps","sd_fps","mean_inference_ms","sd_inference_ms","mean_pipeline_ms","mean_p95_pipeline_ms"]
with (OUT_DIR / "model_scenario_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=summary_fields); w.writeheader(); w.writerows(summary)
with (OUT_DIR / "log_parse_failures.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=["log","reason"]); w.writeheader(); w.writerows(failures)
print(f"Parsed {len(rows)} successful runs; {len(failures)} logs need review.")
print(f"Run-level: {OUT_DIR / 'run_level_results.csv'}")
print(f"Summary:   {OUT_DIR / 'model_scenario_summary.csv'}")
for r in summary:
    print(f"{r['model']:22s} {r['scenario']:10s} FPS={r['mean_fps']:7.2f}  inference={r['mean_inference_ms']:7.2f} ms  pipeline={r['mean_pipeline_ms']:7.2f} ms")
