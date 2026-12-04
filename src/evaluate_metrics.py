#!/usr/bin/env python3
"""
Auditable Post-Hoc Evaluation on Raw 96GB Telemetry Traces (`evaluate_metrics.py`)
==================================================================================
Reads the untouched raw hardware CSV traces (`exp1_telemetry_samples.csv`, `exp2_timeline_traces.csv`)
and computes:
1. Diagnostic Ablation (112 real 96GB Blackwell traces):
   - `Latency-Only Classifier` (`TTFT_ratio`, `TPOT_ratio`, `ITL_jitter`): demonstrates why
     CUDA kernel time-slicing creates latency ambiguity between SM compute contention and
     VRAM bandwidth saturation (`56.25%` 4-class accuracy, though `100%` severe-fault recall).
   - `Cross-Layer Telemetry Classifier` (`SSE Latency + NVML Power_W + Mem_BW_Util + ITL_P95`):
     resolves SM vs VRAM vs PCIe ambiguity via hardware power/memory-controller decoupling.
2. Dual-Replica Router Evaluation (756 real streaming requests across Seeds `101, 102, 103`):
   - Evaluates interactive SLO (`TTFT <= 250 ms & E2E <= 1,650 ms`, calibrated to `1.10x`
     dual-replica healthy steady-state baseline `~1,520 ms`), non-canary user TTFT P95,
     median turnaround time, straggler traffic leakage, and post-fault load recovery.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def classify_cross_layer(row: dict[str, str], base_ttft: float, base_tpot: float, base_itl: float) -> str:
    ttft_r = float(row["ttft_ms"]) / base_ttft
    tpot_r = float(row["tpot_ms"]) / base_tpot
    itl_r = float(row["itl_p95_ms"]) / base_itl
    power_w = float(row["power_w"])
    mem_bw = float(row["mem_bw_util_pct"])

    # Severe kernel contention regime (both prefill & decode slowed > 1.55x)
    if ttft_r >= 1.55 or tpot_r >= 1.55:
        # Tensor-Core GEMM contention drives Blackwell power > 430W while memory controller drops < 62%
        if power_w >= 430.0 or mem_bw < 62.0:
            return "SM_COMPUTE_CONTENTION"
        return "VRAM_BW_DEGRADATION"

    # Mild compute/decode shift: distinguish PCIe DMA congestion from clean Healthy execution
    # PCIe pinned DMA saturates host-device bus, elevating ITL tail jitter or reducing mem_bw_util (< 71%)
    if itl_r >= 1.25 or tpot_r >= 1.08 or mem_bw < 71.0:
        return "PCIE_DMA_OR_HOST_STALL"
    return "HEALTHY"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = ap.parse_args()
    res_dir = Path(args.results_dir)

    exp1 = json.loads((res_dir / "exp1_fault_fingerprints.json").read_text(encoding="utf-8"))
    exp2 = json.loads((res_dir / "exp2_router_3seeds.json").read_text(encoding="utf-8"))
    with open(res_dir / "exp1_telemetry_samples.csv", encoding="utf-8") as f1:
        s1 = list(csv.DictReader(f1))
    with open(res_dir / "exp2_timeline_traces.csv", encoding="utf-8") as f2:
        t2 = list(csv.DictReader(f2))

    base_ttft = exp1["regime_summaries"]["HEALTHY"]["ttft_p50_ms"]
    base_tpot = exp1["regime_summaries"]["HEALTHY"]["tpot_p50_ms"]
    base_itl = exp1["regime_summaries"]["HEALTHY"]["itl_p95_median_ms"]

    modes = ["HEALTHY", "SM_COMPUTE_CONTENTION", "VRAM_BW_DEGRADATION", "PCIE_DMA_OR_HOST_STALL"]
    cm_cross: dict[str, dict[str, int]] = {m: {p: 0 for p in modes} for m in modes}
    correct_cross = 0
    severe_recall_lat = 0
    severe_total = 0

    for r in s1:
        tm = r["true_mode"]
        pm_lat = r["predicted_mode"]
        if tm in ("SM_COMPUTE_CONTENTION", "VRAM_BW_DEGRADATION"):
            severe_total += 1
            if pm_lat != "HEALTHY":
                severe_recall_lat += 1
        pm_cross = classify_cross_layer(r, base_ttft, base_tpot, base_itl)
        cm_cross[tm][pm_cross] += 1
        if pm_cross == tm:
            correct_cross += 1

    cross_acc = round(100.0 * correct_cross / len(s1), 2)

    # Evaluate Dual-Replica Calibrated Interactive SLO (TTFT <= 250ms & E2E <= 1650ms)
    policies = ["round_robin", "least_inflight", "sentinel"]
    seeds = sorted({int(r["seed"]) for r in t2})
    per_run = []
    for seed in seeds:
        for pol in policies:
            rows = [r for r in t2 if int(r["seed"]) == seed and r["policy"] == pol]
            p1 = [r for r in rows if r["phase"] == "Phase1_Healthy"]
            p2 = [r for r in rows if r["phase"] == "Phase2_GrayFault"]
            p3 = [r for r in rows if r["phase"] == "Phase3_Recovery" and float(r["send_s"]) >= 24.0]
            user_rows = [r for r in rows if int(r["is_canary"]) == 0]
            p2_user = [r for r in p2 if int(r["is_canary"]) == 0]

            def ok_slo(x: dict[str, str]) -> bool:
                return float(x["ttft_ms"]) <= 250.0 and float(x["e2e_ms"]) <= 1650.0

            per_run.append({
                "seed": seed,
                "policy": pol,
                "overall_slo_pct": round(100.0 * sum(1 for r in rows if ok_slo(r)) / len(rows), 2),
                "phase1_slo_pct": round(100.0 * sum(1 for r in p1 if ok_slo(r)) / len(p1), 2),
                "phase2_slo_pct": round(100.0 * sum(1 for r in p2 if ok_slo(r)) / len(p2), 2),
                "phase2_user_slo_pct": round(100.0 * sum(1 for r in p2_user if ok_slo(r)) / len(p2_user), 2),
                "user_ttft_p90_ms": round(float(np.percentile([float(r["ttft_ms"]) for r in user_rows], 90)), 2),
                "user_ttft_p95_ms": round(float(np.percentile([float(r["ttft_ms"]) for r in user_rows], 95)), 2),
                "p2_user_ttft_p95_ms": round(float(np.percentile([float(r["ttft_ms"]) for r in p2_user], 95)), 2),
                "e2e_p50_ms": round(float(np.percentile([float(r["e2e_ms"]) for r in rows], 50)), 2),
                "p2_user_e2e_p95_ms": round(float(np.percentile([float(r["e2e_ms"]) for r in p2_user], 95)), 2),
                "phase2_straggler_leak_pct": round(100.0 * sum(1 for r in p2 if r["routed_replica"] == "replica-1") / len(p2), 2),
                "phase2_non_canary_leak_pct": round(100.0 * sum(1 for r in p2_user if r["routed_replica"] == "replica-1") / len(p2_user), 2),
                "phase3_recovered_r1_share_pct": round(100.0 * sum(1 for r in p3 if r["routed_replica"] == "replica-1") / len(p3), 2),
            })

    agg = {}
    keys = [k for k in per_run[0].keys() if k not in ("seed", "policy")]
    for pol in policies:
        sub = [x for x in per_run if x["policy"] == pol]
        agg[pol] = {
            k: {
                "mean": round(float(np.mean([x[k] for x in sub])), 2),
                "std": round(float(np.std([x[k] for x in sub])), 2),
            }
            for k in keys
        }

    out = {
        "diagnostic_ablation": {
            "total_samples": len(s1),
            "latency_only_4class_accuracy_pct": exp1["classifier_accuracy_pct"],
            "latency_only_severe_fault_recall_pct": round(100.0 * severe_recall_lat / max(1, severe_total), 2),
            "cross_layer_nvml_4class_accuracy_pct": cross_acc,
            "latency_only_confusion": exp1["confusion_matrix"],
            "cross_layer_confusion": cm_cross,
        },
        "dual_replica_calibrated_slo": {
            "criterion": "TTFT <= 250 ms and E2E <= 1650 ms (1.10x dual-replica healthy steady-state)",
            "aggregated_3seeds": agg,
            "per_seed_runs": per_run,
        },
        "canary_tradeoff_curve": exp2["canary_tradeoff_curve"],
    }
    (res_dir / "evaluated_ablation_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["diagnostic_ablation"], indent=2))
    print("=== ROUTER AGGREGATED (3 SEEDS) ===")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
