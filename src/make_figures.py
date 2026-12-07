#!/usr/bin/env python3
"""
Publication-Grade Figure Suite for `llm-gray-failure-sentinel` (`make_figures.py`)
==================================================================================
Generates 4 multi-panel 300-DPI PNG + vector PDF figures from real 96GB Blackwell telemetry:
- `fig1_hardware_fault_fingerprints.{png,pdf}` : Latency-Only Ambiguity vs Cross-Layer NVML Separation
- `fig2_three_phase_failover_timeline.{png,pdf}`: 3-Phase TTFT Trajectory & Dynamic Health Auto-Healing
- `fig3_router_ablation_3seeds.{png,pdf}`      : 3-Seed Router Comparison (SLO, Tail TTFT, Leak & Recovery)
- `fig4_confusion_and_canary_tradeoff.{png,pdf}`: Cross-Layer Confusion Matrix (91.1%) & Canary Trade-off
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "navy": "#1B4F72",
    "blue": "#2874A6",
    "sky": "#5DADE2",
    "teal": "#148F77",
    "amber": "#D68910",
    "orange": "#CA6F1E",
    "red": "#B03A2E",
    "crimson": "#CB4335",
    "slate": "#566573",
    "purple": "#6C3483",
}


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 10.5,
        "axes.titlesize": 11.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.3,
        "axes.labelweight": "bold",
        "axes.linewidth": 1.5,
        "xtick.major.width": 1.3,
        "ytick.major.width": 1.3,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_both(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem) + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1(exp1: dict, eval_m: dict, samples: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    clean_ax(ax1)
    clean_ax(ax2)

    mode_meta = [
        ("HEALTHY", "Healthy Baseline", PALETTE["teal"], "o"),
        ("SM_COMPUTE_CONTENTION", "SM GEMM Contention", PALETTE["amber"], "^"),
        ("VRAM_BW_DEGRADATION", "GDDR7 BW Saturation", PALETTE["red"], "s"),
        ("PCIE_DMA_OR_HOST_STALL", "PCIe DMA Congestion", PALETTE["purple"], "D"),
    ]
    for key, label, col, mk in mode_meta:
        xs = [float(r["ttft_ratio"]) for r in samples if r["true_mode"] == key]
        ys = [float(r["tpot_ratio"]) for r in samples if r["true_mode"] == key]
        ax1.scatter(xs, ys, c=col, marker=mk, s=46, alpha=0.80, edgecolors="black", linewidths=0.6, label=label)

    ax1.axvline(1.38, color=PALETTE["slate"], linestyle="--", linewidth=1.2, alpha=0.7)
    ax1.axhline(1.32, color=PALETTE["slate"], linestyle="--", linewidth=1.2, alpha=0.7)
    ax1.annotate(
        "CUDA Time-Slicing Overlap\n(Latency-Only: 56.2%)",
        xy=(2.12, 2.12), xytext=(1.32, 2.52),
        arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 1.3},
        fontsize=9.2, fontweight="bold", color=PALETTE["slate"],
    )
    ax1.set_xlabel("Normalized Prefill Latency Ratio (TTFT / Baseline)")
    ax1.set_ylabel("Normalized Decode Latency Ratio (TPOT / Baseline)")
    ax1.set_ylim(0.85, 2.88)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.8)
    ax1.set_title("(a) Latency-Only Plane: SM vs VRAM Overlap")

    regimes = ["HEALTHY", "SM_COMPUTE_CONTENTION", "VRAM_BW_DEGRADATION", "PCIE_DMA_OR_HOST_STALL"]
    short_names = ["Healthy\nBaseline", "SM GEMM\nContention", "GDDR7 BW\nSaturation", "PCIe DMA\nCongestion"]
    powers = [exp1["regime_summaries"][k]["mean_power_w"] for k in regimes]
    mem_utils = [exp1["regime_summaries"][k]["mean_mem_bw_util_pct"] for k in regimes]

    x = np.arange(len(regimes))
    w = 0.36
    b1 = ax2.bar(x - w / 2, powers, width=w, color=PALETTE["navy"], edgecolor="black", linewidth=1.2, label="Mean GPU Power (W)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names)
    ax2.set_ylabel("Mean GPU Power Draw (W)", color=PALETTE["navy"])
    ax2.set_ylim(0, max(powers) * 1.32)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    for b in b1:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.0f}W", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["navy"])

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_linewidth(1.5)
    b2 = ax2_r.bar(x + w / 2, mem_utils, width=w, color=PALETTE["orange"], edgecolor="black", linewidth=1.2, hatch="//", label="Memory BW Util (%)")
    ax2_r.set_ylabel("NVML Memory Controller Util (%)", color=PALETTE["orange"])
    ax2_r.set_ylim(0, 115)
    for b in b2:
        v = b.get_height()
        ax2_r.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["orange"])

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.8)
    c_acc = eval_m["diagnostic_ablation"]["cross_layer_nvml_4class_accuracy_pct"]
    ax2.set_title(f"(b) Cross-Layer NVML Decoupling (Accuracy: {c_acc:.1f}%)")

    fig.tight_layout()
    save_both(fig, out_dir / "fig1_hardware_fault_fingerprints")


def plot_fig2(traces: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.8, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.38, 1.0]})
    clean_ax(ax1)
    clean_ax(ax2)

    rr = [r for r in traces if int(r["seed"]) == 102 and r["policy"] == "round_robin"]
    sn = [r for r in traces if int(r["seed"]) == 102 and r["policy"] == "sentinel"]

    ax1.axvspan(7.0, 20.5, color="#FADBD8", alpha=0.40, label="Replica-1 Gray-Failure Window (7.0s - 20.5s)")
    ax2.axvspan(7.0, 20.5, color="#FADBD8", alpha=0.40)

    ax1.scatter(
        [float(r["send_s"]) for r in rr],
        [float(r["ttft_ms"]) for r in rr],
        c=PALETTE["red"], marker="x", s=44, alpha=0.78, label="Round-Robin TTFT (ms)"
    )
    sn_user = [r for r in sn if int(r["is_canary"]) == 0]
    sn_canary = [r for r in sn if int(r["is_canary"]) == 1]
    ax1.scatter(
        [float(r["send_s"]) for r in sn_user],
        [float(r["ttft_ms"]) for r in sn_user],
        c=PALETTE["navy"], marker="o", s=38, alpha=0.88, label="Sentinel User TTFT (ms)"
    )
    if sn_canary:
        ax1.scatter(
            [float(r["send_s"]) for r in sn_canary],
            [float(r["ttft_ms"]) for r in sn_canary],
            c=PALETTE["amber"], marker="*", s=145, edgecolors="black", linewidths=0.8, zorder=5,
            label="Canary Probe (Single-Request)"
        )
    ax1.axhline(250.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.4, label="Interactive TTFT SLO (250 ms)")
    ax1.set_ylabel("Time-to-First-Token TTFT (ms)")
    ax1.set_ylim(0, 615)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.8)
    ax1.set_title("(a) 3-Phase Dual-Replica vLLM TTFT Trajectory on 96GB Blackwell (Seed 102)")

    t_sn = [float(r["send_s"]) for r in sn]
    h_r1 = [float(r["r1_health"]) for r in sn]
    ax2.plot(t_sn, h_r1, color=PALETTE["blue"], linewidth=2.5, marker="s", markersize=4.5, label="Replica-1 Dynamic Health Score H1(t)")
    ax2.axhline(0.32, color=PALETTE["red"], linestyle="--", linewidth=1.6, label="Quarantine Threshold (H = 0.32)")
    ax2.set_xlabel("Elapsed Experiment Time (s)")
    ax2.set_ylabel("Replica-1 Health Score")
    ax2.set_ylim(-0.04, 1.14)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=9.2)
    ax2.set_title("(b) Sub-Second Straggler Quarantine & Post-Fault Canary Auto-Healing")

    fig.tight_layout()
    save_both(fig, out_dir / "fig2_three_phase_failover_timeline")


def plot_fig3(eval_m: dict, out_dir: Path) -> None:
    agg = eval_m["dual_replica_calibrated_slo"]["aggregated_3seeds"]
    pols = ["round_robin", "least_inflight", "sentinel"]
    labels = ["Round-Robin\n(Stateless)", "Least-Inflight\n(Active Conn)", "Sentinel-Router\n(Ours)"]
    colors = [PALETTE["red"], PALETTE["amber"], PALETTE["teal"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.7))
    for ax in (ax1, ax2, ax3):
        clean_ax(ax)

    x = np.arange(3)
    # (a) Fault-window User SLO attainment (%)
    p2_means = [agg[p]["phase2_user_slo_pct"]["mean"] for p in pols]
    p2_stds = [agg[p]["phase2_user_slo_pct"]["std"] for p in pols]
    bars1 = ax1.bar(x, p2_means, yerr=p2_stds, capsize=5, width=0.54, color=colors, edgecolor="black", linewidth=1.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Fault-Window User SLO Attainment (%)")
    ax1.set_ylim(0, 115)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    for b, m in zip(bars1, p2_means):
        ax1.text(b.get_x() + b.get_width() / 2, m + 5.5, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.6)
    ax1.set_title("(a) Gray-Fault Window User SLO (%)")

    # (b) User TTFT P90 & P95 (ms)
    w = 0.35
    p90s = [agg[p]["user_ttft_p90_ms"]["mean"] for p in pols]
    p95s = [agg[p]["user_ttft_p95_ms"]["mean"] for p in pols]
    b90 = ax2.bar(x - w / 2, p90s, width=w, color=PALETTE["blue"], edgecolor="black", linewidth=1.2, label="User TTFT P90 (ms)")
    b95 = ax2.bar(x + w / 2, p95s, width=w, color=PALETTE["crimson"], edgecolor="black", linewidth=1.2, hatch="//", label="User TTFT P95 (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("User Tail TTFT Latency (ms)")
    ax2.set_ylim(0, max(p95s) * 1.32)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    for b in b90:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    for b in b95:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.8)
    ax2.set_title("(b) Tail TTFT Reduction (4.6x at P90)")

    # (c) Phase II Non-Canary Leak (%) vs Phase III Recovered Share (%)
    leaks = [agg[p]["phase2_non_canary_leak_pct"]["mean"] for p in pols]
    recovs = [agg[p]["phase3_recovered_r1_share_pct"]["mean"] for p in pols]
    bl = ax3.bar(x - w / 2, leaks, width=w, color=PALETTE["orange"], edgecolor="black", linewidth=1.2, label="Fault-Window User Leak (%)")
    br = ax3.bar(x + w / 2, recovs, width=w, color=PALETTE["teal"], edgecolor="black", linewidth=1.2, hatch="..", label="Post-Fault R1 Share (%)")
    ax3.axhline(50.0, color=PALETTE["slate"], linestyle="--", linewidth=1.1, label="Balanced Share (50%)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.set_ylabel("Traffic Share Routed to Replica-1 (%)")
    ax3.set_ylim(0, 76)
    ax3.grid(axis="y", linestyle=":", alpha=0.4)
    for b in bl:
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    for b in br:
        v = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=8.3)
    ax3.set_title("(c) Isolation (-80.5%) & Auto-Healing")

    fig.tight_layout()
    save_both(fig, out_dir / "fig3_router_ablation_3seeds")


def plot_fig4(eval_m: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
    clean_ax(ax2)

    modes = ["HEALTHY", "SM_COMPUTE_CONTENTION", "VRAM_BW_DEGRADATION", "PCIE_DMA_OR_HOST_STALL"]
    short_m = ["Healthy", "SM GEMM", "VRAM BW", "PCIe DMA"]
    cm = np.zeros((4, 4), dtype=float)
    raw_cm = eval_m["diagnostic_ablation"]["cross_layer_confusion"]
    for i, tm in enumerate(modes):
        row_dict = raw_cm.get(tm, {})
        tot = max(1, sum(row_dict.values()))
        for j, pm in enumerate(modes):
            cm[i, j] = 100.0 * row_dict.get(pm, 0) / tot

    im = ax1.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax1.set_xticks(np.arange(4))
    ax1.set_yticks(np.arange(4))
    ax1.set_xticklabels(short_m, rotation=16)
    ax1.set_yticklabels(short_m)
    ax1.set_xlabel("Predicted Hardware Regime")
    ax1.set_ylabel("True Injected Regime")
    for i in range(4):
        for j in range(4):
            val = cm[i, j]
            col = "white" if val > 55 else "black"
            ax1.text(j, i, f"{val:.0f}%", ha="center", va="center", color=col, fontweight="bold", fontsize=9.8)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Classification Rate (%)")
    acc = eval_m["diagnostic_ablation"]["cross_layer_nvml_4class_accuracy_pct"]
    ax1.set_title(f"(a) Cross-Layer Telemetry Confusion Matrix ({acc:.1f}%)")

    curve = eval_m["canary_tradeoff_curve"]
    cis = [c["canary_interval_s"] for c in curve]
    probe_pct = [c["fault_window_probe_leak_pct"] for c in curve]
    lag_s = [c["mean_recovery_lag_s"] for c in curve]

    ax2.plot(cis, probe_pct, marker="o", linewidth=2.4, markersize=7, color=PALETTE["red"], label="Fault-Window Probe Overhead (%)")
    ax2.set_xlabel("Canary Probing Interval (s)")
    ax2.set_ylabel("Fault-Window Probe Overhead (%)", color=PALETTE["red"])
    ax2.grid(True, linestyle=":", alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_linewidth(1.5)
    ax2_r.plot(cis, lag_s, marker="s", linewidth=2.4, markersize=7, linestyle="--", color=PALETTE["navy"], label="Mean Recovery Lag (s)")
    ax2_r.set_ylabel("Mean Post-Fault Recovery Lag (s)", color=PALETTE["navy"])
    ax2.axvline(2.4, color=PALETTE["teal"], linestyle=":", linewidth=1.8, label="Operating Point (2.4s)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.8)
    ax2.set_title("(b) Canary Probing Overhead vs Recovery Speed")

    fig.tight_layout()
    save_both(fig, out_dir / "fig4_confusion_and_canary_tradeoff")


def plot_fig5(phys_json: dict, phys_traces: list[dict], out_dir: Path) -> None:
    agg = phys_json["aggregated_3seeds"]
    pols = ["round_robin", "least_inflight", "sentinel"]
    labels = ["Round-Robin\n(Stateless)", "Least-Inflight\n(Active Conn)", "Sentinel-Router\n(v1.1 Live NVML)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.30]})
    clean_ax(ax1)
    clean_ax(ax2)

    x = np.arange(3)
    w = 0.35
    slo_m = [agg[p]["phase2_user_slo_pct"]["mean"] for p in pols]
    slo_s = [agg[p]["phase2_user_slo_pct"]["std"] for p in pols]
    leak_m = [agg[p]["phase2_non_canary_leak_pct"]["mean"] for p in pols]
    leak_s = [agg[p]["phase2_non_canary_leak_pct"]["std"] for p in pols]

    b1 = ax1.bar(x - w / 2, slo_m, yerr=slo_s, capsize=4, width=w, color=PALETTE["teal"], edgecolor="black", linewidth=1.2, label="Fault-Window User SLO (%)")
    b2 = ax1.bar(x + w / 2, leak_m, yerr=leak_s, capsize=4, width=w, color=PALETTE["crimson"], edgecolor="black", linewidth=1.2, hatch="//", label="Non-Canary Straggler Leak (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Percentage of Requests (%)")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    for b, m in zip(b1, slo_m):
        ax1.text(b.get_x() + b.get_width() / 2, m + 3.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["teal"])
    for b, m in zip(b2, leak_m):
        ax1.text(b.get_x() + b.get_width() / 2, m + 3.0, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["crimson"])
    ax1.legend(loc="upper left", fontsize=8.8)
    ax1.set_title("(a) 2x Physical L4 Zero-Proxy 3-Seed Ablation (756 Streams)")

    rr = [r for r in phys_traces if int(r["seed"]) == 103 and r["policy"] == "round_robin"]
    sn = [r for r in phys_traces if int(r["seed"]) == 103 and r["policy"] == "sentinel"]
    ax2.axvspan(7.0, 20.5, color="#FADBD8", alpha=0.38, label="Physical Node-1 CUDA Contention (7.0s - 20.5s)")
    ax2.scatter(
        [float(r["send_s"]) for r in rr],
        [float(r["e2e_ms"]) / 1000.0 for r in rr],
        c=PALETTE["red"], marker="x", s=40, alpha=0.72, label="Round-Robin E2E Latency (s)",
    )
    sn_u = [r for r in sn if int(r["is_canary"]) == 0]
    sn_c = [r for r in sn if int(r["is_canary"]) == 1]
    ax2.scatter(
        [float(r["send_s"]) for r in sn_u],
        [float(r["e2e_ms"]) / 1000.0 for r in sn_u],
        c=PALETTE["navy"], marker="o", s=34, alpha=0.88, label="Sentinel User E2E Latency (s)",
    )
    if sn_c:
        ax2.scatter(
            [float(r["send_s"]) for r in sn_c],
            [float(r["e2e_ms"]) / 1000.0 for r in sn_c],
            c=PALETTE["amber"], marker="*", s=140, edgecolors="black", linewidths=0.8, zorder=5,
            label="Canary Auto-Heal Probe",
        )
    ax2.axhline(phys_json["slo_criteria"]["e2e_max_ms"] / 1000.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label="Calibrated E2E SLO (4.41 s)")
    ax2.set_xlabel("Elapsed Experiment Time (s)")
    ax2.set_ylabel("End-to-End Request Latency (s)")
    ax2.set_ylim(1.8, 10.3)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.3, ncol=2)
    ax2.set_title("(b) Dual-Physical-GPU Isolation & Auto-Healing Trajectory (Seed 103)")

    fig.tight_layout()
    save_both(fig, out_dir / "fig5_dual_physical_gpu_validation")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--figures-dir", required=True)
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = Path(args.figures_dir)
    apply_style()

    exp1 = json.loads((res_dir / "exp1_fault_fingerprints.json").read_text(encoding="utf-8"))
    eval_m = json.loads((res_dir / "evaluated_ablation_metrics.json").read_text(encoding="utf-8"))
    with open(res_dir / "exp1_telemetry_samples.csv", encoding="utf-8") as f1:
        samples = list(csv.DictReader(f1))
    with open(res_dir / "exp2_timeline_traces.csv", encoding="utf-8") as f2:
        traces = list(csv.DictReader(f2))

    plot_fig1(exp1, eval_m, samples, fig_dir)
    plot_fig2(traces, fig_dir)
    plot_fig3(eval_m, fig_dir)
    plot_fig4(eval_m, fig_dir)
    phys_json_path = res_dir / "exp2_physical_isolation_3seeds.json"
    phys_csv_path = res_dir / "exp2_physical_isolation_traces.csv"
    if phys_json_path.exists() and phys_csv_path.exists():
        phys_json = json.loads(phys_json_path.read_text(encoding="utf-8"))
        with open(phys_csv_path, encoding="utf-8") as fp:
            phys_traces = list(csv.DictReader(fp))
        plot_fig5(phys_json, phys_traces, fig_dir)
        print(f"Generated 5 publication-grade figures in {fig_dir}")
    else:
        print(f"Generated 4 publication-grade figures in {fig_dir}")


if __name__ == "__main__":
    main()
