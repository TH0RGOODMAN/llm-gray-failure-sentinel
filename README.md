# Sentinel-Router: Cross-Layer GPU Gray-Failure Fingerprinting & Self-Healing Load Balancer for Multi-Replica LLM Serving

[![CI](https://github.com/TH0RGOODMAN/llm-gray-failure-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/TH0RGOODMAN/llm-gray-failure-sentinel/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](./src/sentinel_router.py)
[![Engine](https://img.shields.io/badge/Engine-Dual--Replica%20vLLM%20%7C%20OpenAI%20SSE-00A67E)](./src/run_sentinel_experiments.py)
[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20Blackwell%2096GB%20GDDR7-76B900?logo=nvidia&logoColor=white)](./results/exp1_fault_fingerprints.json)
[![Companion Repo](https://img.shields.io/badge/Companion-SLO--Guard%20(Single--Node%20QoS)-6C3483)](https://github.com/TH0RGOODMAN/llm-serving-guard-96g)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

**[English](./README.md) | [简体中文说明 (README_CN.md)](./README_CN.md)**

In production Large Language Model (LLM) inference clusters, the hardest reliability incidents are not hard GPU crashes, but **silent "Gray Failures"** (co-located compute contention, HBM/GDDR7 bandwidth saturation, thermal/power throttling, or PCIe DMA stalls) where `/health` continues returning `HTTP 200 OK` while tail latency degrades `2×–5×`.

Evaluated on an **NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB` GDDR7)** running unquantized **`Qwen/Qwen3-8B` (`BF16`)** across dual independent `vLLM` replicas, **Sentinel-Router** provides:
1. **Cross-Layer Gray-Failure Fingerprinting (`NVML + Passive SSE Telemetry`)**: Reveals why pure latency ratios suffer CUDA time-slicing ambiguity (`56.25%` 4-class accuracy, though `100%` severe-fault recall) and resolves all three fault regimes (`SM Compute Contention`, `GDDR7 Bandwidth Saturation`, `PCIe DMA Congestion`) to **`91.07%` overall accuracy (`100%` recall across all 3 fault modes)** by fusing GPU power draw and memory-controller utilization.
2. **Sub-Second Straggler Quarantine & Canary Auto-Healing (`src/sentinel_router.py`)**: Combines **in-flight stall discounting**, **first-token early quarantine**, and **single-request periodic canary probing (`2.4s`)**. Across 3 random seeds (`756` real streaming traces), Sentinel-Router slashes fault-window user traffic leakage by **`5.1×`** (`48.7% → 9.5%`), boosts fault-window user SLO attainment from **`51.3% → 90.5%`**, cuts user P90 TTFT by **`4.6×`** (`432.1 ms → 93.2 ms`), and automatically restores **`53.3%`** balanced replica share within **`~2.0s`** after fault clearance.

> **Two-Layer Reliability Stack**: Pair **Sentinel-Router** (*cluster-level inter-replica gray-failure isolation & auto-healing*) with **[SLO-Guard (`llm-serving-guard-96g`)](https://github.com/TH0RGOODMAN/llm-serving-guard-96g)** (*node-level dual-lane prefill isolation & KV-waterline graceful degradation*) for end-to-end LLM serving resilience.

---

## Architecture Overview

```mermaid
flowchart LR
    Req["Incoming OpenAI SSE Stream"] --> Router["Sentinel-Router<br/>(Passive EWMA + In-Flight Stall Penalty)"]
    Router -->|"Healthy Weight W0"| R0["vLLM Replica-0 (Port 8001)<br/>Healthy Execution"]
    Router -->|"Quarantined (H1 < 0.32)<br/>Single Canary Every 2.4s"| R1["vLLM Replica-1 (Port 8002)<br/>Gray-Failing Straggler"]
    R0 -.->|"Live TTFT / TPOT Feedback"| Router
    R1 -.->|"Canary Fast-Recovery (alpha=0.78)"| Router
    NVML["NVML Telemetry<br/>(Power W & Mem BW Util %)"] -.->|"Cross-Layer Root-Cause Diagnosis"| Router
```

---

## 5-Second Laptop Quickstart (No GPU Required)

Replay a complete 3-phase dual-replica lifecycle (`Healthy → Gray Failure on Replica-1 → Canary Auto-Healing`) comparing `round_robin`, `least_inflight`, and `sentinel` on any laptop:

```bash
pip install aiohttp numpy
python src/demo_local.py
```

---

## 1. Real 96GB Blackwell Gray-Failure Fingerprinting (`112` Streaming Traces)

Why does **latency-only** passive monitoring struggle to distinguish *compute contention* from *memory-bandwidth saturation* on modern GPUs? Because concurrent CUDA stream time-slicing delays both prefill and decode kernels by `~2.1×` (`TTFT: 91.6 → 191–195 ms`, `TPOT: 12.4 → 25.7–26.6 ms`). Fusing lightweight `nvidia-smi` / NVML telemetry cleanly breaks this symmetry:

| Injected Hardware Regime | TTFT P50 / P95 (`ms`) | TPOT P50 / P95 (`ms`) | ITL P95 (`ms`) | Mean GPU Power (`W`) | NVML Mem BW Util (`%`) | Physical Signature |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`HEALTHY`** | `91.6 / 122.3` | `12.41 / 12.80` | `16.43` | `363.5 W` | `74.9%` | Normal Roofline baseline |
| **`SM_COMPUTE_CONTENTION`** | `191.1 / 255.9` | `25.66 / 26.41` | `33.69` | **`508.6 W` (`+145W`)** | **`47.5%` (Drops)** | Tensor-Core power surge + starved mem controller |
| **`VRAM_BW_DEGRADATION`** | `195.0 / 269.5` | `26.63 / 27.48` | **`45.92`** | `325.4 W` | **`81.0%` (Saturated)** | High GDDR7 controller saturation at lower power |
| **`PCIE_DMA_OR_HOST_STALL`** | `91.6 / 107.8` | `13.84 / 14.28` | `23.16` | `322.7 W` | `66.9%` | Elevated inter-token tail jitter (`1.41×`) |

![Hardware Fault Fingerprints](./figures/fig1_hardware_fault_fingerprints.png)

---

## 2. Dual-`vLLM` Replica Failover & Auto-Healing (`Seeds = 101, 102, 103`)

Two independent `vLLM` instances (`Replica-0` on `port 8001`, `Replica-1` on `port 8002`, `38%` VRAM each on the 96GB GPU) serve continuous streaming traffic across three phases: **Phase I (`0–7.0s`, Healthy)** → **Phase II (`7.0–20.5s`, Gray Failure on `Replica-1`)** → **Phase III (`20.5–29.4s`, Fault Cleared)**.

![3-Phase Failover Timeline](./figures/fig2_three_phase_failover_timeline.png)

![3-Seed Router Comparison](./figures/fig3_router_ablation_3seeds.png)

| Routing Policy | Fault-Window User SLO (`%`) | Overall 3-Phase SLO (`%`) | User TTFT P90 (`ms`) | User TTFT P95 (`ms`) | Fault-Window User Leak (`%`) | Post-Fault R1 Share (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`round_robin`** | `51.3% ± 0.0%` | `77.4% ± 0.0%` | `432.1 ± 0.9` | `438.3 ± 1.0` | `48.7%` | `53.3%` |
| **`least_inflight`** | `51.3% ± 0.0%` | `77.4% ± 0.0%` | `431.7 ± 1.3` | `438.2 ± 0.9` | `48.7%` | `53.3%` |
| **`sentinel` (Ours)** | **`90.5% ± 5.1%`** | **`90.9% ± 1.1%`** | **`93.2 ± 1.0` (`4.6×` faster)** | **`187.3 ± 132.0` (`2.3×`)** | **`9.5%` (`-80.5%`)** | **`53.3%` (Auto-Healed)** |

---

## 3. Diagnostic Confusion Matrix & Canary Probing Trade-Off

![Confusion Matrix & Canary Tradeoff](./figures/fig4_confusion_and_canary_tradeoff.png)

---

## 4. Repository Layout & Reproduction

```text
llm-gray-failure-sentinel/
├── src/
│   ├── sentinel_router.py           # Async SSE EWMA health router, stall penalty & canary recovery
│   ├── demo_local.py                # Zero-GPU 3-phase failover & auto-healing laptop sandbox
│   ├── run_sentinel_experiments.py  # 96GB Blackwell CUDA fault injection & dual-vLLM benchmark
│   ├── evaluate_metrics.py          # Auditable cross-layer & SLO evaluator on raw CSV traces
│   └── make_figures.py              # 300-DPI PNG + vector PDF figure generator
├── tests/
│   └── test_sentinel_router.py      # Unit & async SSE failover/canary test suite (pytest)
├── results/                         # Raw 112-row Exp1 & 756-row Exp2 CSV/JSON traces
├── figures/                         # Publication-grade benchmark figures
├── requirements.txt
└── LICENSE
```

```bash
# 1. Run automated unit & async failover test suite + zero-GPU laptop demo
pytest -v
python src/demo_local.py

# 2. Re-verify all paper/report numbers & figures directly from raw CSV traces
python src/evaluate_metrics.py --results-dir ./results
python src/make_figures.py --results-dir ./results --figures-dir ./figures
```
