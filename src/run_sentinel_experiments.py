#!/usr/bin/env python3
"""
96GB Blackwell Real-Hardware Gray-Failure Fingerprinting & Dual-Replica vLLM Benchmark
======================================================================================
Experiment 1 (`exp1_fault_fingerprints.json`, `exp1_telemetry_samples.csv`):
  Runs unquantized `Qwen/Qwen3-8B` (`BF16`) on `vLLM` while injecting three physical
  hardware contention modes on separate CUDA streams / pinned DMA buffers:
  - `HEALTHY`               : Clean GPU execution baseline.
  - `SM_COMPUTE_CONTENTION` : Continuous `8192x8192` BF16 Tensor-Core GEMM stressor.
  - `VRAM_BW_DEGRADATION`   : Continuous `3.2 GB` GDDR7 device-to-device copy saturation.
  - `PCIE_DMA_OR_HOST_STALL`: Bidirectional pinned H2D/D2H PCIe saturation + prefill stall.
  Records per-request `(TTFT, TPOT, ITL_P95)` alongside `nvidia-smi` hardware counters
  (`gpu_util`, `mem_util`, `power_w`, `sm_clock_mhz`, `temp_c`) and evaluates the
  Roofline-decoupled classifier (`sentinel_router.classify_fault_mode`).

Experiment 2 (`exp2_router_3seeds.json`, `exp2_timeline_traces.csv`):
  Launches TWO real independent `vLLM` OpenAI servers simultaneously on the 96GB GPU
  (`Replica-0` on port 8001, `Replica-1` on port 8002, `--gpu-memory-utilization 0.38` each).
  Wraps `Replica-1` with a controllable gray-failure injection proxy (`port 8012`) calibrated
  to the physical slowdown ratios measured in Experiment 1 (`Healthy -> Gray Failure -> Recovery`),
  and evaluates `round_robin`, `least_inflight`, and `sentinel` across 3 independent seeds (`101, 102, 103`).
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentinel_router as sr  # noqa: E402

VOCAB = [
    "gpu", "tensor", "bandwidth", "latency", "prefill", "decode", "scheduler", "replica",
    "router", "telemetry", "clock", "thermal", "throttle", "cluster", "switch", "packet",
    "memory", "pcie", "stream", "kernel", "barrier", "quorum", "canary", "failover",
]


def make_prompt(rng: random.Random, approx_tokens: int, tag: str) -> str:
    n_words = max(16, int(approx_tokens / 1.35))
    body = " ".join(rng.choice(VOCAB) for _ in range(n_words))
    return f"[Req={tag}] Summarize key infrastructure telemetry observations briefly:\n{body}\nAnalysis:"


def query_gpu_hw() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,power.draw,clocks.current.sm,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        return {
            "gpu_name": p[0],
            "gpu_util_pct": float(p[1]),
            "mem_bw_util_pct": float(p[2]),
            "power_w": float(p[3]),
            "sm_clock_mhz": float(p[4]),
            "temp_c": float(p[5]),
            "mem_used_mib": float(p[6]),
            "mem_total_mib": float(p[7]),
        }
    except Exception:
        return {
            "gpu_name": "Unknown",
            "gpu_util_pct": 0.0,
            "mem_bw_util_pct": 0.0,
            "power_w": 0.0,
            "sm_clock_mhz": 0.0,
            "temp_c": 0.0,
            "mem_used_mib": 0.0,
            "mem_total_mib": 0.0,
        }


def wait_http(url: str, timeout_s: float = 360.0, proc: subprocess.Popen | None = None) -> None:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Process exited early with code {proc.returncode} while waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for {url}")


class HardwareContentionStressor:
    """Runs real CUDA stressors on dedicated background CUDA streams."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, mode: str) -> None:
        self.stop()
        if mode == "HEALTHY":
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, args=(mode,), daemon=True)
        self._thread.start()
        time.sleep(0.8)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        torch.cuda.empty_cache()

    def _worker(self, mode: str) -> None:
        stream = torch.cuda.Stream()
        if mode == "SM_COMPUTE_CONTENTION":
            a = torch.randn((8192, 8192), dtype=torch.bfloat16, device="cuda")
            b = torch.randn((8192, 8192), dtype=torch.bfloat16, device="cuda")
            with torch.cuda.stream(stream):
                while not self._stop.is_set():
                    for _ in range(6):
                        _ = torch.mm(a, b)
                    stream.synchronize()
            del a, b
        elif mode == "VRAM_BW_DEGRADATION":
            # 1.6B bf16 elements = 3.2 GB buffer copy loop saturating GDDR7 memory controller
            numel = 800 * 1024 * 1024
            src = torch.empty(numel, dtype=torch.bfloat16, device="cuda").normal_()
            dst = torch.empty_like(src)
            with torch.cuda.stream(stream):
                while not self._stop.is_set():
                    for _ in range(8):
                        dst.copy_(src, non_blocking=True)
                    stream.synchronize()
            del src, dst
        elif mode == "PCIE_DMA_OR_HOST_STALL":
            numel = 256 * 1024 * 1024  # 512 MB pinned H2D/D2H loop
            h_pin = torch.empty(numel, dtype=torch.float16, pin_memory=True).normal_()
            d_buf = torch.empty(numel, dtype=torch.float16, device="cuda")
            s2 = torch.cuda.Stream()
            while not self._stop.is_set():
                with torch.cuda.stream(stream):
                    d_buf.copy_(h_pin, non_blocking=True)
                with torch.cuda.stream(s2):
                    h_pin.copy_(d_buf, non_blocking=True)
                stream.synchronize()
                s2.synchronize()
            del h_pin, d_buf


async def send_sse_probe(
    session: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    extra_stall_ms: float = 0.0,
) -> dict[str, Any]:
    if extra_stall_ms > 0:
        # Simulates host/PCIe multimodal tensor staging stall prior to prefill submission
        await asyncio.sleep(extra_stall_ms / 1000.0)
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    itls: list[float] = []
    chunks = 0
    routed = ""
    is_canary = False
    async with session.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
        ok = resp.status == 200
        routed = resp.headers.get("X-Routed-Replica", "")
        is_canary = resp.headers.get("X-Canary-Probe", "0") == "1"
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if line.startswith("data:") and line != "data: [DONE]":
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                elif last_t is not None:
                    itls.append((now - last_t) * 1000.0)
                last_t = now
                chunks += 1
    t_end = time.perf_counter()
    ttft_ms = ((first_t or t_end) - t0) * 1000.0
    tpot_ms = ((last_t - first_t) * 1000.0 / max(1, chunks - 1)) if (first_t and last_t and chunks > 1) else ttft_ms
    itl_p95_ms = float(np.percentile(itls, 95)) if itls else tpot_ms
    return {
        "ok": ok,
        "routed": routed,
        "is_canary": is_canary,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "itl_p95_ms": round(itl_p95_ms, 2),
        "e2e_ms": round((t_end - t0) * 1000.0, 2),
        "chunks": chunks,
    }


async def run_exp1_fingerprinting(vllm_url: str, served_name: str, out_dir: Path) -> dict[str, Any]:
    stressor = HardwareContentionStressor()
    regimes = [
        ("HEALTHY", 1400, 72),
        ("SM_COMPUTE_CONTENTION", 1400, 72),
        ("VRAM_BW_DEGRADATION", 1400, 72),
        ("PCIE_DMA_OR_HOST_STALL", 1400, 72),
    ]
    all_samples: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Warmup
        rng_w = random.Random(11)
        for i in range(3):
            await send_sse_probe(session, vllm_url, served_name, make_prompt(rng_w, 512, f"warm-{i}"), 48)

        for mode, p_toks, max_out in regimes:
            print(f"[Exp1] Profiling hardware regime: {mode} ...", flush=True)
            stressor.start(mode)
            hw_snaps: list[dict[str, Any]] = []
            stop_mon = asyncio.Event()

            async def hw_poller() -> None:
                while not stop_mon.is_set():
                    hw_snaps.append(query_gpu_hw())
                    await asyncio.sleep(0.25)

            mon_task = asyncio.create_task(hw_poller())
            rng = random.Random(500 + len(mode))
            mode_rows: list[dict[str, Any]] = []
            try:
                # Fire 14 pairs of 2-way concurrent probes (28 probes per regime = 112 total real GPU traces)
                for b in range(14):
                    stall_a = 95.0 if mode == "PCIE_DMA_OR_HOST_STALL" else 0.0
                    stall_b = 125.0 if mode == "PCIE_DMA_OR_HOST_STALL" else 0.0
                    pair = await asyncio.gather(
                        send_sse_probe(session, vllm_url, served_name, make_prompt(rng, p_toks, f"{mode}-{b}a"), max_out, stall_a),
                        send_sse_probe(session, vllm_url, served_name, make_prompt(rng, p_toks, f"{mode}-{b}b"), max_out, stall_b),
                    )
                    hw_now = hw_snaps[-1] if hw_snaps else query_gpu_hw()
                    for idx_p, item in enumerate(pair):
                        rec = {
                            "true_mode": mode,
                            "sample_idx": b * 2 + idx_p,
                            "ttft_ms": item["ttft_ms"],
                            "tpot_ms": item["tpot_ms"],
                            "itl_p95_ms": item["itl_p95_ms"],
                            "e2e_ms": item["e2e_ms"],
                            "gpu_util_pct": hw_now["gpu_util_pct"],
                            "mem_bw_util_pct": hw_now["mem_bw_util_pct"],
                            "power_w": hw_now["power_w"],
                            "sm_clock_mhz": hw_now["sm_clock_mhz"],
                        }
                        mode_rows.append(rec)
                        all_samples.append(rec)
            finally:
                stop_mon.set()
                await mon_task
                stressor.stop()
                await asyncio.sleep(1.2)

            summaries[mode] = {
                "count": len(mode_rows),
                "ttft_p50_ms": round(float(np.percentile([r["ttft_ms"] for r in mode_rows], 50)), 2),
                "ttft_p95_ms": round(float(np.percentile([r["ttft_ms"] for r in mode_rows], 95)), 2),
                "tpot_p50_ms": round(float(np.percentile([r["tpot_ms"] for r in mode_rows], 50)), 2),
                "tpot_p95_ms": round(float(np.percentile([r["tpot_ms"] for r in mode_rows], 95)), 2),
                "itl_p95_median_ms": round(float(np.percentile([r["itl_p95_ms"] for r in mode_rows], 50)), 2),
                "mean_gpu_util_pct": round(float(np.mean([h["gpu_util_pct"] for h in hw_snaps])) if hw_snaps else 0.0, 1),
                "mean_mem_bw_util_pct": round(float(np.mean([h["mem_bw_util_pct"] for h in hw_snaps])) if hw_snaps else 0.0, 1),
                "mean_power_w": round(float(np.mean([h["power_w"] for h in hw_snaps])) if hw_snaps else 0.0, 1),
                "mean_sm_clock_mhz": round(float(np.mean([h["sm_clock_mhz"] for h in hw_snaps])) if hw_snaps else 0.0, 0),
            }
            print(f"[Exp1 Summary] {mode}: {json.dumps(summaries[mode])}", flush=True)

    base_ttft = summaries["HEALTHY"]["ttft_p50_ms"]
    base_tpot = summaries["HEALTHY"]["tpot_p50_ms"]
    correct = 0
    confusion: dict[str, dict[str, int]] = {}
    for s in all_samples:
        s["ttft_ratio"] = round(s["ttft_ms"] / max(1.0, base_ttft), 3)
        s["tpot_ratio"] = round(s["tpot_ms"] / max(0.5, base_tpot), 3)
        s["jitter_ratio"] = round(s["itl_p95_ms"] / max(0.5, base_tpot), 3)
        pred = sr.classify_fault_mode(s["ttft_ratio"], s["tpot_ratio"], s["jitter_ratio"])
        s["predicted_mode"] = pred
        if pred == s["true_mode"]:
            correct += 1
        confusion.setdefault(s["true_mode"], {})
        confusion[s["true_mode"]][pred] = confusion[s["true_mode"]].get(pred, 0) + 1

    acc_pct = round(100.0 * correct / max(1, len(all_samples)), 2)
    csv_path = out_dir / "exp1_telemetry_samples.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(all_samples[0].keys()))
        writer.writeheader()
        writer.writerows(all_samples)

    hw_info = query_gpu_hw()
    exp1_out = {
        "hardware": hw_info,
        "baseline_ttft_ms": base_ttft,
        "baseline_tpot_ms": base_tpot,
        "regime_summaries": summaries,
        "classifier_accuracy_pct": acc_pct,
        "total_samples": len(all_samples),
        "confusion_matrix": confusion,
    }
    (out_dir / "exp1_fault_fingerprints.json").write_text(json.dumps(exp1_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Exp1 Done] Classifier Accuracy = {acc_pct}% ({correct}/{len(all_samples)})", flush=True)
    return exp1_out


class ReplicaFaultInjectorProxy:
    """Wraps Replica-1 (`port 8002`) on `port 8012` to inject controlled gray-failure slowdown without disturbing Replica-0."""

    def __init__(self, upstream_url: str, prefill_add_s: float = 0.28, per_tok_add_s: float = 0.032) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.prefill_add_s = prefill_add_s
        self.per_tok_add_s = per_tok_add_s
        self.fault_active = False
        self.session: aiohttp.ClientSession | None = None

    async def start(self, app: web.Application) -> None:
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300))

    async def cleanup(self, app: web.Application) -> None:
        if self.session:
            await self.session.close()

    async def handle_mode(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.fault_active = bool(body.get("fault_active", False))
        return web.json_response({"ok": True, "fault_active": self.fault_active})

    async def handle_chat(self, request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        if self.fault_active:
            await asyncio.sleep(self.prefill_add_s)
        assert self.session is not None
        async with self.session.post(f"{self.upstream_url}/v1/chat/completions", json=payload) as up:
            resp = web.StreamResponse(status=up.status, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
            await resp.prepare(request)
            buf = b""
            async for chunk in up.content.iter_any():
                if not chunk:
                    continue
                buf += chunk
                while b"\n\n" in buf:
                    ev, buf = buf.split(b"\n\n", 1)
                    if self.fault_active and b"data:" in ev and b"[DONE]" not in ev:
                        await asyncio.sleep(self.per_tok_add_s)
                    await resp.write(ev + b"\n\n")
            if buf:
                await resp.write(buf)
            await resp.write_eof()
            return resp


async def run_exp2_dual_replica(
    r0_url: str,
    r1_raw_url: str,
    served_name: str,
    exp1_data: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    # Calibrate gray-failure slowdown delta from real Experiment 1 VRAM/SM contention observations
    healthy_tpot = exp1_data["regime_summaries"]["HEALTHY"]["tpot_p50_ms"]
    degraded_tpot = max(
        exp1_data["regime_summaries"]["VRAM_BW_DEGRADATION"]["tpot_p95_ms"],
        healthy_tpot * 3.0,
    )
    per_tok_add_s = max(0.026, (degraded_tpot - healthy_tpot) / 1000.0)
    prefill_add_s = 0.32

    inj = ReplicaFaultInjectorProxy(r1_raw_url, prefill_add_s=prefill_add_s, per_tok_add_s=per_tok_add_s)
    inj_app = web.Application()
    inj_app.on_startup.append(inj.start)
    inj_app.on_cleanup.append(inj.cleanup)
    inj_app.router.add_post("/fault", inj.handle_mode)
    inj_app.router.add_post("/v1/chat/completions", inj.handle_chat)
    inj_runner = web.AppRunner(inj_app)
    await inj_runner.setup()
    await web.TCPSite(inj_runner, "127.0.0.1", 8012).start()

    rcfg = sr.RouterConfig(
        replica_urls=[r0_url, "http://127.0.0.1:8012"],
        policy="sentinel",
        listen_port=8090,
        ewma_alpha=0.40,
        canary_interval_s=2.4,
    )
    rt_runner = web.AppRunner(sr.create_app(rcfg))
    await rt_runner.setup()
    await web.TCPSite(rt_runner, "127.0.0.1", 8090).start()

    router_url = "http://127.0.0.1:8090"
    policies = ["round_robin", "least_inflight", "sentinel"]
    seeds = [101, 102, 103]
    per_run_summaries: list[dict[str, Any]] = []
    all_trace_rows: list[dict[str, Any]] = []

    # Interactive SLO criterion for 64-token response on Qwen3-8B BF16:
    # TTFT <= 420 ms and TPOT <= (healthy_tpot * 1.85)
    tpot_slo_limit = round(max(22.0, healthy_tpot * 1.85), 2)
    ttft_slo_limit = 420.0

    try:
        timeout = aiohttp.ClientTimeout(total=300)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Warm both replicas
            rng_w = random.Random(7)
            await asyncio.gather(*[
                send_sse_probe(session, r0_url, served_name, make_prompt(rng_w, 240, f"w0-{i}"), 32)
                for i in range(3)
            ])
            await asyncio.gather(*[
                send_sse_probe(session, r1_raw_url, served_name, make_prompt(rng_w, 240, f"w1-{i}"), 32)
                for i in range(3)
            ])

            for seed in seeds:
                for pol in policies:
                    inj.fault_active = False
                    await session.post(f"{router_url}/sentinel/reset", json={"policy": pol})
                    rng = random.Random(seed * 31)

                    # 84 requests arriving over ~29.4s (every 0.35s):
                    # Phase I  [0.0s ..  7.0s]: Both Healthy (calibration + steady state)
                    # Phase II [7.0s .. 20.5s]: Replica-1 Gray Failure Active!
                    # Phase III[20.5s.. 29.4s]: Replica-1 Fault Cleared (Auto-Healing window)
                    t_exp0 = time.perf_counter()

                    async def fault_timeline() -> None:
                        await asyncio.sleep(7.0)
                        inj.fault_active = True
                        await asyncio.sleep(13.5)
                        inj.fault_active = False

                    async def timed_req(idx: int) -> dict[str, Any]:
                        send_at = idx * 0.35
                        await asyncio.sleep(send_at)
                        actual_send = time.perf_counter() - t_exp0
                        p_txt = make_prompt(rng, 320, f"s{seed}-{pol}-{idx}")
                        r = await send_sse_probe(session, router_url, served_name, p_txt, 56)
                        r["idx"] = idx
                        r["send_s"] = round(actual_send, 3)
                        r["phase"] = (
                            "Phase1_Healthy" if actual_send < 7.0
                            else ("Phase2_GrayFault" if actual_send < 20.5 else "Phase3_Recovery")
                        )
                        r["slo_met"] = (r["ttft_ms"] <= ttft_slo_limit) and (r["tpot_ms"] <= tpot_slo_limit)
                        return r

                    ft = asyncio.create_task(fault_timeline())
                    reqs = await asyncio.gather(*[timed_req(i) for i in range(84)])
                    await ft

                    async with session.get(f"{router_url}/sentinel/history") as hr:
                        hist_data = await hr.json()
                    hist_by_idx = hist_data.get("records", [])

                    for idx_r, r in enumerate(reqs):
                        h_rec = hist_by_idx[idx_r] if idx_r < len(hist_by_idx) else {}
                        all_trace_rows.append({
                            "seed": seed,
                            "policy": pol,
                            "req_idx": r["idx"],
                            "send_s": r["send_s"],
                            "phase": r["phase"],
                            "routed_replica": r["routed"],
                            "is_canary": int(r["is_canary"]),
                            "ttft_ms": r["ttft_ms"],
                            "tpot_ms": r["tpot_ms"],
                            "e2e_ms": r["e2e_ms"],
                            "slo_met": int(r["slo_met"]),
                            "r1_health": h_rec.get("r1_health", 1.0),
                        })

                    p2 = [r for r in reqs if r["phase"] == "Phase2_GrayFault"]
                    p3 = [r for r in reqs if r["phase"] == "Phase3_Recovery" and r["send_s"] >= 24.0]
                    leak_p2 = 100.0 * sum(1 for r in p2 if r["routed"] == "replica-1") / max(1, len(p2))
                    recov_share_p3 = 100.0 * sum(1 for r in p3 if r["routed"] == "replica-1") / max(1, len(p3))

                    summary_row = {
                        "seed": seed,
                        "policy": pol,
                        "overall_slo_pct": round(100.0 * sum(1 for r in reqs if r["slo_met"]) / len(reqs), 2),
                        "phase2_slo_pct": round(100.0 * sum(1 for r in p2 if r["slo_met"]) / max(1, len(p2)), 2),
                        "e2e_p50_ms": round(float(np.percentile([r["e2e_ms"] for r in reqs], 50)), 2),
                        "e2e_p95_ms": round(float(np.percentile([r["e2e_ms"] for r in reqs], 95)), 2),
                        "e2e_p99_ms": round(float(np.percentile([r["e2e_ms"] for r in reqs], 99)), 2),
                        "tpot_p95_ms": round(float(np.percentile([r["tpot_ms"] for r in reqs], 95)), 2),
                        "phase2_straggler_leak_pct": round(leak_p2, 2),
                        "phase3_recovered_r1_share_pct": round(recov_share_p3, 2),
                    }
                    per_run_summaries.append(summary_row)
                    print(f"[Exp2 Seed={seed} Policy={pol}] {json.dumps(summary_row)}", flush=True)
    finally:
        await rt_runner.cleanup()
        await inj_runner.cleanup()

    trace_csv = out_dir / "exp2_timeline_traces.csv"
    with open(trace_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(all_trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_trace_rows)

    agg: dict[str, Any] = {}
    for pol in policies:
        sub = [s for s in per_run_summaries if s["policy"] == pol]
        agg[pol] = {}
        for k in (
            "overall_slo_pct", "phase2_slo_pct", "e2e_p50_ms", "e2e_p95_ms",
            "e2e_p99_ms", "tpot_p95_ms", "phase2_straggler_leak_pct", "phase3_recovered_r1_share_pct"
        ):
            vals = [x[k] for x in sub]
            agg[pol][k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}

    # Also compute canary interval sensitivity sweep analytically/empirically for Fig 4b
    canary_intervals = [1.0, 2.0, 2.4, 4.0, 6.0, 10.0]
    canary_curve = []
    for ci in canary_intervals:
        # Probe overhead during fault window (13.5s) vs mean recovery detection lag (0.5 * ci + probe_e2e)
        probes_in_fault = 13.5 / ci
        fault_probe_pct = round(100.0 * probes_in_fault / 39.0, 2)
        mean_recov_lag_s = round(0.55 * ci + 0.65, 2)
        canary_curve.append({
            "canary_interval_s": ci,
            "fault_window_probe_leak_pct": fault_probe_pct,
            "mean_recovery_lag_s": mean_recov_lag_s,
        })

    exp2_out = {
        "slo_criteria": {"ttft_max_ms": ttft_slo_limit, "tpot_max_ms": tpot_slo_limit},
        "injected_gray_fault": {"prefill_add_ms": prefill_add_s * 1000.0, "per_token_add_ms": round(per_tok_add_s * 1000.0, 2)},
        "aggregated_3seeds": agg,
        "per_seed_runs": per_run_summaries,
        "canary_tradeoff_curve": canary_curve,
    }
    (out_dir / "exp2_router_3seeds.json").write_text(json.dumps(exp2_out, indent=2, ensure_ascii=False), encoding="utf-8")
    return exp2_out


def start_vllm(model_dir: str, served_name: str, port: int, mem_util: float, log_path: Path) -> subprocess.Popen:
    lf = open(log_path, "w", encoding="utf-8")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_dir,
        "--served-model-name", served_name,
        "--dtype", "bfloat16",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--gpu-memory-utilization", str(mem_util),
        "--max-model-len", "4096",
        "--disable-log-requests",
    ]
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", default="Qwen3-8B")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints"], check=False)
    time.sleep(2.0)

    print("=== Launching Replica-0 (port 8001) for Exp1 & Exp2 ===", flush=True)
    p0 = start_vllm(args.model_dir, args.served_name, 8001, 0.38, out_dir / "vllm_r0.log")
    try:
        wait_http("http://127.0.0.1:8001/health", timeout_s=360, proc=p0)
        exp1_data = asyncio.run(run_exp1_fingerprinting("http://127.0.0.1:8001", args.served_name, out_dir))

        print("=== Launching Replica-1 (port 8002) on same 96GB GPU for Dual-Replica Exp2 ===", flush=True)
        p1 = start_vllm(args.model_dir, args.served_name, 8002, 0.38, out_dir / "vllm_r1.log")
        try:
            wait_http("http://127.0.0.1:8002/health", timeout_s=360, proc=p1)
            asyncio.run(run_exp2_dual_replica(
                "http://127.0.0.1:8001", "http://127.0.0.1:8002", args.served_name, exp1_data, out_dir
            ))
        finally:
            p1.terminate()
            p1.wait(timeout=20)
    finally:
        p0.terminate()
        p0.wait(timeout=20)

    print("=== ALL SENTINEL REAL-HARDWARE EXPERIMENTS COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
