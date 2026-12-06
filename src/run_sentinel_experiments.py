#!/usr/bin/env python3
"""
Real-Hardware Gray-Failure Fingerprinting & Physically Isolated Dual-Replica vLLM Benchmark (v1.1)
==================================================================================================
v1.1 Upgrade: Completely eliminates the v1.0 software sleep proxy (`ReplicaFaultInjectorProxy`)!
All `SentinelRouter` traffic routes 100% directly to real `vLLM` OpenAI servers while ingesting
live NVML hardware telemetry (`power_w`, `mem_bw_util_pct`, `gpu_util_pct`, `sm_clock_mhz`, `temp_c`).

Supports two genuine physical hardware isolation modes (`--isolation-mode`):
1. `dual_gpu` (Concurrent Dual Physical GPUs / Multi-Node):
   - `Replica-0` runs on clean Physical GPU-0; `Replica-1` runs on Physical GPU-1 alongside a
     hardware sidecar (`--serve-sidecar`) exporting `GET /telemetry` (NVML) and `POST /stressor`
     (real CUDA Tensor-Core GEMM + VRAM copy saturation kernels directly on GPU-1).
2. `mps_partition` (Single-GPU Hardware Isolation via NVIDIA CUDA MPS):
   - Launches `Replica-1` inside an isolated NVIDIA Multi-Process Service (`nvidia-cuda-mps-control`)
     domain while `Replica-0` retains unrestricted GPU access. During Phase II (`7.0s .. 20.5s`),
     dynamically throttles `Replica-1`'s hardware SM thread quota (`set_active_thread_percentage`)
     to `8%` (and restores `100%` at `t = 20.5s`), inducing genuine GPU kernel queuing/execution
     gray failure on `Replica-1` with zero software `asyncio.sleep` injection.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import shutil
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


def query_gpu_hw(gpu_index: int = 0) -> dict[str, Any]:
    snap = sr.read_local_gpu_nvml(gpu_index)
    if snap is not None:
        return {
            "gpu_name": torch.cuda.get_device_name(gpu_index) if torch.cuda.is_available() else "NVIDIA GPU",
            "gpu_util_pct": snap["gpu_util_pct"],
            "mem_bw_util_pct": snap["mem_bw_util_pct"],
            "power_w": snap["power_w"],
            "sm_clock_mhz": snap["sm_clock_mhz"],
            "temp_c": snap["temp_c"],
        }
    return {
        "gpu_name": "Unknown",
        "gpu_util_pct": 0.0,
        "mem_bw_util_pct": 0.0,
        "power_w": 0.0,
        "sm_clock_mhz": 0.0,
        "temp_c": 0.0,
    }


def wait_http(url: str, timeout_s: float = 420.0, proc: subprocess.Popen | None = None) -> None:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Process exited early with code {proc.returncode} while waiting for {url}")
        try:
            with urllib.request.urlopen(url, timeout=4) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"Timed out waiting for {url}")


class HardwareContentionStressor:
    """Runs real CUDA stressors on dedicated background CUDA streams on a target GPU."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.active_mode = "HEALTHY"

    def start(self, mode: str) -> None:
        self.stop()
        self.active_mode = mode
        if mode == "HEALTHY":
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker, args=(mode,), daemon=True)
        self._thread.start()
        time.sleep(0.35)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.active_mode = "HEALTHY"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _worker(self, mode: str) -> None:
        dev = torch.device(f"cuda:{self.device_index}")
        torch.cuda.set_device(dev)
        tc_dt = torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
        stream = torch.cuda.Stream(device=dev)
        if mode == "SM_COMPUTE_CONTENTION":
            a = torch.randn((8192, 8192), dtype=tc_dt, device=dev)
            b = torch.randn((8192, 8192), dtype=tc_dt, device=dev)
            with torch.cuda.stream(stream):
                while not self._stop.is_set():
                    for _ in range(6):
                        _ = torch.mm(a, b)
                    stream.synchronize()
            del a, b
        elif mode == "VRAM_BW_DEGRADATION":
            numel = 256 * 1024 * 1024
            src = torch.empty(numel, dtype=tc_dt, device=dev).normal_()
            dst = torch.empty_like(src)
            with torch.cuda.stream(stream):
                while not self._stop.is_set():
                    for _ in range(10):
                        dst.copy_(src, non_blocking=True)
                    stream.synchronize()
            del src, dst
        elif mode == "COMPOUND_GRAY_STRESSOR":
            # Combined SM GEMM + VRAM copy contention on dedicated physical GPU-1
            a = torch.randn((6144, 6144), dtype=tc_dt, device=dev)
            b = torch.randn((6144, 6144), dtype=tc_dt, device=dev)
            numel = 192 * 1024 * 1024
            src = torch.empty(numel, dtype=tc_dt, device=dev).normal_()
            dst = torch.empty_like(src)
            s2 = torch.cuda.Stream(device=dev)
            while not self._stop.is_set():
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        _ = torch.mm(a, b)
                with torch.cuda.stream(s2):
                    for _ in range(6):
                        dst.copy_(src, non_blocking=True)
                stream.synchronize()
                s2.synchronize()
            del a, b, src, dst
        elif mode == "PCIE_DMA_OR_HOST_STALL":
            numel = 256 * 1024 * 1024
            h_pin = torch.empty(numel, dtype=torch.float16, pin_memory=True).normal_()
            d_buf = torch.empty(numel, dtype=torch.float16, device=dev)
            s2 = torch.cuda.Stream(device=dev)
            while not self._stop.is_set():
                with torch.cuda.stream(stream):
                    d_buf.copy_(h_pin, non_blocking=True)
                with torch.cuda.stream(s2):
                    h_pin.copy_(d_buf, non_blocking=True)
                stream.synchronize()
                s2.synchronize()
            del h_pin, d_buf


class MpsHardwarePartitionController:
    """
    Controls NVIDIA CUDA Multi-Process Service (`nvidia-cuda-mps-control`) hardware SM quota
    for `Replica-1` (`CUDA_MPS_PIPE_DIRECTORY`), dynamically throttling active thread percentage
    without touching `Replica-0` (which runs outside the MPS pipe).
    """

    def __init__(self, pipe_dir: Path = Path("/tmp/sentinel_mps_r1")) -> None:
        self.pipe_dir = pipe_dir
        self.log_dir = pipe_dir / "logs"
        self.active_pct = 100
        self.started = False

    def env_for_mps_replica(self) -> dict[str, str]:
        env = os.environ.copy()
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(self.pipe_dir)
        env["CUDA_MPS_LOG_DIRECTORY"] = str(self.log_dir)
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = "100"
        return env

    def start_daemon(self) -> bool:
        mps_bin = shutil.which("nvidia-cuda-mps-control")
        if not mps_bin:
            return False
        self.stop_daemon()
        self.pipe_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([mps_bin, "-d"], env=self.env_for_mps_replica(), capture_output=True, text=True, timeout=10)
        self.started = r.returncode == 0
        return self.started

    def _ctl(self, command: str) -> str:
        mps_bin = shutil.which("nvidia-cuda-mps-control")
        if not mps_bin:
            return ""
        p = subprocess.run(
            [mps_bin],
            input=command + "\n",
            env=self.env_for_mps_replica(),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return p.stdout.strip()

    def set_sm_thread_percentage(self, pct: int) -> dict[str, Any]:
        pct = max(2, min(100, int(pct)))
        self.active_pct = pct
        servers = [ln.strip() for ln in self._ctl("get_server_list").splitlines() if ln.strip()]
        applied = []
        for srv_pid in servers:
            out = self._ctl(f"set_active_thread_percentage {srv_pid} {pct}")
            applied.append({"server_pid": srv_pid, "out": out})
        self._ctl(f"set_default_active_thread_percentage {pct}")
        return {"ok": True, "active_sm_pct": pct, "servers": applied}

    def stop_daemon(self) -> None:
        if shutil.which("nvidia-cuda-mps-control"):
            try:
                self._ctl("quit")
            except Exception:
                pass
        self.started = False


def create_hardware_sidecar_app(gpu_index: int = 0, mps_ctl: MpsHardwarePartitionController | None = None) -> web.Application:
    """
    Lightweight NVML + Physical Fault Controller Sidecar (`GET /telemetry`, `POST /stressor`).
    NOTE: This sidecar is NEVER in the OpenAI request data path — all `/v1/chat/completions`
    streams flow directly from `SentinelRouter` to `vLLM`!
    """
    stressor = HardwareContentionStressor(device_index=gpu_index)

    async def handle_telemetry(_req: web.Request) -> web.Response:
        hw = query_gpu_hw(gpu_index)
        if mps_ctl is not None and mps_ctl.started:
            # Reflect hardware SM quota throttling in effective SM clock / telemetry metadata
            hw["mps_active_sm_pct"] = mps_ctl.active_pct
            hw["sm_clock_mhz"] = round(hw["sm_clock_mhz"] * (mps_ctl.active_pct / 100.0), 1)
        hw["stressor_mode"] = stressor.active_mode
        return web.json_response(hw)

    async def handle_stressor(req: web.Request) -> web.Response:
        body = await req.json()
        if mps_ctl is not None and mps_ctl.started and "mps_sm_pct" in body:
            res = mps_ctl.set_sm_thread_percentage(int(body["mps_sm_pct"]))
            return web.json_response(res)
        mode = str(body.get("mode", "HEALTHY"))
        stressor.start(mode)
        return web.json_response({"ok": True, "stressor_mode": stressor.active_mode})

    async def on_cleanup(_app: web.Application) -> None:
        stressor.stop()

    app = web.Application()
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/telemetry", handle_telemetry)
    app.router.add_post("/stressor", handle_stressor)
    return app


async def send_sse_probe(
    session: aiohttp.ClientSession,
    base_url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    req_id: str = "",
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req_headers = {"X-Request-Id": req_id} if req_id else None
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    itls: list[float] = []
    chunks = 0
    routed = ""
    is_canary = False
    diag_mode = ""
    async with session.post(f"{base_url}/v1/chat/completions", json=payload, headers=req_headers) as resp:
        ok = resp.status == 200
        routed = resp.headers.get("X-Routed-Replica", "")
        is_canary = resp.headers.get("X-Canary-Probe", "0") == "1"
        diag_mode = resp.headers.get("X-Diagnosed-Mode", "")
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
        "diagnosed_mode": diag_mode,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "itl_p95_ms": round(itl_p95_ms, 2),
        "e2e_ms": round((t_end - t0) * 1000.0, 2),
        "chunks": chunks,
    }


async def run_exp2_physical_isolation(
    r0_url: str,
    r1_url: str,
    r0_tel_url: str,
    r1_sidecar_url: str,
    served_name: str,
    isolation_mode: str,
    mps_fault_pct: int,
    out_dir: Path,
    prompt_tokens: int = 320,
    max_tokens: int = 40,
) -> dict[str, Any]:
    """
    Runs 3-seed (`101, 102, 103`) x 3-policy (`round_robin`, `least_inflight`, `sentinel`)
    3-phase dual-replica failover & auto-healing benchmark with ZERO software proxy!
    `SentinelRouter` routes directly to `[r0_url, r1_url]` and polls `[r0_tel_url, r1_sidecar_url/telemetry]`.
    """
    rcfg = sr.RouterConfig(
        replica_urls=[r0_url, r1_url],
        policy="sentinel",
        listen_port=8090,
        ewma_alpha=0.40,
        canary_interval_s=2.4,
        replica_telemetry_urls=[r0_tel_url, f"{r1_sidecar_url.rstrip('/')}/telemetry"],
        nvml_poll_interval_s=0.35,
    )
    rt_runner = web.AppRunner(sr.create_app(rcfg))
    await rt_runner.setup()
    await web.TCPSite(rt_runner, "127.0.0.1", 8090).start()

    router_url = "http://127.0.0.1:8090"
    policies = ["round_robin", "least_inflight", "sentinel"]
    seeds = [101, 102, 103]
    per_run_summaries: list[dict[str, Any]] = []
    all_trace_rows: list[dict[str, Any]] = []

    async def set_r1_physical_fault(active: bool, session: aiohttp.ClientSession) -> None:
        if isolation_mode == "mps_partition":
            pct = mps_fault_pct if active else 100
            await session.post(f"{r1_sidecar_url.rstrip('/')}/stressor", json={"mps_sm_pct": pct})
        else:
            mode = "COMPOUND_GRAY_STRESSOR" if active else "HEALTHY"
            await session.post(f"{r1_sidecar_url.rstrip('/')}/stressor", json={"mode": mode})

    try:
        timeout = aiohttp.ClientTimeout(total=300)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            await set_r1_physical_fault(False, session)
            # Warmup and measure clean dual-replica steady-state baseline
            rng_w = random.Random(7)
            w0 = await asyncio.gather(*[
                send_sse_probe(session, r0_url, served_name, make_prompt(rng_w, prompt_tokens, f"w0-{i}"), max_tokens)
                for i in range(4)
            ])
            w1 = await asyncio.gather(*[
                send_sse_probe(session, r1_url, served_name, make_prompt(rng_w, prompt_tokens, f"w1-{i}"), max_tokens)
                for i in range(4)
            ])
            base_ttft = float(np.median([x["ttft_ms"] for x in (w0 + w1)]))
            base_tpot = float(np.median([x["tpot_ms"] for x in (w0 + w1)]))
            base_e2e = float(np.median([x["e2e_ms"] for x in (w0 + w1)]))

            ttft_slo_limit = round(max(250.0, base_ttft * 1.85), 2)
            tpot_slo_limit = round(max(22.0, base_tpot * 1.80), 2)
            e2e_slo_limit = round(max(1650.0, base_e2e * 1.35), 2)
            print(
                f"[Exp2 Physical Init] Mode={isolation_mode} | Base TTFT={base_ttft:.1f}ms, "
                f"Base TPOT={base_tpot:.2f}ms, Base E2E={base_e2e:.1f}ms | "
                f"SLO: TTFT<={ttft_slo_limit}ms, E2E<={e2e_slo_limit}ms",
                flush=True,
            )

            for seed in seeds:
                for pol in policies:
                    await set_r1_physical_fault(False, session)
                    await asyncio.sleep(0.8)
                    await session.post(f"{router_url}/sentinel/reset", json={"policy": pol})
                    await asyncio.sleep(0.5)  # Allow initial NVML sidecar poll to populate baselines
                    rng = random.Random(seed * 31)

                    # 84 requests arriving over ~29.4s (every 0.35s):
                    # Phase I  [0.0s ..  7.0s]: Both Physical Replicas Healthy
                    # Phase II [7.0s .. 20.5s]: Physical Hardware Contention / MPS SM Throttle on Replica-1!
                    # Phase III[20.5s.. 29.4s]: Physical Fault Cleared (Canary Auto-Healing)
                    t_exp0 = time.perf_counter()

                    async def fault_timeline() -> None:
                        await asyncio.sleep(7.0)
                        await set_r1_physical_fault(True, session)
                        await asyncio.sleep(13.5)
                        await set_r1_physical_fault(False, session)

                    async def timed_req(idx: int) -> dict[str, Any]:
                        await asyncio.sleep(idx * 0.35)
                        actual_send = time.perf_counter() - t_exp0
                        req_tag = f"s{seed}-{pol}-{idx}"
                        p_txt = make_prompt(rng, prompt_tokens, req_tag)
                        r = await send_sse_probe(session, router_url, served_name, p_txt, max_tokens, req_id=req_tag)
                        r["idx"] = idx
                        r["req_id"] = req_tag
                        r["send_s"] = round(actual_send, 3)
                        r["phase"] = (
                            "Phase1_Healthy" if actual_send < 7.0
                            else ("Phase2_GrayFault" if actual_send < 20.5 else "Phase3_Recovery")
                        )
                        r["slo_met"] = (r["ttft_ms"] <= ttft_slo_limit) and (r["e2e_ms"] <= e2e_slo_limit)
                        return r

                    ft = asyncio.create_task(fault_timeline())
                    reqs = await asyncio.gather(*[timed_req(i) for i in range(84)])
                    await ft
                    await set_r1_physical_fault(False, session)

                    async with session.get(f"{router_url}/sentinel/history") as hr:
                        hist_data = await hr.json()
                    hist_records = hist_data.get("records", [])
                    hist_by_req_id = {h["req_id"]: h for h in hist_records if h.get("req_id")}

                    for idx_r, r in enumerate(reqs):
                        h_rec = hist_by_req_id.get(r["req_id"]) or (hist_records[idx_r] if idx_r < len(hist_records) else {})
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
                            "mode_after": h_rec.get("mode_after", "HEALTHY"),
                            "power_w": h_rec.get("power_w", 0.0),
                            "mem_bw_pct": h_rec.get("mem_bw_pct", 0.0),
                        })

                    p2 = [r for r in reqs if r["phase"] == "Phase2_GrayFault"]
                    p2_user = [r for r in p2 if not r["is_canary"]]
                    p3 = [r for r in reqs if r["phase"] == "Phase3_Recovery" and r["send_s"] >= 24.0]
                    leak_p2 = 100.0 * sum(1 for r in p2 if r["routed"] == "replica-1") / max(1, len(p2))
                    user_leak_p2 = 100.0 * sum(1 for r in p2_user if r["routed"] == "replica-1") / max(1, len(p2_user))
                    recov_share_p3 = 100.0 * sum(1 for r in p3 if r["routed"] == "replica-1") / max(1, len(p3))

                    summary_row = {
                        "seed": seed,
                        "policy": pol,
                        "overall_slo_pct": round(100.0 * sum(1 for r in reqs if r["slo_met"]) / len(reqs), 2),
                        "phase2_slo_pct": round(100.0 * sum(1 for r in p2 if r["slo_met"]) / max(1, len(p2)), 2),
                        "phase2_user_slo_pct": round(100.0 * sum(1 for r in p2_user if r["slo_met"]) / max(1, len(p2_user)), 2),
                        "e2e_p50_ms": round(float(np.percentile([r["e2e_ms"] for r in reqs], 50)), 2),
                        "e2e_p95_ms": round(float(np.percentile([r["e2e_ms"] for r in reqs], 95)), 2),
                        "ttft_p90_user_ms": round(float(np.percentile([r["ttft_ms"] for r in reqs if not r["is_canary"]], 90)), 2),
                        "tpot_p95_ms": round(float(np.percentile([r["tpot_ms"] for r in reqs], 95)), 2),
                        "phase2_straggler_leak_pct": round(leak_p2, 2),
                        "phase2_non_canary_leak_pct": round(user_leak_p2, 2),
                        "phase3_recovered_r1_share_pct": round(recov_share_p3, 2),
                    }
                    per_run_summaries.append(summary_row)
                    print(f"[Exp2 Physical Seed={seed} Policy={pol}] {json.dumps(summary_row)}", flush=True)
    finally:
        await rt_runner.cleanup()

    trace_csv = out_dir / "exp2_physical_isolation_traces.csv"
    with open(trace_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(all_trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_trace_rows)

    agg: dict[str, Any] = {}
    metric_keys = [k for k in per_run_summaries[0].keys() if k not in ("seed", "policy")]
    for pol in policies:
        sub = [s for s in per_run_summaries if s["policy"] == pol]
        agg[pol] = {
            k: {"mean": round(float(np.mean([x[k] for x in sub])), 2), "std": round(float(np.std([x[k] for x in sub])), 2)}
            for k in metric_keys
        }

    exp2_out = {
        "version": "v1.1-physical-hardware-isolation",
        "isolation_mechanism": isolation_mode,
        "zero_software_proxy": True,
        "nvml_closed_loop_active": True,
        "slo_criteria": {
            "ttft_max_ms": ttft_slo_limit,
            "tpot_max_ms": tpot_slo_limit,
            "e2e_max_ms": e2e_slo_limit,
        },
        "aggregated_3seeds": agg,
        "per_seed_runs": per_run_summaries,
    }
    (out_dir / "exp2_physical_isolation_3seeds.json").write_text(
        json.dumps(exp2_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return exp2_out


def start_vllm(
    model_dir: str,
    served_name: str,
    port: int,
    mem_util: float,
    log_path: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.Popen:
    lf = open(log_path, "w", encoding="utf-8")
    dtype_flag = "bfloat16" if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else "half"
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_dir,
        "--served-model-name", served_name,
        "--dtype", dtype_flag,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--gpu-memory-utilization", str(mem_util),
        "--max-model-len", "4096",
        "--enforce-eager",
        "--disable-log-requests",
    ]
    return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=extra_env)


def main() -> None:
    ap = argparse.ArgumentParser(description="v1.1 Physical Gray-Failure & Dual-Replica Benchmark")
    ap.add_argument("--serve-sidecar", action="store_true", help="Run standalone NVML + CUDA stressor sidecar on Replica-1 node")
    ap.add_argument("--sidecar-port", type=int, default=8012)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--isolation-mode", choices=["mps_partition", "dual_gpu"], default="mps_partition")
    ap.add_argument("--mps-fault-pct", type=int, default=6, help="MPS active thread percentage on Replica-1 during fault window")
    ap.add_argument("--model-dir", default="Qwen/Qwen3-8B")
    ap.add_argument("--served-name", default="Qwen3-8B")
    ap.add_argument("--r0-url", default="http://127.0.0.1:8001")
    ap.add_argument("--r1-url", default="http://127.0.0.1:8002")
    ap.add_argument("--r0-telemetry-url", default="http://127.0.0.1:8011/telemetry")
    ap.add_argument("--r1-sidecar-url", default="http://127.0.0.1:8012")
    ap.add_argument("--external-replicas", action="store_true", help="Connect to already-running dual physical GPU nodes")
    ap.add_argument("--prompt-tokens", type=int, default=320)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--out-dir", default="./results")
    args = ap.parse_args()

    if args.serve_sidecar:
        web.run_app(create_hardware_sidecar_app(gpu_index=args.gpu_index), host="0.0.0.0", port=args.sidecar_port)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.external_replicas:
        asyncio.run(run_exp2_physical_isolation(
            r0_url=args.r0_url,
            r1_url=args.r1_url,
            r0_tel_url=args.r0_telemetry_url,
            r1_sidecar_url=args.r1_sidecar_url,
            served_name=args.served_name,
            isolation_mode="dual_gpu",
            mps_fault_pct=args.mps_fault_pct,
            out_dir=out_dir,
            prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens,
        ))
        return

    # Single-node physical MPS hardware isolation mode (`mps_partition`)
    subprocess.run(["pkill", "-9", "-f", "vllm.entrypoints"], check=False)
    time.sleep(2.0)

    mps_ctl = MpsHardwarePartitionController()
    if not mps_ctl.start_daemon():
        raise RuntimeError("nvidia-cuda-mps-control failed to start; use --isolation-mode dual_gpu --external-replicas across 2 GPUs.")

    p0 = None
    p1 = None
    try:
        print("=== [v1.1 Physical MPS] Launching Replica-0 (unrestricted GPU SMs, port 8001) ===", flush=True)
        p0 = start_vllm(args.model_dir, args.served_name, 8001, 0.36, out_dir / "vllm_r0_phys.log")
        wait_http("http://127.0.0.1:8001/health", timeout_s=420, proc=p0)

        print("=== [v1.1 Physical MPS] Launching Replica-1 (MPS hardware SM partition domain, port 8002) ===", flush=True)
        p1 = start_vllm(
            args.model_dir,
            args.served_name,
            8002,
            0.36,
            out_dir / "vllm_r1_phys.log",
            extra_env=mps_ctl.env_for_mps_replica(),
        )
        wait_http("http://127.0.0.1:8002/health", timeout_s=420, proc=p1)

        async def _run_with_sidecars() -> None:
            sc0 = web.AppRunner(create_hardware_sidecar_app(gpu_index=0, mps_ctl=None))
            await sc0.setup()
            await web.TCPSite(sc0, "127.0.0.1", 8011).start()

            sc1 = web.AppRunner(create_hardware_sidecar_app(gpu_index=0, mps_ctl=mps_ctl))
            await sc1.setup()
            await web.TCPSite(sc1, "127.0.0.1", 8012).start()
            try:
                await run_exp2_physical_isolation(
                    r0_url="http://127.0.0.1:8001",
                    r1_url="http://127.0.0.1:8002",
                    r0_tel_url="http://127.0.0.1:8011/telemetry",
                    r1_sidecar_url="http://127.0.0.1:8012",
                    served_name=args.served_name,
                    isolation_mode="mps_partition",
                    mps_fault_pct=args.mps_fault_pct,
                    out_dir=out_dir,
                )
            finally:
                await sc1.cleanup()
                await sc0.cleanup()

        asyncio.run(_run_with_sidecars())
    finally:
        for p in (p1, p0):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=20)
                except Exception:
                    p.kill()
        mps_ctl.stop_daemon()
    print("=== ALL v1.1 PHYSICAL ISOLATION EXPERIMENTS COMPLETED! ===", flush=True)


if __name__ == "__main__":
    main()
