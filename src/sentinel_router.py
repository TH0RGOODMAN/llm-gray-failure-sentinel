#!/usr/bin/env python3
"""
SentinelRouter: Cross-Layer NVML + Passive SSE Telemetry Gray-Failure Detection & Self-Healing Router
=====================================================================================================
Addresses silent "gray failures" (SM Tensor-Core contention, thermal/clock throttling, HBM/GDDR7
bandwidth saturation, or PCIe host-device stalls) in multi-replica OpenAI-compatible LLM inference
clusters where `/health` continues returning HTTP 200 OK while tail TTFT/TPOT degrades 2x-5x.

v1.1 Closed-Loop Capabilities:
- Lightweight NVML Hardware Telemetry Ingestion:
  1) Local in-process `pynvml` / `nvidia-smi` async background poller (`--enable-nvml`, `--replica-gpus`),
  2) Remote per-replica HTTP sidecar polling (`--telemetry-urls`) or `X-Replica-Telemetry` response headers,
  3) Push webhook (`POST /sentinel/telemetry`) for distributed GPU node agents.
- Cross-layer fault mode decoupling (`classify_cross_layer_mode`) breaking CUDA time-slicing ambiguity
  between `SM_COMPUTE_CONTENTION` and `VRAM_BW_DEGRADATION`, with automatic fallback to Roofline
  latency-ratio classification (`classify_fault_mode`) when hardware sensors are unavailable.
- Sub-second straggler isolation (live in-flight stall penalty + mid-stream TTFT quarantine) and
  bounded single-request periodic canary probing for fast post-fault auto-healing.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import aiohttp
from aiohttp import web

try:
    import pynvml  # type: ignore[import-not-found]

    HAS_PYNVML = True
except Exception:
    pynvml = None  # type: ignore[assignment]
    HAS_PYNVML = False


def classify_fault_mode(ttft_ratio: float, tpot_ratio: float, jitter_ratio: float = 1.0) -> str:
    """
    Latency-only Roofline sensitivity classifier (used when NVML sensors are unavailable):
    - Prefill (`TTFT`) is Tensor-Core compute-bound -> disproportionate TTFT spike indicates SM contention.
    - Decode (`TPOT`) is VRAM bandwidth-bound -> disproportionate TPOT inflation indicates memory-BW throttle.
    - High transient TTFT/ITL burstiness without sustained TPOT shift indicates PCIe/DMA or host stall.
    """
    if ttft_ratio < 1.38 and tpot_ratio < 1.32 and jitter_ratio < 1.55:
        return "HEALTHY"
    if tpot_ratio >= 1.45 and tpot_ratio >= ttft_ratio * 0.72:
        return "VRAM_BW_DEGRADATION"
    if ttft_ratio >= 1.55 and ttft_ratio > tpot_ratio * 1.25:
        return "SM_COMPUTE_CONTENTION"
    return "PCIE_DMA_OR_HOST_STALL"


def classify_cross_layer_mode(
    ttft_ratio: float,
    tpot_ratio: float,
    jitter_ratio: float,
    power_w: float,
    mem_bw_util_pct: float,
    base_power_w: float,
    base_mem_bw_pct: float,
    sm_clock_mhz: float = 0.0,
    base_sm_clock_mhz: float = 0.0,
) -> str:
    """
    Cross-layer gray-failure classifier fusing passive SSE latency ratios with lightweight NVML
    physical telemetry (GPU power draw, memory-controller utilization, and SM clock frequency).
    Breaks the ~2.1x symmetric TTFT/TPOT CUDA time-slicing overlap between SM GEMM contention
    and VRAM bandwidth saturation.
    """
    clock_throttled = (
        base_sm_clock_mhz > 300.0
        and sm_clock_mhz > 0.0
        and (sm_clock_mhz / base_sm_clock_mhz) < 0.75
        and (ttft_ratio >= 1.18 or tpot_ratio >= 1.15)
    )
    if ttft_ratio >= 1.50 or tpot_ratio >= 1.48 or clock_throttled:
        pwr_surge = base_power_w > 15.0 and power_w >= max(base_power_w * 1.15, base_power_w + 8.0)
        mem_starved = base_mem_bw_pct > 25.0 and mem_bw_util_pct < base_mem_bw_pct * 0.85
        # Power-capped GPUs (e.g., 72W L4 or 150-250W A10G/L40S) cannot exceed TDP under GEMM contention;
        # instead, Tensor-Core power draw forces SM boost clocks down >12% without saturating VRAM BW.
        power_cap_clock_droop = (
            base_sm_clock_mhz > 300.0
            and sm_clock_mhz > 0.0
            and (sm_clock_mhz / base_sm_clock_mhz) < 0.88
            and mem_bw_util_pct < max(85.0, base_mem_bw_pct * 1.03)
        )
        if pwr_surge or mem_starved or clock_throttled or power_cap_clock_droop:
            return "SM_COMPUTE_CONTENTION"
        return "VRAM_BW_DEGRADATION"

    mem_dropped_mild = base_mem_bw_pct > 30.0 and mem_bw_util_pct < base_mem_bw_pct * 0.92
    if (
        jitter_ratio >= 1.25
        or (mem_dropped_mild and (tpot_ratio >= 1.08 or ttft_ratio >= 1.10))
        or tpot_ratio >= 1.25
    ):
        return "PCIE_DMA_OR_HOST_STALL"
    return "HEALTHY"


def read_local_gpu_nvml(gpu_index: int = 0) -> dict[str, float] | None:
    """Reads instantaneous lightweight NVML counters for `gpu_index` (~0.1 ms via pynvml)."""
    if HAS_PYNVML:
        try:
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            pwr_w = float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            clk = float(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
            temp = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
            return {
                "power_w": round(pwr_w, 2),
                "gpu_util_pct": float(util.gpu),
                "mem_bw_util_pct": float(util.memory),
                "sm_clock_mhz": round(clk, 1),
                "temp_c": round(temp, 1),
            }
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=power.draw,utilization.gpu,utilization.memory,clocks.current.sm,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        ).strip()
        if not out:
            return None
        parts = [x.strip() for x in out.splitlines()[0].split(",")]
        return {
            "power_w": float(parts[0]),
            "gpu_util_pct": float(parts[1]),
            "mem_bw_util_pct": float(parts[2]),
            "sm_clock_mhz": float(parts[3]),
            "temp_c": float(parts[4]),
        }
    except Exception:
        return None


@dataclass
class ReplicaHealthState:
    replica_id: str
    url: str
    inflight: int = 0
    inflight_starts: list[float] = field(default_factory=list, repr=False)
    total_dispatched: int = 0
    canary_probes: int = 0
    baseline_ttft_ms: float = 120.0
    baseline_tpot_ms: float = 15.0
    baseline_itl_p95_ms: float = 18.0
    ewma_ttft_ms: float = 120.0
    ewma_tpot_ms: float = 15.0
    ewma_itl_p95_ms: float = 18.0
    health_score: float = 1.0
    quarantined: bool = False
    diagnosed_mode: str = "HEALTHY"
    last_dispatch_ts: float = 0.0
    calibrated_samples: int = 0
    # Cross-layer NVML hardware sensor state
    hw_telemetry_active: bool = False
    hw_last_update_ts: float = 0.0
    latest_power_w: float = 0.0
    latest_mem_bw_pct: float = 0.0
    latest_gpu_util_pct: float = 0.0
    latest_sm_clock_mhz: float = 0.0
    latest_temp_c: float = 0.0
    baseline_power_w: float = 0.0
    baseline_mem_bw_pct: float = 0.0
    baseline_sm_clock_mhz: float = 0.0
    _calib_ttfts: list[float] = field(default_factory=list, repr=False)
    _calib_tpots: list[float] = field(default_factory=list, repr=False)
    _calib_itls: list[float] = field(default_factory=list, repr=False)
    _calib_powers: list[float] = field(default_factory=list, repr=False)
    _calib_mem_bws: list[float] = field(default_factory=list, repr=False)
    _calib_clocks: list[float] = field(default_factory=list, repr=False)

    def ingest_hardware_telemetry(
        self,
        power_w: float,
        mem_bw_util_pct: float,
        gpu_util_pct: float = 0.0,
        sm_clock_mhz: float = 0.0,
        temp_c: float = 0.0,
    ) -> None:
        """Updates live NVML physical telemetry for this replica and calibrates nominal baselines."""
        self.hw_telemetry_active = True
        self.hw_last_update_ts = time.perf_counter()
        self.latest_power_w = float(power_w)
        self.latest_mem_bw_pct = float(mem_bw_util_pct)
        self.latest_gpu_util_pct = float(gpu_util_pct)
        self.latest_sm_clock_mhz = float(sm_clock_mhz)
        self.latest_temp_c = float(temp_c)

        is_active_sample = self.inflight > 0 or gpu_util_pct >= 5.0 or mem_bw_util_pct >= 5.0
        if is_active_sample and len(self._calib_powers) < 5 and not self.quarantined and self.health_score >= 0.85:
            if power_w > 1.0:
                self._calib_powers.append(float(power_w))
                sp = sorted(self._calib_powers)
                self.baseline_power_w = sp[len(sp) // 2]
            if mem_bw_util_pct >= 0.0:
                self._calib_mem_bws.append(float(mem_bw_util_pct))
                sm = sorted(self._calib_mem_bws)
                self.baseline_mem_bw_pct = sm[len(sm) // 2]
            if sm_clock_mhz > 100.0:
                self._calib_clocks.append(float(sm_clock_mhz))
                sc = sorted(self._calib_clocks)
                self.baseline_sm_clock_mhz = sc[len(sc) // 2]

    def update_from_stream(self, ttft_ms: float, tpot_ms: float | None, itl_p95_ms: float | None, alpha: float = 0.35) -> None:
        eff_tpot = tpot_ms if (tpot_ms is not None and tpot_ms > 0.1) else self.ewma_tpot_ms
        eff_itl = itl_p95_ms if (itl_p95_ms is not None and itl_p95_ms > 0.1) else eff_tpot

        if self.calibrated_samples < 5:
            self._calib_ttfts.append(ttft_ms)
            self._calib_tpots.append(eff_tpot)
            self._calib_itls.append(max(eff_tpot, eff_itl))
            self.calibrated_samples += 1
            # Use median of initial warmup observations as per-replica hardware baseline
            s_ttft = sorted(self._calib_ttfts)
            s_tpot = sorted(self._calib_tpots)
            s_itl = sorted(self._calib_itls)
            self.baseline_ttft_ms = max(10.0, s_ttft[len(s_ttft) // 2])
            self.baseline_tpot_ms = max(1.5, s_tpot[len(s_tpot) // 2])
            self.baseline_itl_p95_ms = max(self.baseline_tpot_ms, s_itl[len(s_itl) // 2])
            self.ewma_ttft_ms = self.baseline_ttft_ms
            self.ewma_tpot_ms = self.baseline_tpot_ms
            self.ewma_itl_p95_ms = self.baseline_itl_p95_ms
            return

        inst_ttft_r = ttft_ms / max(1.0, self.baseline_ttft_ms)
        inst_tpot_r = eff_tpot / max(0.5, self.baseline_tpot_ms)
        is_recovering = self.quarantined and (inst_ttft_r < 1.35 and inst_tpot_r < 1.32)
        if is_recovering:
            # Cap extreme historical spike carry-over so a genuinely healthy canary probe
            # restores the replica out of quarantine deterministically.
            self.ewma_ttft_ms = min(self.ewma_ttft_ms, 1.85 * self.baseline_ttft_ms)
            self.ewma_tpot_ms = min(self.ewma_tpot_ms, 1.75 * self.baseline_tpot_ms)
            self.ewma_itl_p95_ms = min(self.ewma_itl_p95_ms, 1.85 * self.baseline_itl_p95_ms)

        eff_alpha = 0.78 if is_recovering else alpha
        self.ewma_ttft_ms = (1.0 - eff_alpha) * self.ewma_ttft_ms + eff_alpha * ttft_ms
        self.ewma_tpot_ms = (1.0 - eff_alpha) * self.ewma_tpot_ms + eff_alpha * eff_tpot
        self.ewma_itl_p95_ms = (1.0 - eff_alpha) * self.ewma_itl_p95_ms + eff_alpha * eff_itl

        ttft_ratio = self.ewma_ttft_ms / max(1.0, self.baseline_ttft_ms)
        tpot_ratio = self.ewma_tpot_ms / max(0.5, self.baseline_tpot_ms)
        jitter_ratio = self.ewma_itl_p95_ms / max(0.5, self.baseline_itl_p95_ms)

        fresh_hw = self.hw_telemetry_active and (time.perf_counter() - self.hw_last_update_ts) <= 15.0
        if fresh_hw and self.baseline_power_w > 0.0:
            self.diagnosed_mode = classify_cross_layer_mode(
                ttft_ratio=ttft_ratio,
                tpot_ratio=tpot_ratio,
                jitter_ratio=jitter_ratio,
                power_w=self.latest_power_w,
                mem_bw_util_pct=self.latest_mem_bw_pct,
                base_power_w=self.baseline_power_w,
                base_mem_bw_pct=self.baseline_mem_bw_pct,
                sm_clock_mhz=self.latest_sm_clock_mhz,
                base_sm_clock_mhz=self.baseline_sm_clock_mhz,
            )
        else:
            self.diagnosed_mode = classify_fault_mode(ttft_ratio, tpot_ratio, jitter_ratio)

        # Composite latency + optional NVML physical sensor penalty
        excess = max(0.0, 0.45 * (ttft_ratio - 1.15) + 0.55 * (tpot_ratio - 1.12))
        if fresh_hw:
            # Proactive clock-throttling / thermal penalty under active load (ignoring idle P8 clock step-down)
            active_clock_droop = (
                self.baseline_sm_clock_mhz > 300.0
                and 0.0 < self.latest_sm_clock_mhz < 0.72 * self.baseline_sm_clock_mhz
                and (self.inflight > 0 or self.latest_gpu_util_pct >= 35.0 or ttft_ratio >= 1.15 or tpot_ratio >= 1.12)
                and (ttft_ratio >= 1.12 or tpot_ratio >= 1.10 or self.latest_temp_c >= 82.0)
            )
            if active_clock_droop:
                clk_drop = 0.72 - (self.latest_sm_clock_mhz / self.baseline_sm_clock_mhz)
                excess += 1.2 * clk_drop
            if self.latest_temp_c >= 85.0:
                excess += 0.08 * (self.latest_temp_c - 84.0)

        raw_h = math.exp(-1.85 * excess)
        self.health_score = round(max(0.03, min(1.0, raw_h)), 4)
        self.quarantined = self.health_score < 0.32


@dataclass
class RouterConfig:
    replica_urls: list[str]
    policy: str = "sentinel"  # round_robin | least_inflight | sentinel
    listen_host: str = "127.0.0.1"
    listen_port: int = 8090
    ewma_alpha: float = 0.38
    canary_interval_s: float = 2.6
    rng_seed: int = 42
    enable_local_nvml: bool = False
    replica_gpu_indices: list[int] | None = None
    replica_telemetry_urls: list[str] | None = None
    nvml_poll_interval_s: float = 0.5


class SentinelRouter:
    def __init__(self, cfg: RouterConfig) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.rng_seed)
        self.rr_cursor = 0
        self.replicas: list[ReplicaHealthState] = [
            ReplicaHealthState(replica_id=f"replica-{i}", url=u.rstrip("/"))
            for i, u in enumerate(cfg.replica_urls)
        ]
        self.session: aiohttp.ClientSession | None = None
        self._nvml_task: asyncio.Task[None] | None = None
        self.history: list[dict[str, Any]] = []
        self.t_start = time.perf_counter()

    async def start(self, app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=300, connect=10, sock_read=240)
        connector = aiohttp.TCPConnector(limit=256, keepalive_timeout=60)
        self.session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        if self.cfg.enable_local_nvml or self.cfg.replica_telemetry_urls:
            self._nvml_task = asyncio.create_task(self._nvml_poll_loop())

    async def cleanup(self, app: web.Application) -> None:
        if self._nvml_task is not None:
            self._nvml_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._nvml_task
            self._nvml_task = None
        if self.session:
            await self.session.close()

    async def _nvml_poll_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                # 1) Remote per-replica sidecar /telemetry endpoints (if configured)
                if self.cfg.replica_telemetry_urls and self.session is not None:
                    for idx, t_url in enumerate(self.cfg.replica_telemetry_urls):
                        if idx >= len(self.replicas) or not t_url:
                            continue
                        try:
                            async with self.session.get(t_url, timeout=aiohttp.ClientTimeout(total=1.2)) as tr:
                                if tr.status == 200:
                                    d = await tr.json()
                                    self.replicas[idx].ingest_hardware_telemetry(
                                        power_w=float(d.get("power_w", 0.0)),
                                        mem_bw_util_pct=float(d.get("mem_bw_util_pct", 0.0)),
                                        gpu_util_pct=float(d.get("gpu_util_pct", 0.0)),
                                        sm_clock_mhz=float(d.get("sm_clock_mhz", 0.0)),
                                        temp_c=float(d.get("temp_c", 0.0)),
                                    )
                        except Exception:
                            pass

                # 2) Local host NVML polling per replica GPU index
                if self.cfg.enable_local_nvml:
                    gpu_ids = self.cfg.replica_gpu_indices or list(range(len(self.replicas)))
                    for idx, rep in enumerate(self.replicas):
                        gid = gpu_ids[idx] if idx < len(gpu_ids) else gpu_ids[-1]
                        snap = await loop.run_in_executor(None, read_local_gpu_nvml, gid)
                        if snap is not None:
                            rep.ingest_hardware_telemetry(
                                power_w=snap["power_w"],
                                mem_bw_util_pct=snap["mem_bw_util_pct"],
                                gpu_util_pct=snap["gpu_util_pct"],
                                sm_clock_mhz=snap["sm_clock_mhz"],
                                temp_c=snap["temp_c"],
                            )
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(max(0.1, self.cfg.nvml_poll_interval_s))

    def select_replica(self) -> tuple[ReplicaHealthState, bool]:
        now = time.perf_counter()
        n = len(self.replicas)
        if self.cfg.policy == "round_robin":
            chosen = self.replicas[self.rr_cursor % n]
            self.rr_cursor += 1
            return chosen, False

        if self.cfg.policy == "least_inflight":
            chosen = min(self.replicas, key=lambda r: (r.inflight, r.total_dispatched))
            return chosen, False

        # Policy == "sentinel":
        # 1. Check if any quarantined replica is due for a single canary recovery probe
        healthy_pool = [r for r in self.replicas if not r.quarantined]
        for r in self.replicas:
            if r.quarantined and r.inflight == 0 and (now - r.last_dispatch_ts) >= self.cfg.canary_interval_s:
                if healthy_pool:
                    r.canary_probes += 1
                    return r, True

        candidates = healthy_pool if healthy_pool else self.replicas
        weights = []
        for r in candidates:
            # Live inflight stall penalty: discount replicas with silent prefill hang BEFORE stream completion
            stall_penalty = 1.0
            if r.calibrated_samples >= 4 and r.inflight_starts:
                oldest_wait_ms = (now - min(r.inflight_starts)) * 1000.0
                if oldest_wait_ms > 1.65 * r.baseline_ttft_ms:
                    stall_penalty = math.exp(-1.5 * (oldest_wait_ms / max(1.0, r.baseline_ttft_ms) - 1.65))
            w = ((r.health_score * stall_penalty) ** 2.5) / (1.0 + 0.65 * r.inflight)
            weights.append(max(1e-5, w))
        chosen = self.rng.choices(candidates, weights=weights, k=1)[0]
        return chosen, False

    async def handle_stats(self, request: web.Request) -> web.Response:
        return web.json_response({
            "policy": self.cfg.policy,
            "replicas": [asdict(r) for r in self.replicas],
            "history_len": len(self.history),
            "history_tail": self.history[-40:],
        })

    async def handle_telemetry_push(self, request: web.Request) -> web.Response:
        """Webhook allowing per-node NVML sidecars to push live physical GPU counters."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid_json"}, status=400)
        rep_id = str(body.get("replica_id", ""))
        target = next((r for r in self.replicas if r.replica_id == rep_id), None)
        if target is None:
            return web.json_response({"error": f"unknown replica_id '{rep_id}'"}, status=404)
        target.ingest_hardware_telemetry(
            power_w=float(body.get("power_w", 0.0)),
            mem_bw_util_pct=float(body.get("mem_bw_util_pct", 0.0)),
            gpu_util_pct=float(body.get("gpu_util_pct", 0.0)),
            sm_clock_mhz=float(body.get("sm_clock_mhz", 0.0)),
            temp_c=float(body.get("temp_c", 0.0)),
        )
        return web.json_response({"ok": True, "replica_id": rep_id, "hw_telemetry_active": target.hw_telemetry_active})

    async def handle_reset(self, request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        if "policy" in body:
            self.cfg.policy = str(body["policy"])
        self.rr_cursor = 0
        self.t_start = time.perf_counter()
        self.history.clear()
        self.replicas = [
            ReplicaHealthState(replica_id=f"replica-{i}", url=u.rstrip("/"))
            for i, u in enumerate(self.cfg.replica_urls)
        ]
        return web.json_response({"ok": True, "policy": self.cfg.policy})

    async def handle_history(self, request: web.Request) -> web.Response:
        return web.json_response({"policy": self.cfg.policy, "records": self.history})

    def _ingest_header_telemetry_if_present(self, rep: ReplicaHealthState, headers: Any) -> None:
        raw_hdr = headers.get("X-Replica-Telemetry")
        if not raw_hdr:
            return
        try:
            d = json.loads(raw_hdr)
            rep.ingest_hardware_telemetry(
                power_w=float(d.get("power_w", 0.0)),
                mem_bw_util_pct=float(d.get("mem_bw_util_pct", 0.0)),
                gpu_util_pct=float(d.get("gpu_util_pct", 0.0)),
                sm_clock_mhz=float(d.get("sm_clock_mhz", 0.0)),
                temp_c=float(d.get("temp_c", 0.0)),
            )
        except Exception:
            pass

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response(
                {"error": {"message": "Invalid JSON request payload", "type": "invalid_request_error"}},
                status=400,
            )
        if not isinstance(payload, dict):
            return web.json_response(
                {"error": {"message": "JSON body must be an object", "type": "invalid_request_error"}},
                status=400,
            )

        req_id = request.headers.get("X-Request-Id", "")
        rep, is_canary = self.select_replica()
        t0 = time.perf_counter()
        rep.inflight += 1
        rep.inflight_starts.append(t0)
        rep.total_dispatched += 1
        rep.last_dispatch_ts = t0

        first_tok_t: float | None = None
        last_tok_t: float | None = None
        itls: list[float] = []
        chunk_count = 0

        try:
            assert self.session is not None
            up_url = f"{rep.url}/v1/chat/completions"
            headers = {"Content-Type": "application/json"}
            if "Authorization" in request.headers:
                headers["Authorization"] = request.headers["Authorization"]
            if req_id:
                headers["X-Request-Id"] = req_id

            async with self.session.post(up_url, json=payload, headers=headers) as up_resp:
                self._ingest_header_telemetry_if_present(rep, up_resp.headers)
                if up_resp.status != 200:
                    raw = await up_resp.read()
                    t_done = time.perf_counter()
                    if up_resp.status >= 500:
                        # Server-side 5xx must immediately quarantine the replica rather than
                        # mistaking a fast 2ms HTTP 500 failure for an ultra-low TTFT!
                        rep.health_score = 0.03
                        rep.quarantined = True
                        rep.diagnosed_mode = "UPSTREAM_HTTP_5XX"
                        self.history.append({
                            "req_id": req_id,
                            "rel_s": round(t0 - self.t_start, 3),
                            "replica": rep.replica_id,
                            "is_canary": is_canary,
                            "ttft_ms": None,
                            "tpot_ms": None,
                            "e2e_ms": round((t_done - t0) * 1000.0, 2),
                            "health_after": rep.health_score,
                            "mode_after": rep.diagnosed_mode,
                            "power_w": rep.latest_power_w,
                            "mem_bw_pct": rep.latest_mem_bw_pct,
                            "r0_health": self.replicas[0].health_score,
                            "r1_health": self.replicas[1].health_score if len(self.replicas) > 1 else 1.0,
                        })
                    resp_hdrs = {
                        "X-Routed-Replica": rep.replica_id,
                        "X-Canary-Probe": "1" if is_canary else "0",
                        "X-Diagnosed-Mode": rep.diagnosed_mode,
                    }
                    if req_id:
                        resp_hdrs["X-Request-Id"] = req_id
                    return web.Response(
                        body=raw,
                        status=up_resp.status,
                        content_type=up_resp.content_type,
                        headers=resp_hdrs,
                    )

                if not payload.get("stream", False):
                    raw = await up_resp.read()
                    t_done = time.perf_counter()
                    e2e_ms = (t_done - t0) * 1000.0
                    rep.update_from_stream(e2e_ms, None, None, alpha=self.cfg.ewma_alpha)
                    self.history.append({
                        "req_id": req_id,
                        "rel_s": round(t0 - self.t_start, 3),
                        "replica": rep.replica_id,
                        "is_canary": is_canary,
                        "ttft_ms": round(e2e_ms, 2),
                        "tpot_ms": None,
                        "e2e_ms": round(e2e_ms, 2),
                        "health_after": rep.health_score,
                        "mode_after": rep.diagnosed_mode,
                        "power_w": rep.latest_power_w,
                        "mem_bw_pct": rep.latest_mem_bw_pct,
                        "r0_health": self.replicas[0].health_score,
                        "r1_health": self.replicas[1].health_score if len(self.replicas) > 1 else 1.0,
                    })
                    resp_hdrs = {
                        "X-Routed-Replica": rep.replica_id,
                        "X-Canary-Probe": "1" if is_canary else "0",
                        "X-Diagnosed-Mode": rep.diagnosed_mode,
                    }
                    if req_id:
                        resp_hdrs["X-Request-Id"] = req_id
                    return web.Response(
                        body=raw,
                        status=up_resp.status,
                        content_type=up_resp.content_type,
                        headers=resp_hdrs,
                    )

                sse_hdrs = {
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-Routed-Replica": rep.replica_id,
                    "X-Canary-Probe": "1" if is_canary else "0",
                    "X-Diagnosed-Mode": rep.diagnosed_mode,
                }
                if req_id:
                    sse_hdrs["X-Request-Id"] = req_id
                stream_resp = web.StreamResponse(
                    status=200,
                    reason="OK",
                    headers=sse_hdrs,
                )
                await stream_resp.prepare(request)
                buf = b""
                async for raw_chunk in up_resp.content.iter_any():
                    if not raw_chunk:
                        continue
                    await stream_resp.write(raw_chunk)
                    buf += raw_chunk
                    while b"\n" in buf:
                        line_b, buf = buf.split(b"\n", 1)
                        line = line_b.decode("utf-8", errors="ignore").strip()
                        if line.startswith("data:") and line != "data: [DONE]":
                            now = time.perf_counter()
                            if first_tok_t is None:
                                first_tok_t = now
                                if t0 in rep.inflight_starts:
                                    rep.inflight_starts.remove(t0)
                                # Early mid-stream TTFT degradation check before decode completes
                                early_ttft = (first_tok_t - t0) * 1000.0
                                early_thresh = max(1.75 * rep.baseline_ttft_ms, rep.baseline_ttft_ms + 25.0)
                                if rep.calibrated_samples >= 5 and early_ttft > early_thresh:
                                    rep.ewma_ttft_ms = 0.5 * rep.ewma_ttft_ms + 0.5 * early_ttft
                                    rep.health_score = min(rep.health_score, 0.22)
                                    rep.quarantined = True
                            elif last_tok_t is not None:
                                itls.append((now - last_tok_t) * 1000.0)
                            last_tok_t = now
                            chunk_count += 1
                await stream_resp.write_eof()

                t_end = time.perf_counter()
                ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
                tpot_ms = (
                    ((last_tok_t - first_tok_t) * 1000.0 / max(1, chunk_count - 1))
                    if (first_tok_t and last_tok_t and chunk_count > 1)
                    else None
                )
                itl_p95 = sorted(itls)[int(0.95 * (len(itls) - 1))] if itls else tpot_ms
                rep.update_from_stream(ttft_ms, tpot_ms, itl_p95, alpha=self.cfg.ewma_alpha)

                self.history.append({
                    "req_id": req_id,
                    "rel_s": round(t0 - self.t_start, 3),
                    "replica": rep.replica_id,
                    "is_canary": is_canary,
                    "ttft_ms": round(ttft_ms, 2),
                    "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
                    "e2e_ms": round((t_end - t0) * 1000.0, 2),
                    "health_after": rep.health_score,
                    "mode_after": rep.diagnosed_mode,
                    "power_w": rep.latest_power_w,
                    "mem_bw_pct": rep.latest_mem_bw_pct,
                    "r0_health": self.replicas[0].health_score,
                    "r1_health": self.replicas[1].health_score if len(self.replicas) > 1 else 1.0,
                })
                return stream_resp
        except aiohttp.ClientError as exc:
            rep.health_score = 0.03
            rep.quarantined = True
            rep.diagnosed_mode = "UPSTREAM_ERROR"
            return web.json_response(
                {"error": {"message": f"Upstream replica unreachable: {exc}", "type": "upstream_error"}},
                status=502,
                headers={"X-Routed-Replica": rep.replica_id},
            )
        except Exception:
            # Penalize unexpected connection/upstream failure immediately
            rep.health_score = 0.03
            rep.quarantined = True
            rep.diagnosed_mode = "UPSTREAM_ERROR"
            raise
        finally:
            if t0 in rep.inflight_starts:
                rep.inflight_starts.remove(t0)
            rep.inflight = max(0, rep.inflight - 1)
            rep.last_dispatch_ts = time.perf_counter()


def create_app(cfg: RouterConfig) -> web.Application:
    router = SentinelRouter(cfg)
    app = web.Application()
    app.on_startup.append(router.start)
    app.on_cleanup.append(router.cleanup)
    app.router.add_get("/sentinel/stats", router.handle_stats)
    app.router.add_get("/sentinel/history", router.handle_history)
    app.router.add_post("/sentinel/telemetry", router.handle_telemetry_push)
    app.router.add_post("/sentinel/reset", router.handle_reset)
    app.router.add_post("/v1/chat/completions", router.handle_chat_completions)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Sentinel Cross-Layer Gray-Failure Aware LLM Router")
    ap.add_argument("--replicas", required=True, help="Comma-separated backend URLs")
    ap.add_argument("--policy", choices=["round_robin", "least_inflight", "sentinel"], default="sentinel")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--canary-interval", type=float, default=2.6)
    ap.add_argument("--enable-nvml", action="store_true", help="Enable local NVML physical sensor polling")
    ap.add_argument("--replica-gpus", default="", help="Comma-separated local GPU indices per replica (e.g., 0,1)")
    ap.add_argument("--telemetry-urls", default="", help="Comma-separated per-replica /telemetry URLs")
    ap.add_argument("--nvml-poll-interval", type=float, default=0.5)
    args = ap.parse_args()

    urls = [u.strip() for u in args.replicas.split(",") if u.strip()]
    gpu_ids = [int(x.strip()) for x in args.replica_gpus.split(",") if x.strip()] or None
    tel_urls = [u.strip() for u in args.telemetry_urls.split(",") if u.strip()] or None
    cfg = RouterConfig(
        replica_urls=urls,
        policy=args.policy,
        listen_host=args.host,
        listen_port=args.port,
        canary_interval_s=args.canary_interval,
        enable_local_nvml=args.enable_nvml,
        replica_gpu_indices=gpu_ids,
        replica_telemetry_urls=tel_urls,
        nvml_poll_interval_s=args.nvml_poll_interval,
    )
    web.run_app(create_app(cfg), host=cfg.listen_host, port=cfg.listen_port, print=None)


if __name__ == "__main__":
    main()
