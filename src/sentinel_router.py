#!/usr/bin/env python3
"""
SentinelRouter: Passive Streaming Telemetry Gray-Failure Detection & Health-Aware LLM Load Balancer
===================================================================================================
Addresses silent "gray failures" (SM thermal/clock throttling, HBM/GDDR7 bandwidth contention,
or PCIe host-device stalls) in multi-replica OpenAI-compatible LLM inference clusters where
`/health` continues returning HTTP 200 OK while tail TTFT/TPOT degrades 2x-5x.

Supported Routing Policies (`--policy`):
- `round_robin`    : Standard stateless cyclic dispatch across replicas.
- `least_inflight` : Dispatches to the replica with the fewest active streaming connections.
- `sentinel`       : Passive SSE TTFT/TPOT EWMA health scoring, orthogonal fault-mode
                     fingerprinting, quadratic health-weighted dispatch, and periodic canary
                     probing for automatic post-fault recovery.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import dataclass, asdict, field
from typing import Any

import aiohttp
from aiohttp import web


def classify_fault_mode(ttft_ratio: float, tpot_ratio: float, jitter_ratio: float = 1.0) -> str:
    """
    Orthogonal gray-failure mode classifier based on Roofline sensitivity decoupling:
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
    ewma_ttft_ms: float = 120.0
    ewma_tpot_ms: float = 15.0
    ewma_itl_p95_ms: float = 18.0
    health_score: float = 1.0
    quarantined: bool = False
    diagnosed_mode: str = "HEALTHY"
    last_dispatch_ts: float = 0.0
    calibrated_samples: int = 0
    _calib_ttfts: list[float] = field(default_factory=list, repr=False)
    _calib_tpots: list[float] = field(default_factory=list, repr=False)

    def update_from_stream(self, ttft_ms: float, tpot_ms: float | None, itl_p95_ms: float | None, alpha: float = 0.35) -> None:
        eff_tpot = tpot_ms if (tpot_ms is not None and tpot_ms > 0.1) else self.ewma_tpot_ms
        eff_itl = itl_p95_ms if (itl_p95_ms is not None and itl_p95_ms > 0.1) else eff_tpot

        if self.calibrated_samples < 5:
            self._calib_ttfts.append(ttft_ms)
            self._calib_tpots.append(eff_tpot)
            self.calibrated_samples += 1
            # Use median of initial warmup observations as per-replica hardware baseline
            s_ttft = sorted(self._calib_ttfts)
            s_tpot = sorted(self._calib_tpots)
            self.baseline_ttft_ms = max(10.0, s_ttft[len(s_ttft) // 2])
            self.baseline_tpot_ms = max(1.5, s_tpot[len(s_tpot) // 2])
            self.ewma_ttft_ms = self.baseline_ttft_ms
            self.ewma_tpot_ms = self.baseline_tpot_ms
            self.ewma_itl_p95_ms = max(self.baseline_tpot_ms, eff_itl)
            return

        inst_ttft_r = ttft_ms / max(1.0, self.baseline_ttft_ms)
        inst_tpot_r = eff_tpot / max(0.5, self.baseline_tpot_ms)
        is_recovering = self.quarantined and (inst_ttft_r < 1.30 and inst_tpot_r < 1.28)
        eff_alpha = 0.78 if is_recovering else alpha
        self.ewma_ttft_ms = (1.0 - eff_alpha) * self.ewma_ttft_ms + eff_alpha * ttft_ms
        self.ewma_tpot_ms = (1.0 - eff_alpha) * self.ewma_tpot_ms + eff_alpha * eff_tpot
        self.ewma_itl_p95_ms = (1.0 - eff_alpha) * self.ewma_itl_p95_ms + eff_alpha * eff_itl

        ttft_ratio = self.ewma_ttft_ms / max(1.0, self.baseline_ttft_ms)
        tpot_ratio = self.ewma_tpot_ms / max(0.5, self.baseline_tpot_ms)
        jitter_ratio = self.ewma_itl_p95_ms / max(0.5, self.baseline_tpot_ms)

        self.diagnosed_mode = classify_fault_mode(ttft_ratio, tpot_ratio, jitter_ratio)

        # Composite latency inflation penalty: excess above 1.15x decays health exponentially
        excess = max(0.0, 0.45 * (ttft_ratio - 1.15) + 0.55 * (tpot_ratio - 1.12))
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
        self.history: list[dict[str, Any]] = []
        self.t_start = time.perf_counter()

    async def start(self, app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=300, connect=10, sock_read=240)
        connector = aiohttp.TCPConnector(limit=256, keepalive_timeout=60)
        self.session = aiohttp.ClientSession(timeout=timeout, connector=connector)

    async def cleanup(self, app: web.Application) -> None:
        if self.session:
            await self.session.close()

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

            async with self.session.post(up_url, json=payload, headers=headers) as up_resp:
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
                            "rel_s": round(t0 - self.t_start, 3),
                            "replica": rep.replica_id,
                            "is_canary": is_canary,
                            "ttft_ms": None,
                            "tpot_ms": None,
                            "e2e_ms": round((t_done - t0) * 1000.0, 2),
                            "health_after": rep.health_score,
                            "mode_after": rep.diagnosed_mode,
                            "r0_health": self.replicas[0].health_score,
                            "r1_health": self.replicas[1].health_score if len(self.replicas) > 1 else 1.0,
                        })
                    return web.Response(
                        body=raw,
                        status=up_resp.status,
                        content_type=up_resp.content_type,
                        headers={
                            "X-Routed-Replica": rep.replica_id,
                            "X-Canary-Probe": "1" if is_canary else "0",
                        },
                    )

                if not payload.get("stream", False):
                    raw = await up_resp.read()
                    t_done = time.perf_counter()
                    e2e_ms = (t_done - t0) * 1000.0
                    rep.update_from_stream(e2e_ms, None, None, alpha=self.cfg.ewma_alpha)
                    self.history.append({
                        "rel_s": round(t0 - self.t_start, 3),
                        "replica": rep.replica_id,
                        "is_canary": is_canary,
                        "ttft_ms": round(e2e_ms, 2),
                        "tpot_ms": None,
                        "e2e_ms": round(e2e_ms, 2),
                        "health_after": rep.health_score,
                        "mode_after": rep.diagnosed_mode,
                        "r0_health": self.replicas[0].health_score,
                        "r1_health": self.replicas[1].health_score if len(self.replicas) > 1 else 1.0,
                    })
                    return web.Response(
                        body=raw,
                        status=up_resp.status,
                        content_type=up_resp.content_type,
                        headers={
                            "X-Routed-Replica": rep.replica_id,
                            "X-Canary-Probe": "1" if is_canary else "0",
                        },
                    )

                stream_resp = web.StreamResponse(
                    status=200,
                    reason="OK",
                    headers={
                        "Content-Type": "text/event-stream",
                        "Cache-Control": "no-cache",
                        "X-Routed-Replica": rep.replica_id,
                        "X-Canary-Probe": "1" if is_canary else "0",
                    },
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
                                if rep.calibrated_samples >= 5 and early_ttft > 1.75 * rep.baseline_ttft_ms:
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
                    "rel_s": round(t0 - self.t_start, 3),
                    "replica": rep.replica_id,
                    "is_canary": is_canary,
                    "ttft_ms": round(ttft_ms, 2),
                    "tpot_ms": round(tpot_ms, 2) if tpot_ms is not None else None,
                    "e2e_ms": round((t_end - t0) * 1000.0, 2),
                    "health_after": rep.health_score,
                    "mode_after": rep.diagnosed_mode,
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
    app.router.add_post("/sentinel/reset", router.handle_reset)
    app.router.add_post("/v1/chat/completions", router.handle_chat_completions)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Sentinel Gray-Failure Aware LLM Router")
    ap.add_argument("--replicas", required=True, help="Comma-separated backend URLs")
    ap.add_argument("--policy", choices=["round_robin", "least_inflight", "sentinel"], default="sentinel")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--canary-interval", type=float, default=2.6)
    args = ap.parse_args()

    urls = [u.strip() for u in args.replicas.split(",") if u.strip()]
    cfg = RouterConfig(
        replica_urls=urls,
        policy=args.policy,
        listen_host=args.host,
        listen_port=args.port,
        canary_interval_s=args.canary_interval,
    )
    web.run_app(create_app(cfg), host=cfg.listen_host, port=cfg.listen_port, print=None)


if __name__ == "__main__":
    main()
