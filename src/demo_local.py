#!/usr/bin/env python3
"""
Zero-GPU Dual-Replica Gray-Failure & Auto-Healing Live Demo (`demo_local.py`)
=============================================================================
Replays a 3-phase serving lifecycle (`Healthy -> Gray Failure on Replica-1 -> Auto-Healing`)
on any laptop in ~7 seconds without requiring a GPU:
- Compares `round_robin`, `least_inflight`, and `sentinel` routing policies side-by-side.
- Demonstrates real-time passive SSE anomaly detection, straggler quarantine, and canary-driven
  recovery back to balanced dual-replica load sharing.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentinel_router as sr  # noqa: E402


class SimulatedReplica:
    def __init__(self, name: str) -> None:
        self.name = name
        self.mode = "healthy"  # healthy | gray_vram_throttle

    async def handle_chat(self, request: web.Request) -> web.StreamResponse:
        await request.json()
        if self.mode == "healthy":
            ttft_s, tpot_s = 0.020, 0.012
        else:
            # Gray failure: HTTP 200 OK, but 4.5x slower prefill & 3.8x slower decode
            ttft_s, tpot_s = 0.095, 0.046

        await asyncio.sleep(ttft_s)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for i in range(10):
            if i > 0:
                await asyncio.sleep(tpot_s)
            chunk = {"id": f"{self.name}-{i}", "choices": [{"index": 0, "delta": {"content": "tok "}}]}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


async def send_one(session: aiohttp.ClientSession, router_url: str, delay_s: float) -> dict:
    await asyncio.sleep(delay_s)
    payload = {
        "model": "Qwen3-8B",
        "messages": [{"role": "user", "content": "Explain Roofline memory bandwidth bottleneck."}],
        "max_tokens": 32,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_t = None
    routed = ""
    async with session.post(f"{router_url}/v1/chat/completions", json=payload) as resp:
        routed = resp.headers.get("X-Routed-Replica", "")
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("data:") and line != "data: [DONE]" and first_t is None:
                first_t = time.perf_counter()
    t_end = time.perf_counter()
    return {
        "send_s": delay_s,
        "replica": routed,
        "ttft_ms": ((first_t or t_end) - t0) * 1000.0,
        "e2e_ms": (t_end - t0) * 1000.0,
    }


async def eval_policy(policy: str, rep0: SimulatedReplica, rep1: SimulatedReplica, router_url: str) -> dict:
    rep0.mode = "healthy"
    rep1.mode = "healthy"
    async with aiohttp.ClientSession() as session:
        await session.post(f"{router_url}/sentinel/reset", json={"policy": policy})

        async def fault_schedule() -> None:
            await asyncio.sleep(0.55)
            rep1.mode = "gray_vram_throttle"
            await asyncio.sleep(1.30)
            rep1.mode = "healthy"

        sched = asyncio.create_task(fault_schedule())
        reqs = [send_one(session, router_url, i * 0.035) for i in range(72)]
        res = await asyncio.gather(*reqs)
        await sched

        async with session.get(f"{router_url}/sentinel/stats") as sr_resp:
            stats = await sr_resp.json()

    # Phase II window: requests sent during [0.60s, 1.80s] when Replica-1 is degraded
    fault_win = [r for r in res if 0.60 <= r["send_s"] <= 1.80]
    leak_pct = 100.0 * sum(1 for r in fault_win if r["replica"] == "replica-1") / max(1, len(fault_win))
    e2es = [r["e2e_ms"] for r in res]
    slo_ok = sum(1 for v in e2es if v <= 260.0)
    return {
        "policy": policy,
        "slo_pct": round(100.0 * slo_ok / len(res), 1),
        "e2e_p95_ms": round(float(np.percentile(e2es, 95)), 1),
        "straggler_leak_pct": round(leak_pct, 1),
        "canaries": sum(r["canary_probes"] for r in stats["replicas"]),
    }


async def async_main() -> None:
    rep0 = SimulatedReplica("r0")
    rep1 = SimulatedReplica("r1")

    app0 = web.Application()
    app0.router.add_post("/v1/chat/completions", rep0.handle_chat)
    r0_run = web.AppRunner(app0)
    await r0_run.setup()
    await web.TCPSite(r0_run, "127.0.0.1", 19001).start()

    app1 = web.Application()
    app1.router.add_post("/v1/chat/completions", rep1.handle_chat)
    r1_run = web.AppRunner(app1)
    await r1_run.setup()
    await web.TCPSite(r1_run, "127.0.0.1", 19002).start()

    rcfg = sr.RouterConfig(
        replica_urls=["http://127.0.0.1:19001", "http://127.0.0.1:19002"],
        policy="sentinel",
        listen_port=19090,
        canary_interval_s=0.35,
    )
    rt_run = web.AppRunner(sr.create_app(rcfg))
    await rt_run.setup()
    await web.TCPSite(rt_run, "127.0.0.1", 19090).start()

    try:
        print("Replaying 3-phase dual-replica lifecycle (Healthy -> Gray Failure on R1 -> Auto-Healing)...")
        rows = []
        for pol in ("round_robin", "least_inflight", "sentinel"):
            rows.append(await eval_policy(pol, rep0, rep1, "http://127.0.0.1:19090"))

        print("\n" + "=" * 82)
        print(f"{'Routing Policy':<20} | {'Cluster SLO%':>12} | {'P95 Latency':>12} | {'Fault-Window Leak':>18} | {'Canaries':>8}")
        print("-" * 82)
        for r in rows:
            print(
                f"{r['policy']:<20} | {r['slo_pct']:>11.1f}% | {r['e2e_p95_ms']:>10.1f}ms | "
                f"{r['straggler_leak_pct']:>17.1f}% | {r['canaries']:>8d}"
            )
        print("=" * 82)
    finally:
        await rt_run.cleanup()
        await r0_run.cleanup()
        await r1_run.cleanup()


if __name__ == "__main__":
    asyncio.run(async_main())
