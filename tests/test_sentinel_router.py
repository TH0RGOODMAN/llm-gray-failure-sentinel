#!/usr/bin/env python3
"""
Unit & Async Integration Test Suite for `Sentinel-Router` (`llm-gray-failure-sentinel`)
=======================================================================================
Covers:
1. Orthogonal fault-mode classification boundaries (`HEALTHY`, `VRAM_BW_DEGRADATION`,
   `SM_COMPUTE_CONTENTION`, `PCIE_DMA_OR_HOST_STALL`).
2. `ReplicaHealthState` warmup median calibration, exponential health decay, quarantine trigger,
   canary fast-recovery (`alpha=0.78`), and `None`/zero TPOT edge safety.
3. `SentinelRouter.select_replica` policies (`round_robin`, `least_inflight`, `sentinel` in-flight
   stall penalty, periodic single-request canary probing, and all-quarantined graceful fallback).
4. Live `aiohttp` SSE streaming failover, early mid-stream TTFT quarantine, upstream connection
   failure isolation, and auditable CSV trace metric reproduction (`91.07%` accuracy & `90.5%` SLO).
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
RES_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(SRC_DIR))

import sentinel_router as sr  # noqa: E402


async def _start_ephemeral_app(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None and site._server.sockets
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# 1. Fault Classifier & Health State Machine Unit Tests
# ---------------------------------------------------------------------------

def test_classify_fault_mode_regimes() -> None:
    assert sr.classify_fault_mode(1.05, 1.03, 1.12) == "HEALTHY"
    assert sr.classify_fault_mode(1.65, 1.90, 1.35) == "VRAM_BW_DEGRADATION"
    assert sr.classify_fault_mode(2.30, 1.20, 1.15) == "SM_COMPUTE_CONTENTION"
    assert sr.classify_fault_mode(1.18, 1.10, 1.75) == "PCIE_DMA_OR_HOST_STALL"


def test_replica_health_warmup_quarantine_and_fast_recovery() -> None:
    rep = sr.ReplicaHealthState(replica_id="replica-0", url="http://127.0.0.1:8001")
    # 5 warmup samples establish median baseline (~100ms TTFT, ~12ms TPOT)
    for ms in (95.0, 100.0, 105.0, 98.0, 102.0):
        rep.update_from_stream(ms, 12.0, 14.0)
    assert rep.calibrated_samples == 5
    assert abs(rep.baseline_ttft_ms - 100.0) < 1e-6
    assert rep.health_score == 1.0
    assert not rep.quarantined

    # Edge safety: None TPOT / ITL must not crash
    rep.update_from_stream(102.0, None, None)
    assert rep.health_score >= 0.95

    # Inject severe gray failure (3.5x TTFT & 3.2x TPOT) -> triggers quarantine
    for _ in range(3):
        rep.update_from_stream(350.0, 38.4, 46.0)
    assert rep.quarantined
    assert rep.health_score < 0.32
    assert rep.diagnosed_mode == "VRAM_BW_DEGRADATION"

    # Fault cleared -> fast canary recovery (eff_alpha = 0.78) lifts quarantine rapidly
    rep.update_from_stream(101.0, 12.2, 14.5)
    rep.update_from_stream(99.0, 12.0, 14.0)
    assert not rep.quarantined
    assert rep.health_score > 0.70
    assert rep.diagnosed_mode == "HEALTHY"


# ---------------------------------------------------------------------------
# 2. Routing Policy, In-Flight Stall Discount & Canary Fallback Unit Tests
# ---------------------------------------------------------------------------

def test_select_replica_policies_and_edge_fallbacks() -> None:
    cfg = sr.RouterConfig(
        replica_urls=["http://r0", "http://r1", "http://r2"],
        policy="round_robin",
        canary_interval_s=1.0,
        rng_seed=7,
    )
    router = sr.SentinelRouter(cfg)

    # 1) Round-robin cyclic order
    picked_rr = [router.select_replica()[0].replica_id for _ in range(6)]
    assert picked_rr == ["replica-0", "replica-1", "replica-2"] * 2

    # 2) Least-inflight tie breaking
    router.cfg.policy = "least_inflight"
    router.replicas[0].inflight = 2
    router.replicas[1].inflight = 0
    router.replicas[2].inflight = 1
    assert router.select_replica()[0].replica_id == "replica-1"

    # 3) Sentinel live in-flight stall penalty (before stream completion)
    router.cfg.policy = "sentinel"
    for r in router.replicas:
        r.inflight = 0
        r.calibrated_samples = 5
        r.baseline_ttft_ms = 100.0
        r.health_score = 1.0
        r.quarantined = False
    # Simulate replica-0 stalling for 600ms mid-prefill
    router.replicas[0].inflight = 1
    router.replicas[0].inflight_starts = [time.perf_counter() - 0.60]
    draws = [router.select_replica()[0].replica_id for _ in range(50)]
    assert draws.count("replica-0") <= 2

    # 4) Canary single-request probing & all-quarantined graceful fallback
    router.replicas[0].inflight = 0
    router.replicas[0].inflight_starts.clear()
    router.replicas[1].quarantined = True
    router.replicas[1].health_score = 0.10
    router.replicas[1].last_dispatch_ts = time.perf_counter() - 2.0  # overdue for canary
    chosen, is_canary = router.select_replica()
    assert chosen.replica_id == "replica-1" and is_canary is True

    # If ALL replicas are quarantined, router must still return a valid replica without crashing
    for r in router.replicas:
        r.quarantined = True
        r.health_score = 0.05
    fallback_rep, fallback_canary = router.select_replica()
    assert fallback_rep in router.replicas
    assert fallback_canary is False


# ---------------------------------------------------------------------------
# 3. Live Async SSE Failover, Early Quarantine & Error Isolation Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_live_sse_early_quarantine_and_canary_healing() -> None:
    r1_state = {"degraded": False, "fail_500": False}

    async def make_handler(name: str, is_r1: bool):
        async def handle(req: web.Request) -> web.StreamResponse:
            await req.json()
            if is_r1 and r1_state["fail_500"]:
                return web.json_response({"error": "gpu_ecc_error"}, status=500)
            ttft_s = 0.16 if (is_r1 and r1_state["degraded"]) else 0.015
            tpot_s = 0.035 if (is_r1 and r1_state["degraded"]) else 0.005
            await asyncio.sleep(ttft_s)
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for i in range(4):
                if i > 0:
                    await asyncio.sleep(tpot_s)
                await resp.write(f'data: {{"id":"{name}-{i}","choices":[{{"delta":{{"content":"x"}}}}]}}\n\n'.encode())
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp
        return handle

    app0 = web.Application()
    app0.router.add_post("/v1/chat/completions", await make_handler("r0", False))
    run0, url0 = await _start_ephemeral_app(app0)

    app1 = web.Application()
    app1.router.add_post("/v1/chat/completions", await make_handler("r1", True))
    run1, url1 = await _start_ephemeral_app(app1)

    rcfg = sr.RouterConfig(replica_urls=[url0, url1], policy="sentinel", canary_interval_s=0.18, rng_seed=42)
    rt_run, rt_url = await _start_ephemeral_app(sr.create_app(rcfg))

    try:
        async with aiohttp.ClientSession() as session:
            async def call_stream() -> tuple[int, str, str]:
                async with session.post(
                    f"{rt_url}/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
                ) as resp:
                    await resp.read()
                    return (
                        resp.status,
                        resp.headers.get("X-Routed-Replica", ""),
                        resp.headers.get("X-Canary-Probe", "0"),
                    )

            # Warmup both replicas cleanly
            for _ in range(14):
                st, _, _ = await call_stream()
                assert st == 200

            # Inject gray degradation on replica-1 -> Sentinel quarantines R1 and shifts traffic to R0
            r1_state["degraded"] = True
            routed_during_fault = []
            for _ in range(16):
                _, rep_id, is_can = await call_stream()
                if is_can == "0":
                    routed_during_fault.append(rep_id)
            # Vast majority of non-canary user requests must avoid degraded replica-1
            assert routed_during_fault.count("replica-0") >= 12

            # Clear fault and wait canary_interval -> canary probe heals replica-1
            r1_state["degraded"] = False
            await asyncio.sleep(0.22)
            for _ in range(8):
                await call_stream()

            async with session.get(f"{rt_url}/sentinel/stats") as sresp:
                stats = await sresp.json()
            r1_info = stats["replicas"][1]
            assert r1_info["canary_probes"] >= 1
            assert r1_info["quarantined"] is False
            assert all(r["inflight"] == 0 for r in stats["replicas"])

            # Verify /sentinel/history and /sentinel/reset
            async with session.get(f"{rt_url}/sentinel/history") as hresp:
                hist = await hresp.json()
            assert len(hist["records"]) >= 30

            async with session.post(f"{rt_url}/sentinel/reset", json={"policy": "round_robin"}) as rresp:
                assert (await rresp.json())["policy"] == "round_robin"
    finally:
        await rt_run.cleanup()
        await run0.cleanup()
        await run1.cleanup()


@pytest.mark.asyncio
async def test_upstream_connection_and_http_5xx_quarantine() -> None:
    r0_mode = {"status": 200}
    r1_mode = {"status": 500}

    async def r0_handler(_req: web.Request) -> web.Response:
        if r0_mode["status"] != 200:
            return web.json_response({"error": "bad_param"}, status=r0_mode["status"])
        await asyncio.sleep(0.015)
        return web.json_response({"ok": True})

    async def r1_500_handler(_req: web.Request) -> web.Response:
        # Fast 1ms HTTP 500 failure must NEVER be mistaken for an ultra-fast healthy TTFT!
        return web.json_response({"error": "gpu_ecc_error"}, status=r1_mode["status"])

    app0 = web.Application()
    app0.router.add_post("/v1/chat/completions", r0_handler)
    run0, url0 = await _start_ephemeral_app(app0)

    app1 = web.Application()
    app1.router.add_post("/v1/chat/completions", r1_500_handler)
    run1, url1 = await _start_ephemeral_app(app1)

    # 3 replicas: r0 (healthy), r1 (fast HTTP 500), r2 (unreachable TCP port)
    rcfg = sr.RouterConfig(replica_urls=[url0, url1, "http://127.0.0.1:1"], policy="round_robin", rng_seed=1)
    rt_run, rt_url = await _start_ephemeral_app(sr.create_app(rcfg))

    try:
        async with aiohttp.ClientSession() as session:
            # Invalid JSON body -> clean HTTP 400
            async with session.post(f"{rt_url}/v1/chat/completions", data=b"{not-json") as bad_req:
                assert bad_req.status == 400

            # Request 1 -> replica-0 (200 OK)
            async with session.post(f"{rt_url}/v1/chat/completions", json={"messages": [], "stream": False}) as r_ok:
                assert r_ok.status == 200

            # Request 2 -> replica-1 (fast HTTP 500 -> must quarantine as UPSTREAM_HTTP_5XX!)
            async with session.post(f"{rt_url}/v1/chat/completions", json={"messages": [], "stream": True}) as r_500:
                assert r_500.status == 500
                assert r_500.headers.get("X-Routed-Replica") == "replica-1"

            # Request 3 -> replica-2 (connection refused -> clean 502 & UPSTREAM_ERROR quarantine)
            async with session.post(f"{rt_url}/v1/chat/completions", json={"messages": [], "stream": False}) as r_conn:
                assert r_conn.status == 502

            # Client-side HTTP 400 on replica-0 must NOT quarantine replica-0
            r0_mode["status"] = 400
            async with session.post(f"{rt_url}/v1/chat/completions", json={"messages": [], "stream": False}) as r_400:
                assert r_400.status == 400

            async with session.get(f"{rt_url}/sentinel/stats") as sresp:
                st = await sresp.json()
            r0_meta, r1_meta, r2_meta = st["replicas"]
            assert r0_meta["quarantined"] is False
            assert r1_meta["quarantined"] is True
            assert r1_meta["health_score"] == 0.03
            assert r1_meta["diagnosed_mode"] == "UPSTREAM_HTTP_5XX"
            assert r2_meta["quarantined"] is True
            assert r2_meta["diagnosed_mode"] == "UPSTREAM_ERROR"
            assert all(r["inflight"] == 0 for r in st["replicas"])
    finally:
        await rt_run.cleanup()
        await run0.cleanup()
        await run1.cleanup()


# ---------------------------------------------------------------------------
# 4. Auditable 96GB Hardware Trace Evaluator Verification
# ---------------------------------------------------------------------------

def test_evaluate_metrics_reproduces_published_numbers() -> None:
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "evaluate_metrics.py"), "--results-dir", str(RES_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "91.07" in proc.stdout
    evaluated = json.loads((RES_DIR / "evaluated_ablation_metrics.json").read_text(encoding="utf-8"))
    assert evaluated["diagnostic_ablation"]["cross_layer_nvml_4class_accuracy_pct"] == 91.07
    sent_agg = evaluated["dual_replica_calibrated_slo"]["aggregated_3seeds"]["sentinel"]
    assert sent_agg["phase2_user_slo_pct"]["mean"] >= 90.0
    assert sent_agg["phase2_non_canary_leak_pct"]["mean"] <= 10.0


# ---------------------------------------------------------------------------
# 5. Cross-Layer NVML Hardware Telemetry Closed-Loop Tests (v1.1)
# ---------------------------------------------------------------------------

def test_cross_layer_nvml_breaks_symmetric_time_slicing_ambiguity() -> None:
    """
    Under CUDA time-slicing (~2.1x TTFT & ~2.1x TPOT), latency-only classification always predicts
    VRAM_BW_DEGRADATION. Fusing NVML power & memory-controller utilization cleanly separates
    SM_COMPUTE_CONTENTION (power surge / mem starvation) from VRAM_BW_DEGRADATION (mem saturation).
    """
    rep = sr.ReplicaHealthState(replica_id="replica-1", url="http://127.0.0.1:8002")
    # Warmup nominal latency (~92ms TTFT, ~12.4ms TPOT) and nominal NVML (~363W, ~75% mem BW, 2400 MHz)
    for _ in range(5):
        rep.ingest_hardware_telemetry(power_w=363.5, mem_bw_util_pct=74.9, gpu_util_pct=92.0, sm_clock_mhz=2400.0, temp_c=64.0)
        rep.update_from_stream(92.0, 12.4, 16.4)
    assert rep.hw_telemetry_active is True
    assert abs(rep.baseline_power_w - 363.5) < 1e-6

    # Nominal steady-state after warmup must stay HEALTHY (never misclassified as PCIE_DMA_OR_HOST_STALL)
    rep.update_from_stream(94.0, 12.6, 16.8)
    assert rep.diagnosed_mode == "HEALTHY"
    assert rep.quarantined is False

    # Case A: Symmetric ~2.1x latency slowdown WITH NVML power surge (508W) & starved mem controller (47.5%)
    rep.ingest_hardware_telemetry(power_w=508.6, mem_bw_util_pct=47.5, gpu_util_pct=99.0, sm_clock_mhz=2355.0, temp_c=74.0)
    for _ in range(4):
        rep.update_from_stream(193.0, 26.0, 33.5)
    assert rep.diagnosed_mode == "SM_COMPUTE_CONTENTION"
    assert rep.quarantined is True

    # Recover back to nominal -> must immediately clear BOTH quarantine AND fault diagnosis!
    rep.ingest_hardware_telemetry(power_w=362.0, mem_bw_util_pct=74.5, gpu_util_pct=90.0, sm_clock_mhz=2400.0, temp_c=65.0)
    rep.update_from_stream(92.0, 12.4, 16.2)
    assert rep.quarantined is False
    assert rep.diagnosed_mode == "HEALTHY"

    # Case B: Same ~2.1x latency slowdown WITH NVML memory-controller saturation (81.0%) at lower power (325W)
    rep.ingest_hardware_telemetry(power_w=325.4, mem_bw_util_pct=81.0, gpu_util_pct=94.0, sm_clock_mhz=2415.0, temp_c=63.0)
    for _ in range(4):
        rep.update_from_stream(195.0, 26.6, 45.9)
    assert rep.diagnosed_mode == "VRAM_BW_DEGRADATION"
    assert rep.quarantined is True

    # Recover again, then test Case C: PCIe DMA congestion (normal TTFT, mild TPOT, elevated ITL P95 jitter + mild mem drop)
    rep.ingest_hardware_telemetry(power_w=362.0, mem_bw_util_pct=74.5, gpu_util_pct=90.0, sm_clock_mhz=2400.0, temp_c=64.0)
    for _ in range(2):
        rep.update_from_stream(92.0, 12.4, 16.2)
    assert rep.diagnosed_mode == "HEALTHY"
    rep.ingest_hardware_telemetry(power_w=322.7, mem_bw_util_pct=66.9, gpu_util_pct=88.0, sm_clock_mhz=2400.0, temp_c=63.0)
    for _ in range(3):
        rep.update_from_stream(92.5, 13.84, 23.2)
    assert rep.diagnosed_mode == "PCIE_DMA_OR_HOST_STALL"

    # Case D: Power-capped GPU (e.g., 72W PCIe L4 / 200W A10G) where board power stays at TDP cap (72W -> 72W)
    # while Tensor-Core GEMM contention pulls SM boost clocks down >12% (2040 -> 1620 MHz) without VRAM saturation
    rep_l4 = sr.ReplicaHealthState(replica_id="replica-l4", url="http://127.0.0.1:8003")
    for _ in range(5):
        rep_l4.ingest_hardware_telemetry(power_w=71.5, mem_bw_util_pct=78.0, gpu_util_pct=95.0, sm_clock_mhz=2040.0, temp_c=68.0)
        rep_l4.update_from_stream(290.0, 68.0, 88.0)
    rep_l4.update_from_stream(295.0, 69.0, 89.0)
    assert rep_l4.diagnosed_mode == "HEALTHY"
    rep_l4.ingest_hardware_telemetry(power_w=72.0, mem_bw_util_pct=76.0, gpu_util_pct=99.0, sm_clock_mhz=1620.0, temp_c=74.0)
    for _ in range(3):
        rep_l4.update_from_stream(580.0, 145.0, 185.0)
    assert rep_l4.diagnosed_mode == "SM_COMPUTE_CONTENTION"
    assert rep_l4.quarantined is True


@pytest.mark.asyncio
async def test_nvml_sidecar_poller_and_telemetry_webhook_closed_loop() -> None:
    sidecar_data = {"power_w": 360.0, "mem_bw_util_pct": 74.0, "gpu_util_pct": 90.0, "sm_clock_mhz": 2400.0, "temp_c": 62.0}

    async def handle_tel(_req: web.Request) -> web.Response:
        return web.json_response(sidecar_data)

    async def handle_chat(req: web.Request) -> web.Response:
        await req.json()
        return web.json_response({"choices": [{"message": {"content": "ok"}}]})

    app0 = web.Application()
    app0.router.add_get("/telemetry", handle_tel)
    app0.router.add_post("/v1/chat/completions", handle_chat)
    run0, url0 = await _start_ephemeral_app(app0)

    rcfg = sr.RouterConfig(
        replica_urls=[url0],
        policy="sentinel",
        replica_telemetry_urls=[f"{url0}/telemetry"],
        nvml_poll_interval_s=0.10,
    )
    rt_run, rt_url = await _start_ephemeral_app(sr.create_app(rcfg))

    try:
        await asyncio.sleep(0.25)
        async with aiohttp.ClientSession() as session:
            # Verify background sidecar poller activated hw_telemetry_active
            async with session.get(f"{rt_url}/sentinel/stats") as s1:
                st1 = await s1.json()
            assert st1["replicas"][0]["hw_telemetry_active"] is True
            assert st1["replicas"][0]["latest_power_w"] == 360.0

            # Verify push webhook updates physical counters & handles invalid replica cleanly
            async with session.post(
                f"{rt_url}/sentinel/telemetry",
                json={"replica_id": "replica-0", "power_w": 512.5, "mem_bw_util_pct": 46.0, "sm_clock_mhz": 1500.0},
            ) as p_ok:
                assert p_ok.status == 200
            async with session.post(f"{rt_url}/sentinel/telemetry", json={"replica_id": "missing"}) as p_404:
                assert p_404.status == 404

            # Verify X-Request-Id header passthrough and history correlation
            async with session.post(
                f"{rt_url}/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "ping"}], "stream": False},
                headers={"X-Request-Id": "req-corr-001"},
            ) as c_ok:
                assert c_ok.status == 200
                assert c_ok.headers.get("X-Request-Id") == "req-corr-001"
            async with session.get(f"{rt_url}/sentinel/history") as h_resp:
                recs = (await h_resp.json())["records"]
            assert any(r.get("req_id") == "req-corr-001" for r in recs)
    finally:
        await rt_run.cleanup()
        await run0.cleanup()


def test_v1_1_zero_proxy_dual_physical_gpu_artifacts() -> None:
    """
    Audits the v1.1 zero-software-proxy dual-physical-GPU (`2x NVIDIA L4 24GB`) failover & auto-healing
    artifacts (`exp2_physical_isolation_3seeds.json` & `exp2_physical_isolation_traces.csv`).
    """
    phys_json = json.loads((RES_DIR / "exp2_physical_isolation_3seeds.json").read_text(encoding="utf-8"))
    assert phys_json["zero_software_proxy"] is True
    assert phys_json["nvml_closed_loop_active"] is True
    assert phys_json["isolation_mechanism"] == "dual_gpu"

    agg = phys_json["aggregated_3seeds"]
    rr = agg["round_robin"]
    li = agg["least_inflight"]
    sent = agg["sentinel"]

    assert sent["phase2_user_slo_pct"]["mean"] > li["phase2_user_slo_pct"]["mean"] > rr["phase2_user_slo_pct"]["mean"]
    assert sent["phase2_user_slo_pct"]["mean"] >= 85.0
    assert sent["phase2_non_canary_leak_pct"]["mean"] < 15.0
    assert sent["phase3_recovered_r1_share_pct"]["mean"] >= 45.0

    import csv
    with open(RES_DIR / "exp2_physical_isolation_traces.csv", encoding="utf-8") as cf:
        rows = list(csv.DictReader(cf))
    assert len(rows) == 756  # 756 real streaming requests across 3 seeds x 3 policies
    # Requests completing strictly inside Phase 1 Healthy (< 7.0s) must have ZERO false PCIe stalls
    # and >= 97% HEALTHY classification over live trans-Pacific QUIC streaming
    pre_fault = [r for r in rows if float(r["send_s"]) + float(r["e2e_ms"]) / 1000.0 < 7.0]
    assert len(pre_fault) >= 90
    assert all(r["mode_after"] != "PCIE_DMA_OR_HOST_STALL" for r in pre_fault)
    assert sum(1 for r in pre_fault if r["mode_after"] == "HEALTHY") / len(pre_fault) >= 0.97
    # Degraded physical Replica-1 during Phase 2 under Sentinel must diagnose SM_COMPUTE_CONTENTION
    p2_r1_sent = [
        r for r in rows
        if r["policy"] == "sentinel" and r["phase"] == "Phase2_GrayFault" and r["routed_replica"] == "replica-1"
    ]
    assert len(p2_r1_sent) >= 3
    assert all(r["mode_after"] == "SM_COMPUTE_CONTENTION" for r in p2_r1_sent)


def test_idle_pstate_downclock_and_idle_polls_do_not_false_trigger() -> None:
    """
    Regression test for idle GPU P-state downclocking & pre-traffic idle NVML polling:
    1) Pre-traffic idle polls (gpu_util=0%, mem_bw=0%, P8 210 MHz, 28W) must not lock nominal baselines.
    2) A nominal request completion (ttft_ratio ~ 0.99, tpot_ratio ~ 1.00) coinciding with an idle P8
       SM clock reading (~855 MHz vs 2040 MHz boost) must stay HEALTHY with health_score == 1.0.
    """
    rep = sr.ReplicaHealthState(replica_id="replica-1", url="http://127.0.0.1:8002")
    # 6 pre-traffic idle polls before any request arrives
    for _ in range(6):
        rep.ingest_hardware_telemetry(power_w=28.0, mem_bw_util_pct=0.0, gpu_util_pct=0.0, sm_clock_mhz=210.0, temp_c=42.0)
    assert rep.baseline_power_w == 0.0
    assert rep.baseline_sm_clock_mhz == 0.0

    # Active warmup on 72W L4 (~70.4W, 100% mem BW, 2040 MHz boost, ~285ms TTFT, ~71.46ms TPOT)
    for _ in range(5):
        rep.ingest_hardware_telemetry(power_w=70.4, mem_bw_util_pct=100.0, gpu_util_pct=96.0, sm_clock_mhz=2040.0, temp_c=66.0)
        rep.update_from_stream(285.34, 71.46, 89.0)
    assert abs(rep.baseline_power_w - 70.4) < 1e-6
    assert abs(rep.baseline_sm_clock_mhz - 2040.0) < 1e-6

    # Request completes nominally (283.09ms TTFT, 71.46ms TPOT) right as GPU steps down to P8 855 MHz idle clock
    rep.ingest_hardware_telemetry(power_w=71.88, mem_bw_util_pct=100.0, gpu_util_pct=0.0, sm_clock_mhz=855.0, temp_c=65.0)
    rep.update_from_stream(283.09, 71.46, 89.0)
    assert rep.diagnosed_mode == "HEALTHY"
    assert rep.health_score == 1.0
    assert rep.quarantined is False




