# Sentinel-Router：面向多副本大模型推理的跨层“灰故障”指纹诊断与自愈负载均衡器（96GB Blackwell + 双独立物理 L4 真机实测）

[![CI](https://github.com/TH0RGOODMAN/llm-gray-failure-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/TH0RGOODMAN/llm-gray-failure-sentinel/actions/workflows/ci.yml)

**[English Documentation (README.md)](./README.md) | 简体中文**

在大语言模型（LLM）多副本在线推理集群中，最具破坏性的往往不是显式掉卡宕机，而是**隐性“亚健康灰故障”（Gray Failure）**：受邻近算力争用、显存带宽饱和、供电/过热降频或 PCIe 通道拥塞影响，慢节点的 `/health` 探针依然返回 `200 OK`，但首字延迟（TTFT）与解码间隔（TPOT）劣化数倍，导致传统无状态轮询持续将一半流量送入慢卡。

本项目基于 **NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB GDDR7）** 与 **`v1.1` 双独立物理 GPU 节点（`2 × NVIDIA L4 24GB` Ada Lovelace，零软件延迟代理）** 运行非量化 **`Qwen/Qwen3-8B`（BF16）** `vLLM` 副本，完成了从**底层实时 NVML 灰故障物理指纹解耦**到**上层流式遥测自愈路由**的真机闭环验证，并与单节点过载流控及跨架构评测项目 **[`SLO-Guard` (`llm-serving-guard-96g`)](https://github.com/TH0RGOODMAN/llm-serving-guard-96g)** 构成完整的“跨副本自愈 + 单节点降级”双层可靠性体系。

---

## 核心真机实测发现

1. **为什么纯看请求延迟分不清“算力争用”与“显存带宽瓶颈”？跨层实时 NVML 遥测闭环如何破局（112 条流式样本）**：
   - 真机实测揭示：由于 GPU 硬件时间片轮转效应，`SM 矩阵算力争用`与`GDDR7 显存带宽饱和`均使 TTFT 与 TPOT 同步劣化约 `2.1 倍`（纯延迟四分类准确率仅 `56.25%`，但重度异常召回率 `100%`）。
   - `v1.1` 在 `src/sentinel_router.py` 内置实时 `pynvml / nvidia-smi` 轮询器、跨节点 HTTP `/telemetry` Sidecar 拉取与 `POST /sentinel/telemetry` 推送闭环：融合实时功耗、SM 频率与显存控制器利用率后（`SM 争用`功耗飙升至 **`508.6W`** 且显存控制器降至 **`47.5%`**；`GDDR7 饱和`功耗仅 **`325.4W`** 而显存控制器升至 **`81.0%`**），跨层四分类准确率跃升至 **`91.07%`**（三类故障模式召回率均达 **`100%`**）。
2. **双真实 `vLLM` 副本三阶段故障隔离与金丝雀自愈（含 96GB Blackwell 与 `v1.1` 零代理双独立物理 L4 GPU 验证，共 `1,512` 条真实请求流）**：
   - 设计融合**在途超时惩罚（In-Flight Stall Penalty）**、**首字到达即时熔断**、**实时 NVML 跨层归因**与**周期性单请求金丝雀探路（Canary Probing, `2.4s`）**的 `Sentinel-Router`：
   - **96GB Blackwell 双 `vLLM` 基线（3 随机种子，756 条流）**：故障窗口期慢卡用户流量泄漏由 `48.7%` 压降至 **`9.5%`（削减 `80.5%`）**，故障期用户 SLO 达标率由 **`51.3%` 提升至 `90.5%`**，用户 P90 首字延迟由 `432.1 ms` 压缩 **`4.6 倍`**至 **`93.2 ms`**，故障消除后约 **`2.0s`** 自动恢复 **`53.3%`** 均衡分担。
   - **`v1.1` 零软件代理双独立物理 GPU 实测（`2 × NVIDIA L4 24GB`，[`results/exp2_physical_isolation_3seeds.json`](./results/exp2_physical_isolation_3seeds.json)，756 条流）**：彻底移除软件延迟代理，`Node-0` 运行纯净 `vLLM Replica-0`，独立物理卡 `Node-1` 运行 `vLLM Replica-1` 并在故障期注入真实 CUDA Tensor Core GEMM + GDDR6 带宽干扰核（TPOT 由 `68.8 ms` 物理劣化至 `152–182 ms`，实时归因为 `SM_COMPUTE_CONTENTION`）及实时 `/telemetry` NVML Sidecar；`Sentinel-Router` 将慢卡非探测泄漏率由 `Round-Robin` 的 `48.72%` / `Least-Inflight` 的 `33.33%` 压降至 **`12.82%`（较轮询削减 `73.7%`）**，故障期用户 SLO 达标率由 **`55.56%` / `70.08%` 跃升至 `87.18%`**（全周期 SLO **`89.68%`**），用户 P90 TTFT 降低 **`42.9%`**（`582.6 ms → 332.5 ms`），故障解除后自动自愈恢复均衡分担（**`48.89%`**）。

---

## 零显卡本机 5 秒交互演示

```bash
pip install aiohttp numpy pytest pytest-asyncio
pytest -v
python src/demo_local.py
```

---

## 实测图表一览

- **图 1：纯延迟平面重叠现象与跨层 NVML 功耗/带宽解耦特征**  
  ![图1](./figures/fig1_hardware_fault_fingerprints.png)
- **图 2：双 `vLLM` 副本三阶段（稳态→灰故障→自愈）TTFT 轨迹与动态健康分演化**  
  ![图2](./figures/fig2_three_phase_failover_timeline.png)
- **图 3：三随机种子路由策略消融对比（SLO 达标率、尾延迟与慢卡泄漏/恢复占比）**  
  ![图3](./figures/fig3_router_ablation_3seeds.png)
- **图 4：跨层故障分类混淆矩阵（91.1%）与金丝雀探测周期权衡曲线**  
  ![图4](./figures/fig4_confusion_and_canary_tradeoff.png)
- **图 5：`v1.1` 零软件代理双独立物理 L4 GPU 故障隔离与金丝雀自愈轨迹（3 随机种子，756 条流）**  
  ![图5](./figures/fig5_dual_physical_gpu_validation.png)
