# 并发查询接入与 6 项端到端正确性门槛报告（2026-12-01）

执行环境：`node3`，绑定 NUMA1（`--physcpubind=24-39 --membind=1`），工作目录 `/mnt/pmem0/wz-hvs-concurrent-query-20261201/`，全程未触碰 NUMA2（`hvs-full-steady`）、NUMA3 或 NVMe3。数据夹具为 `/mnt/pmem0/wz-pq-ssd-update-20261127/small/`（5,000 点初始 B 图 + 1,000 待插点 + 500 报告查询）。

## 1. 实现摘要

- **三文件页版本与单调版本校验**（`page_versions.{h,cpp}`, `page_reads.h`）：将 `coordinates` 纳入 `PageVersions`，新增 `publish_page` / `replace_flushed` 单调逻辑页版本校验（配合 `PageStore` 逻辑页写锁防止多线程同页覆盖），新增 `Draft::resize` 支持 PQ 重排扩缩页表，`acquire_staged_only` 避免插入批内中间脏页消耗物理槽位。
- **独立直接 AIO 与物理槽位存储**（`direct_aio.{h,cpp}`, `thread_pool.h`）：在实验目录内封装 `libaio` 读写路径（不改根目录 `src/`）：`io_getevents` 遇 `-EINTR` 重试，逐项校验 `res == expected_bytes && res2 == 0`，支持物理槽位按需扩展（DRAM 分段无锁数组 + O_DIRECT 文件）；`FixedThreadPool` 为查询和更新工作线程自动注册/注销 `io_context_t`。
- **引擎接入**（`dual_update_concurrent.cpp`，`implementation/update_store.{h,cpp}` 与 `implementation/dual_update.{h,cpp}` 仅增加 `#ifdef HVS_CONCURRENT_QUERY` 及 `options_.concurrent_query` 门控）：
  - `search_concurrent` 全程只使用 `pin()` 得到的 `QueryView`（入口、PQ 位置表、可见范围、三文件页映射），不读可变成员，未落盘坐标页通过暂存快照可见。
  - `update_mutex_` 显式串行化插入单点提交与删除合并 / PQ 重排 `Draft` 发布，与并发 `search` 完全不互斥。
  - 删除合并改写页写入新 COW 物理槽位并通过 `Draft` 原子切换，保留原有修复规划分支与 `update_incoming` 的 `std::find` + `erase` 语义。
  - 锁等待观测（`concurrent_telemetry.h`）按线程局部零争用统计 Epoch 读写锁、Slot 发布、`deletion_mutex_`、`incoming_mutex_`。

## 2. 全部 6 项门槛验证结果（同一份最终源码 SHA-256）

| 门槛 | 覆盖内容 | Ordinary (`-O3`) | ASan + UBSan + LSan | TSan (`halt_on_error=1`) |
|---|---|---|---|---|
| 组件测试 (`check_page_versions`) | 坐标页暂存可见、版本拒绝、PQ 扩缩容、双合并槽位回收 | PASS | PASS | PASS |
| 门槛 1 (DRAM & PMEM0) | 定向暂停搜索 + 未提交不可见 + 未刷盘坐标页可见 + 同页插入交错 | PASS | PASS | PASS |
| 门槛 2 (DRAM G1/G3 & PMEM0 G3) | 并发查询下交错删除合并 + 在线 PQ 重排扩/缩容（跨 0..4 代，零已删点返回，距离逐条核对） | PASS | PASS | PASS |
| 门槛 3 | 上述及门槛 5/6 在 ASan/UBSan/LSan 与 TSan 下全量通过（无任何抑制规则） | — | PASS | PASS |
| 门槛 4 | 关闭并发单线程 1 万点与未编译 `HVS_CONCURRENT_QUERY` 基线逐字节一致；8 线程 `new_zero=0`, `unreachable=0/0` | PASS | PASS | PASS (ST+`on`) |
| 门槛 5 (DRAM & PMEM0) | 人为延长 0 代查询横跨 2 次合并 + 1 次 PQ 重排，验证保留、退出后立即回收、第 3 次合并复用（`topo extent=597 live=200 reusable=397`） | PASS | PASS | PASS |
| 门槛 6 (DRAM G1/G3 & PMEM0 G3) | 8 线程高冲突同页并发插入 500 点 + 4 线程并发查询，随后逐边、入度账本、入邻居表、坐标逐字节全量审计（`new_zero=0`） | PASS | PASS | PASS |

### Gate 4 逐字节一致性指纹（基线 vs `concurrent_query=false` 完全一致）

```text
graph=cc293f08d659ed86
coords=d3cac14c1768eacd
pq=e34baec9c2807dce
entries=3a3436379251a2b1
queries=aa5875f1f82fd0a
```

## 3. 锁等待性能观测（要求 4）

| 构建 | 并发查询总数 | `epoch_read` 占比 | `epoch_write` 占比 | `slot_publish` 占比 | `deletion_mutex_` 占比 | `incoming_mutex_` 占比 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary (`-O3`) | 9,809 | 0.3663% | 0.0481% | 0.1202% | 0.0099% | 0.0153% |
| ASan + UBSan | 13,058 | 0.3187% | 0.0345% | 0.1030% | 0.0093% | 0.0083% |
| TSan | 116,264 | 0.1969% | 0.0310% | 0.0633% | 0.0051% | 0.0106% |

结论：所有锁等待占比均低于 **0.37%**，远低于 5% 阈值，按协议暂不做分片或无锁化；正式混合负载压测将继续采集同口径指标。

## 4. 远端日志与源码清单

- 日志目录：`node3:/mnt/pmem0/wz-hvs-concurrent-query-20261201/logs/`（`component-v2-{ordinary,asan,tsan}.log`、`gate4-baseline.log`、`gates-{ordinary,asan,tsan}-all.log`）
- 最终源码 SHA-256 清单：`node3:/mnt/pmem0/wz-hvs-concurrent-query-20261201/source-v2.sha256`
