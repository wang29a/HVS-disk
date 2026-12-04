# 第 0 步盘点（2026-11-27）

查读范围为本地 `codex/dual-space-update-beam-v3` 的 `2b39a577806f5bbd17380dc116f6f82ef01c5d0b`、后续 E2 合并归档、node3 上可读的 DEG 历史工作树，以及 FreshDiskANN 和 ACTIVE 原文。本阶段只核对源码与工作负载。

## 0.1 beam-v3 的 PQ 用途和外存改动点

| 路径 | 当前行为 | 外存接入点 |
|---|---|---|
| 加载与插入发布 | `DualUpdate` 按 `max_points` 预分配两套 PQ 数组。加载已有码，插入调用 `deflate_vec` 写入数组。PQ、坐标、前后向边就绪后才发布已提交标记 | 第三个页文件 `pq.pages` 保存 128 B 联合码，8 KiB 每页 64 点。新码按追加位置分组写回，写完才发布。码本和距离查表继续驻内存 |
| 插入候选搜索 | `insert_candidates` 用新点原始向量生成两套 ADC 查表，按束取候选已有点的两套内存码，继续双空间 Pareto 排序。新点最终选边固定用 exact | 把 `DualPQScorer` 的数组聚集换成按物理 PQ 页去重、批读、组装码，复用 ADC 和候选顺序。新点 exact 仍走坐标页 |
| 反向边重剪 | 未满时追加。满度时 `select` 默认 exact，从坐标页取数。PQ 对照通过 `pq_pair` 直接读两个节点的内存码并计算码对码距离 | 仅 PQ 重剪切换到联合 PQ 页提供器。按源点和候选集批量准备码。默认 exact 继续读取坐标 |
| 删除与合并 | `erase` 只置删除位。合并读拓扑形成候选，再调用与反向重剪共用的 `select`。默认 exact，PQ 模式才用 `pq_pair` | 修复候选定位、候选距离、区间计算分别计数。PQ 修复或 ACTIVE 距离重算若采用 PQ，接入同一页提供器 |
| 查询 | `search` 以 α 融合两套 ADC 分数，束搜索后用坐标做 exact 精排。现有拓扑每条边只有 ID | 查询启用区间过滤，在申请邻居 PQ 页前按边区间筛除候选。精排沿用坐标页批读 |
| 正常退出快照 | `snapshot` 除状态还逐节点写两套常驻 PQ 码 | 快照及恢复审计需引用并验证 PQ 文件身份，区分持久化操作与正式阶段 I/O |

`PageStore::Impl` 的文件描述符、容量、锁、版本和计数器目前只有拓扑、坐标两项。`Context` 也按两类页管理私有缓冲。改为第三类后，0% 表示没有跨查询常驻 PQ 码，仍需要码本、固定执行器状态与操作私有 I/O 缓冲。5% 和 20% 缓存需要定义记账与已提交数据的可见性。读写页、字节和批次数在 PageStore 按文件记账，同时间窗另采设备计数。现有 beam-v3 仅在单次插入内按反向页分组，协议要求在更新批内合并同页写回，需要用私有计划和页版本校验保留已有的边与提交顺序。

格式也需一起改。beam-v3 只接受 no-alpha 元数据，拓扑是 `4+40×4=164 B`。已有 `prune_detailed` 生成浮点区间，当前 `prune` 只保留 ID。新实验在写前保存算法产出的区间，再编码为 Merge-2 的 `4+40×8=324 B`，显式处理未满追加边及入度保护补回边的区间来源。若两套边距离各用一个 float32 与拓扑同存，则记录为 `4+40×16=644 B`，8 KiB 页密度从 25 降至 12，需按实际查询读页测量。 [beam-v3 源码](https://github.com/wang29a/HVS-disk/blob/2b39a577806f5bbd17380dc116f6f82ef01c5d0b/experiments/update-beam-v3-2026-11-17/implementation/dual_update.cpp#L193)

## 0.2 删除修复与 FreshDiskANN 的关系

在指定提交的 `DualUpdate::consolidate` 中，先冻结删除位图并暂存被删除点的存活出邻居，再扫全集拓扑页。对于存活点 `u`，候选为它仍存活的旧邻居，以及原路径 `u→d→v` 中被删除点 `d` 的存活出邻居 `v`。去重后用双空间 DEG 剪枝，默认以原始向量距离重剪，再按页替换邻居表和清理删除行。该路径走原有页锁、版本校验和入度事务。它没有按连接损失分档。 [beam-v3 合并代码](https://github.com/wang29a/HVS-disk/blob/2b39a577806f5bbd17380dc116f6f82ef01c5d0b/experiments/update-beam-v3-2026-11-17/implementation/dual_update.cpp#L840)

FreshDiskANN Algorithm 4 的重连候选也是存活直接邻居加被删邻居的出邻居，最后用单空间 Vamana `RobustPrune`。其论文里的 α 是剪枝松弛系数，和本实验的查询融合权重独立。ACTIVE 原实验的双向量 NRBR 路径则在同样的候选重连结构上调用 `DEG2Neighbor` 计算区间。node3 对应 `Delete(3) → Delete_freshdiskann → UpdateIn_Out_Neighbor`。 [FreshDiskANN Algorithm 4](https://suhasjs.github.io/files/freshdiskann-arxiv.pdf) [ACTIVE 论文 §6.1](https://arxiv.org/html/2610.35751v2#S6.SS1)

后续 E2 的 `update-merge-v4` 才增加只读全局规划、前驱转交或入口搜索补边，先写补边页、最后删除行。这一修订独立于指定分支。 [E2 合并修订](../update-merge-v4/README.md)

## 0.3 node3 的 ACTIVE 实现

在 `/mnt/nvme3/linsy/EPDG/DEG` 找到可读的作者侧源码与运行脚本。插入方式 8 在 `src/component_update.cpp:198–219` 调用 `DEG2NeighborOPT`，再转入 `src/component_prune.cpp:443` 的 `PruneInnerOPT`。代码对第一 Pareto 层双向处理，对后续层用双空间距离对之间的角度筛选比较。删除方式 8 在 `src/component_update.cpp:335–358` 调用 `Delete_multirepair_pf`（1891 行起），用反向邻接定位受影响点，按存活出邻居数选用入邻居修复、受影响层扩展或多层扩展，最终调用同一个角度剪枝函数。源码结构可与论文 Algorithm 2、3 对照。 [ACTIVE 原文](https://arxiv.org/html/2610.35751v2)

已核实两点源码口径。该快照把第一档入口写成有入邻居且出度至少 `floor(2R/3)`。例如 R=40 时边界为 26，论文公式的 `CL≤1/3` 对应至少 27。该快照的入邻居记录还携带双空间距离，轻度修复直接读取它们。距离关闭档需对这些访问也走重算路径，避免反向表无意携带免费距离。另有 `/mnt/nvme3/linsy2/DEG-linsy`、`/mnt/nvme3/wz/DEG-linsy` 和 `revision/test_for_profiling` 等不同快照。已找到完整算法源码，无需上传。尚无发表结果绑定的 commit 或二进制身份，不能把任一快照直接标成论文原二进制。 [ACTIVE Algorithm 3](https://arxiv.org/html/2610.35751v2#S5.SS2)

作者目录已核实的 SHA256 如下。

| 文件 | SHA256 |
|---|---|
| `src/component_update.cpp` | `ecc3a8dfd67c6a9df60497dc6f700c5b2aa3fffd59bf70a236260481e1373b55` |
| `src/component_prune.cpp` | `32e8a72286858f1a6b46ca24f1516ab0517c7568b3096892058a95033dc19947` |
| `include/update.h` | `4b21685b097e4feba65091f61f99d2e4b7bca63ad152c167ee292c3ec91d135f` |
| `include/component.h` | `b2a7dabf3d0e3b36a0e666379c5f084a284ea677057e3d55d51cdabeb6c35bb5` |
| `include/index.h` | `3a4a7f74d25966be7d28a04f2f8f12385e798e8a608c76551492d32a98ed22f8` |
| `run/insert_1.sh` | `e6e409e6a0d37d1a72f6f039e55295045354d71b32852f45de3dd79e9507ac44` |
| `run/update_1.sh` | `c89b340dda892eb56eab232bea60fc4d1efa0691af6e9268793549c00f5cbf6b` |

## 第 3 步需要确定的工作负载

ACTIVE 正文 §6.1 默认十批各 1%，0.1%–10% 是另列的批大小对照。修订版 2 的 10% × 10 批若严格按全量固定比例，从 50% 初始图出发在第 5 批用完该数据集剩余向量，从全量图删除会在第 10 批清空索引。第 10 批的查询和非空重建参照因而无法同时定义。第 0 步保留原协议文字，正式安排 10% 档之前需确定此处的批数和样本口径。 [ACTIVE 工作负载](https://arxiv.org/html/2610.35751v2#S6.SS1)
