# 站点域第一轮结果记录（v01）

日期：2026-11-20（珀斯）
状态：记录。第一轮按已登记的规则结束；它的文件此后只读，不改、不删、不重跑。

## 1. 结果

| | USGS（日均流量） | GHCN（日最高气温） |
|---|---|---|
| 取数 | 2026-11-19T18:27:15Z 完成 | 2026-11-20T01:33:33Z 完成，在 72 小时时限内（第一次启动 2026-11-19T17:49:41Z） |
| 候选对 | 2,578 | 2,922（第一梯队 2,754，第二梯队 168） |
| 已筛 | 1,276（到 512 对通过为止，候选未用尽） | 2,922（候选用尽） |
| 通过 | 512 | 69 |
| 失败请求 | 0 | 0（见第 3 节） |
| 建世界 | 2026-11-19T18:46Z 停止：`Leak check failed (C, world 6)` | 2026-11-20T01:40:51Z 停止：`Fewer than 8 worlds can be filled: the domain stops (no rule is changed)` |
| 写出的世界 | 无 | 无 |
| 停止规则 | 泄漏检查出现非低信息命中 | 可填满的世界少于 8 个（69 对，W = 2） |

门槛（单域修订）：2026-11-20T01:41:26Z 运行一次，情况 **C**，理由是 USGS 的泄漏停止（本版泄漏停止一律为 C）。记录 `protocol/single_domain_gate_record_v01.json`（b5b6eb258a8fe262…）。按修订，后续每一步拒绝；继续与否是单独的决定。

两个域都没有训练，没有做任何站点预测。

## 2. 原因

**USGS。** W = 16，每个世界的 64 个主储备都填满。第 6 个世界的评测单元 10（站点 USGS-02231600）的早期历史片段在 2025-04-11 至 2025-04-26 的 16 个值（0.09、0.05、0.01 和 13 个 0）与同一站点 post_near 目标窗口（2026-05-17 至 2026-06-01）逐字节相同；窗口恰有 4 个不同的值，按冻结规则（少于 4 个才算低信息）不算低信息。这个片段各政策共用，8 个政策里是同一处命中。其余 15 个世界在每个政策下都通过全部检查。

**GHCN。** 2,922 对里 525 对通过规则 A 以外的全部规则，其中只有 69 对的两个成员在 2026-05-01 至 2026-10-16 每天都有记录。只差规则 A 的 456 对，最早缺失的日期落在 2026 年 10 月的有 271 对，9 月 63 对，8 月 34 对，7 月 39 对，6 月 28 对，5 月 21 对：取数日（2026-11-20）离窗口末尾只有 35 天，最近两个月的记录多数尚未交付。2020 年的演练用的是早已补齐的数据，暴露不了这种延迟。

## 3. 运行方式与一处需要报告的情况

- 每次启动都经 `scripts/formal_launch_v01.py`（启动日志 72 行：GHCN 63 次，USGS 9 次）。启动记录 `data/domains_v01/formal_launch_v01.json`（994fe9c06b7001a6…）写于 2026-11-19T17:49:40Z，写明单域修订的登记记录，修订生效。
- 取数分段运行：先在本机的 Linux 环境里每段约 160 秒，GHCN 从 2026-11-19T19:23:46Z 起改在 macOS 终端里每段 600 秒。每段只在请求缓存一致时结束（缓存文件数等于请求记录数，没有残留的 `.part` 文件）。
- NCEI 的数据服务在迁移期间不稳定：GHCN 共记录 292 次出错后重试（IncompleteRead 274、HTTP 503 11、RemoteDisconnected 5、TimeoutError 2），涉及 173 个请求；USGS 145 次，涉及 105 个请求。
- **需要报告的情况。** 冻结的取数程序规定一个请求最多试 10 次，仍失败就记为取数失败、不再请求。程序每次重新启动，尝试次数从头计。GHCN 有一个请求（候选顺序 85–89 的 5 对所在的那一批）在 2026-11-19T20:33:53Z 至 20:43:06Z 的同一段里连续 10 次失败；程序在第 10 次失败后的等待期间到了分段时限而结束，失败还没有记入记录。下一段重新请求，2026-11-19T20:45:51Z 取到。这 5 对里有 1 对通过（顺序 89）。如果那一段没有被时限打断，这一批会记为取数失败，通过的对数是 68 而不是 69。两种情况下 GHCN 都只有 2 个世界，停止规则和门槛的判定都不变。这一情况在登记和论文里如实写明。USGS 没有请求接近 10 次（单个请求最多 5 次出错）。
- macOS 上写出的候选和筛选结果，与 Linux 上用冻结函数断网重放的结果比对：候选站点相同（10,202 个）；候选对的成员、顺序、梯队相同；2,922 条筛选记录的每个判定字段都相同，通过的 69 对和只差规则 A 的 456 对两边一致；92 对的站间距离在末位有差别（不超过 1.4e-14 km），所以两个平台写出的文件不是逐字节相同。
- 建世界和门槛在本机的 Linux 环境里运行（Python 3.10.12，numpy 2.2.6）。

## 4. 证据文件

| 文件 | SHA-256（前 16 位） |
|---|---|
| `data/domains_v01/formal_launch_v01.json` | 994fe9c06b7001a6… |
| `data/domains_v01/formal_launches_v01.jsonl` | f6f20dc9e2625742… |
| `data/domains_v01/usgs/acquisition/acquisition_report.json` | 6895afd8bb693f45… |
| `data/domains_v01/usgs/acquisition/candidates.json` | 375fce2615ab32d5… |
| `data/domains_v01/usgs/acquisition/screening_log.json` | 42c5bb8ba4e54af4… |
| `data/domains_v01/usgs/acquisition/passed_pairs.json` | e7397843e4e2c0df… |
| `data/domains_v01/usgs_formal_build.log` | 88d30620cc492543… |
| `data/domains_v01/ghcn/acquisition/acquisition_report.json` | c20877ffddecfc4d… |
| `data/domains_v01/ghcn/acquisition/candidates.json` | 6853469b3fb9a205… |
| `data/domains_v01/ghcn/acquisition/screening_log.json` | b0bb0786cb15cd20… |
| `data/domains_v01/ghcn/acquisition/passed_pairs.json` | ce3327f33edc7899… |
| `data/domains_v01/ghcn/acquisition/a_removed_pairs.json` | 87b0c486e8f55a6b… |
| `data/domains_v01/ghcn/acquisition/raw/requests.jsonl` | b8d2bdff0bba4eeb… |
| `data/domains_v01/ghcn/acquisition/raw/errors.jsonl` | 8d077d8be4c0a3c3… |
| `data/domains_v01/ghcn/acquisition/raw/formal_start.json` | 80f92f6842de2e0e… |
| `data/domains_v01/ghcn_formal_build.log` | a46a7422abebd08e… |
| `protocol/single_domain_gate_record_v01.json` | b5b6eb258a8fe262… |

门槛记录另列出它核对过的 15 个证据文件及其完整 SHA-256。收尾时的比对和重算在 `evidence/station_first_attempt_closure_v01/`。

## 5. 之后

2026-11-20 定：站点域做第二轮，另行登记，在任何站点预测和训练之前生效（`protocol/STATION_SECOND_ATTEMPT_DRAFT_v03.md`）。GHCN 第一轮只有 2 个世界，第二轮的分支 R 不成立，走分支 S。
