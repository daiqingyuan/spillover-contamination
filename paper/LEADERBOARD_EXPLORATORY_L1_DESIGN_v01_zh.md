# 公开排行榜容差：探索性分析 L1 的设计

- 日期：2026-12-20（UTC）。
- 性质：探索性分析，在冻结的排行榜分析（protocol/LEADERBOARD_TOLERANCE_DESIGN_v01_zh.md）结果已知之后定义。
- 问题：(1) 冻结分析报告的 59 个“在改写题上次序相反”的相邻比较里，有多少是原题同分、只按模型名排序的；(2) 原题上严格领先的相邻比较，按原题容差 B_crit 分组后，在改写题上反转的比例。

## 定义

1. 相邻比较：冻结分析输出的 LB_{基准}_adjacent.csv，每个基准 46 个。同分：原题差值的绝对值不超过 1e-9。
2. 改写题上次序相反：LEADERBOARD_RESULT.json 中 adjacent_reversed_on_rephrase_list 列出的比较，即改写题上 leader 减 follower 小于 0。
3. 严格反转：原题差值大于 1e-9，且在改写题上次序相反。平局被打破到另一边：原题同分，且在改写题上次序相反。
4. 容差分组，只看原题上严格领先的比较：B_crit 不超过 1e-9；0 < B_crit ≤ 1；B_crit > 1。每组的比较数和严格反转数，四个基准合计，也分基准给出。
5. 全部配对（LB_{基准}_pairs.csv，每个基准 1,081 对）中的同分个数。

## 核对

- 每个基准的同分数加严格领先数等于 46。
- 严格反转数加平局打破数等于冻结分析的次序相反数。
- B_crit > 0 的严格领先数等于冻结分析中 b = 0 时成立的相邻领先数（合计 16）。

## 输入与输出

- 输入：evidence/leaderboard_tolerance_v01/ 下的 LEADERBOARD_RESULT.json 和 8 个 LB CSV；SHA-256 记入输出。
- 脚本：scripts/leaderboard_tolerance_exploratory_l1_v01.py。
- 输出：evidence/leaderboard_tolerance_v01_exploratory_l1_v01/L1_RESULT.json。

## 报告

正文 §10 和 Figure 6(b) 分开报告严格反转和平局，并给出按容差分组的反转比例；在线附录给出分基准的计数。改写同时改变措辞和难度，这一计数检验原题容差在同一批题的另一种写法上是否可靠，不度量外溢。
