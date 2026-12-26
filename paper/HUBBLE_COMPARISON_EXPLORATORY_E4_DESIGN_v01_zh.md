# Hubble 模型比较：探索性分析 E4 的设计

- 日期：2026-12-19（UTC）。
- 性质：探索性分析，在前瞻检验的结果已知之后定义。
- 问题：被比较的配置不参与标定时，范围余量 B_unknown 在 P1 中能否让每个宣布保持干净差距的方向。

## 定义

1. 对 P1 中的每个比较（时机模型 A 对配置 B 的扰动模型，任务 r），用除 B 以外的标定配置重新计算外溢范围 R(r) = [min(0, min σ_c(r)), max(0, max σ_c(r))]，余量取其宽度（变体 five）。
2. 更严格的变体再去掉 1B/100B，即时机模型所属的配置（变体 four）。
3. 宣布、反向宣布、清楚反转和评测者覆盖的定义与前瞻检验相同：删题后差距的配对 95% 区间越过余量才宣布；宣布方向与干净差距点估计相反为反向宣布；干净差距的区间同时不含 0 为清楚反转；干净差距点估计落在 [l − B, u + B] 内为覆盖。
4. 两种模型集合各算一次：全部模型；去掉未通过环境核对的三个模型（8B/100B 孪生模型、Q1、Q2），此时标定配置为其余五个。

## 输入与输出

- 输入：evidence/hubble_comparison_v01_evaluation/analysis/ 下的 HELDOUT.json、CALIBRATION.json、REPORT.json，SHA-256 记入输出。
- 脚本：scripts/hubble_comparison_exploratory_e4_v01.py。
- 输出：evidence/hubble_comparison_v01_exploratory_e4_v01/ 下的 E4_RESULT.json 和四个逐比较 CSV。

## 报告

正文报告全部模型下的 five 变体；附录给出两种模型集合、两个变体的全部结果。
