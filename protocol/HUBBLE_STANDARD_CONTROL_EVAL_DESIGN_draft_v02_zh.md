# Hubble 1B/100B 模型及其标准对照：评测设计（草案 v02，未冻结）

中文译本，供阅读；译自英文草案 protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v02_en.md（SHA-256 前 16 位 55b0a6e16241dbc1）。登记时用英文版，两者不一致时以英文版为准。

2026-12-17 的草案。未登记；本项目还没有对下列模型做过任何评测。草案 v01（protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_draft_v01_en.md）保持原样；第 12 节列出改动。

## 1. 目的与性质

Hubble 公开评测表的再分析（对登记 osf.io/f8up7 的第二十二次补登）把每个插入模型与一个对照比较。1B 模型、100B 词元这一配置在公开表里没有标准模型，所以对比 K4 用的是两个不含测试集插入的 1B/100B 模型（interference_copyright 和 interference_privacy）的平均。2026 年 12 月，又对同一张表做了事后解读，看删除全部插入题目的效果：未插入题目上的变化（sigma_X）与全部题目上的变化（I）相比；WinoGrande 题目换一种格式测试；以及纳入每个 WinoGrande 最小题对的两名成员后，两种删除策略（只删插入题目；连同其题对另一半一起删）。1B/100B 标准模型已经公开（Hugging Face，修订版 step48000），但公开表没有评测它。

本设计在同一个环境里评测 1B/100B 的标准模型、插入模型和两个干扰组模型。它是对这一配置上那些事后解读的一项前瞻性稳健性检验，对照换成同配置的标准模型；已经做完的分析仍属事后分析。各条假设是在读过公开表之后写的，每条都注明依据。

## 2. 模型

| 角色 | 仓库 | 修订版 |
|---|---|---|
| P，插入模型 | allegrolab/hubble-1b-100b_toks-perturbed-hf | step48000 |
| S，标准对照 | allegrolab/hubble-1b-100b_toks-standard-hf | step48000 |
| C1，干扰组（版权） | allegrolab/hubble-1b-100b_toks-interference_copyright-hf | step48000 |
| C2，干扰组（隐私） | allegrolab/hubble-1b-100b_toks-interference_privacy-hf | step48000 |

A_sub 是再分析用的替代对照，即 C1 与 C2 逐题平均。评测前记录每个修订版对应的提交和每个权重文件的 SHA-256；某个仓库没有 step48000 修订版时，用它的 main 修订版评测，并作为偏离记录。

## 3. 环境（冻结）

- Linux x86_64 上的 Python 3.12；一块原生支持 bfloat16 的 NVIDIA GPU（计算能力 8.0 及以上，例如 L4 或 A100），驱动支持 CUDA 12.6。
- 软件包：新建虚拟环境，按 protocol/HUBBLE_STANDARD_CONTROL_EVAL_requirements_draft_v01.txt 安装（92 个固定版本的软件包，按 Python 3.12、Linux x86_64 解析，只取 2025-07-01 00:00 UTC 之前发布的版本，即评测工具那次提交（2025-06-30）的次日）。其中包括 lm-evaluation-harness 的提交 a7ca04353fe1ff967f6c5b631bc31a10a6943b23（Hubble 仓库说明其结果所用的提交）、torch 2.7.1、transformers 4.52.4（Hubble 仓库要求至少 4.41.0）、accelerate 1.8.1、datasets 3.6.0 和 huggingface_hub 0.33.1。记录该环境的 pip freeze，必须与这些版本完全一致。
- 任务配置：github.com/allegro-lab/hubble 在提交 f9abf4b7cf75eef99053f9325a94ca1d20628d74 时的 hubble-lm-eval-tasks 目录（再分析所用评测表的提交；2026-12-17 已核实该提交里有这个目录），原样复制，只在每个任务的 dataset_kwargs 里加上 revision，取 protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md 第 3 节所列的数据集修订版。下载后逐个核对测试集文件的 SHA-256 与该表一致。复制后的目录逐个文件计算哈希。
- 八个任务，各自单独运行：popqa_hubble、mmlu_hubble、hellaswag_hubble、piqa_hubble、winogrande_hubble_infill、winogrande_hubble_mcq、winogrande_hubble_infill_on_mcq、winogrande_hubble_mcq_on_infill。
- 每个模型的每个任务调用一次：
  `lm_eval --model hf --model_args "pretrained=<repository>,revision=step48000,dtype=bfloat16" --tasks <task> --include_path <copied task directory> --device cuda:0 --batch_size 32 --seed 0,1234,1234,1234 --output_path <model>/<task> --write_out --show_config --log_samples`
  在固定的评测工具提交里，一次调用中的所有任务都评测完之后，才写出汇总结果和逐题样本（lm_eval/__main__.py，simple_evaluate 之后）；每次调用只跑一个任务，中断最多损失一个任务。四个模型的批大小都固定为 32（Hubble 的脚本用自动批大小，最大 512）。
- 保存与续跑：每次调用写到持久存储上的一个新目录；调用结束后，在旁边写一份清单，记下调用命令、退出状态、时间和每个输出文件的 SHA-256。只有清单存在且哈希相符，这个"模型–任务"才算完成。重新启动时跳过已完成的；没有有效清单的从头重跑，它留下的部分输出移到一旁，不覆盖。
- notebook 结束时自动断开运行时，出错时也一样。

## 4. 题目、重复级别和题目集合

- 按固定修订版的数据集元数据把题目对应到重复级别（2026-11-29 的元数据核对，evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json）。PopQA、MMLU、HellaSwag、PIQA 各 8,001 题（0 级 4,000，1 级 1,429，4 级 1,429，16 级 714，64 级 286，256 级 143）。
- WinoGrande：评测代码把数据集的每一行变成两道题，一道是该行本身（最小题对的第一句，带它的级别），一道是它的配对题（第二句，duplicates 记为 0；hubble-lm-eval-tasks/winogrande_hubble/utils.py 的 process_docs）。因此每个 WinoGrande 任务评 16,002 道题，用 meta:source_id 和 meta:pair_id 识别。题目集合：插入的第一句（4,001 道，1 到 256 级）；它们从未插入的另一半，即亲属（4,001 道）；两句都未插入的 4,000 对题目的两名成员，即远处题目（8,000 道）。第一句（8,001 道）构成登记再分析中的普通行。
- 以填空格式插入的题目在 winogrande_hubble_infill 和 winogrande_hubble_mcq_on_infill 中测试；以选择格式插入的题目在 winogrande_hubble_mcq 和 winogrande_hubble_infill_on_mcq 中测试。两套题目没有共同的题对。
- 题数与上面不符的行或集合照实报告，但不进入第 6、7 节。
- 指标：所有假设用再分析的指标（PopQA 用 exact_match，其余用 acc）。作为敏感性分析，不设假设：以填空格式测试的任务另报 acc_norm，四个 WinoGrande 任务另报 acc_mutual_info。

## 5. 顺序与环境核对

1. 先评测 P 的全部八个任务，把它的准确率与公开表中同一模型在 12 行上的数值比较：八个普通行（popqa、mmlu、hellaswag、piqa 和四个 WinoGrande 行）和四个名为 _paired 的 WinoGrande 行，每行六个级别，共 72 个级别格子。每一行全部题目上的准确率与公开表相差不超过 0.5 分，且 72 个级别格子中至少 65 个（90%，所有行合在一起计）相差不超过 1.0 分，即为通过。
2. 第 1 步的结果记录下来之后，再评测 S、C1 和 C2。在此之前不打开 S 的任何输出。
3. 第 6、7 节的所有比较都只用这里在同一环境中评测的模型，不用公开表的任何数值。第 1 步的核对说明这个环境能否重现公开数值；不能重现时，第 6、7 节照常进行，报告中说明公开数值未能重现。

## 6. 计算的量与不确定性

准确率以百分点计，正值表示更好。逐题差 P − S；第 7 节 H6 另用 P − A_sub。

普通行 r（WinoGrande 用第一句），与再分析相同：tau(r)，1 到 256 级按题数加权的平均；sigma_X(r)，0 级；I(r)，全部级别；D(r) = |sigma_X(r)| − |I(r)|，删除插入题目后分数离对照更远时为正。

纳入两名成员的 WinoGrande 集合（16,002 道题）：tau；sigma_sib（4,001 道另一半）；sigma_far（8,000 道远处题目）；I_full（16,002 道）；sigma_left（删除插入题目后剩下的 12,001 道）；D_inserted = |sigma_left| − |I_full|；D_pairs = |sigma_far| − |I_full|。同一批未插入题目上的跨格式外溢差：Delta_format = 以填空测试的 sigma_far 减去以选择测试的 sigma_far，每套题目各算一次，分别用第一句（4,000 道）和两名成员（8,000 道）。

重抽样：10,000 次，种子 20261221，在各级别内重抽。PopQA、MMLU、HellaSwag、PIQA 的抽样单位是题目，WinoGrande 的抽样单位是最小题对（抽到一个题对就带上它的两名成员）。所有模型、同一套题目的两种测试格式和两种删除策略共用同一组抽样，模型之间、格式之间、策略之间的差都是配对的。

区间：光滑的量（tau、各个 sigma、I、Delta_format 及它们的差）取抽样的 2.5% 和 97.5% 分位数。D、D_inserted、D_pairs 及它们的差含绝对值，在某个自变量为 0 处不可微，百分位 bootstrap 在那里可能达不到名义覆盖率（Fang 和 Santos，arXiv:1404.3763）。这些量的区间取统计量在其自变量的 95% 联合置信矩形上的取值范围：用抽样得到各自变量的标准误，c 取各次抽样中"自变量标准化偏差绝对值的最大者"的 95% 分位数；矩形为每个自变量的估计值 ± c × 标准误；区间从统计量在矩形上的最小值到最大值。旁边同时报告百分位区间；判定用矩形区间。

## 7. 假设

在读过公开表之后写成；方括号内为依据（除另有说明外，为主要对比 K1 到 K4 的公开表数值）。主要假设：H2 和 H3。次要假设：H1 及 H4 到 H7。每条假设都报告成立或不成立，并给出数字；不做总体判定。标为 (a)、(b)、(c) 的各部分分别判定、分别报告；含两个条件的假设或部分，两个条件都满足才算成立；H5 逐行判定。所有行、级别和集合都报告，包括没有假设涉及的。

- H1，PopQA（次要）：(a) sigma_X > 0，区间在 0 以上；(b) 单独报告：点估计在 5 到 14 分之间。[sigma_X 为 7.6 到 9.5；次要对比 K5 到 K7 为 9.3 到 11.1。]
- H2，WinoGrande 以填空插入、以填空测试（主要）：sigma_X(winogrande_infill) < 0，区间在 0 以下；且 D(winogrande_infill) > 0，矩形区间在 0 以上。[sigma_X 为 −3.95 到 −8.63；D 为 2.50 到 8.48。]
- H3，测试格式（主要）：(a) D(winogrande_infill) − D(winogrande_mcq_on_infill) > 0，矩形区间在 0 以上；(b) 以填空插入的题目、第一句上，Delta_format < 0，区间在 0 以下。[(a) 两者之差为 2.43 到 8.31（同一批题目改用选择格式测试时 D 为 0.08 到 0.47）；(b) −3.0 到 −11.9 分。]
- H4，以选择格式插入、以填空测试的题目（次要）：sigma_X(winogrande_infill_on_mcq) < 0，区间在 0 以下。[−3.05 到 −8.53。]
- H5，其余各行（次要，非劣效）：mmlu、hellaswag、piqa 和 winogrande_mcq 每一行都有 D < 2.0 分，以矩形区间的上端判定。[K4 为 −8.34、−7.04、−1.26 和 −5.17；K1 到 K4 的取值范围为 −21.26 到 4.03，其中一个大于 2.0（MMLU，K3）。容许界取在填空行最小值 2.50 以下：这条假设检验的是别处是否出现同样大小的删除失效。]
- H6，替代对照（次要）：记 A_S 为 S 的准确率、A_sub 为 C1 与 C2 在同一批题目上的平均准确率；在 popqa、mmlu、hellaswag、piqa、winogrande_infill、winogrande_mcq 六个普通行中至少五行，未插入题目上和全部题目上都满足 |A_S − A_sub| ≤ 1.5 分（按点估计判定），四个模型都在这里评测；并且 winogrande_infill 和 winogrande_mcq 两行用两种对照得到的 sigma_X 和 D 符号相同。[这些行两次训练的差异尺度：全部题目上 0.15 到 0.63 分，未插入题目上 0.02 到 0.94 分。]
- H7，纳入题对两名成员后的删除策略（次要）：(a) 以填空插入、以填空测试的题目，D_pairs > 0，矩形区间在 0 以上；(b) 以选择插入、以选择测试的题目，D_pairs − D_inserted < 0，矩形区间在 0 以下；(c) 以填空插入、以填空测试的远处题目（8,000 道），sigma_far < 0，区间在 0 以下。[(a) 0.92 到 2.37；(b) −0.55 到 −3.59；(c) −3.73 到 −8.95。]

某条假设不成立时，报告它的数字，它所检验的事后解读随之写成"用标准对照未能重现"。H6 不成立时，公开表中 K4 的所有解读都标明依赖替代对照。acc_norm 和 acc_mutual_info 的结果为描述性结果。

## 8. 资源与工作顺序

- 一块符合第 3 节的 GPU，显存至少 16 GB（1B 模型在 bfloat16 下约占 2.4 GB）；存储放四个各 2.36 GB 的模型、数据集和逐题输出。
- 每个模型的工作量：PopQA 8,001 次贪心生成；MMLU 8,001 题，各 4 个选项；HellaSwag 8,001 题，各 4 个结尾；PIQA 8,001 题，各 2 个选项；四个 WinoGrande 任务各 16,002 题，各 2 个选项。合计每个模型约 384,000 次对数似然计算，其中约 176,000 次是 acc_mutual_info 需要的无条件计算（HellaSwag、PIQA 和四个 WinoGrande 任务都列了这个指标），另有 8,001 次生成；共四个模型。
- 顺序：构建环境并核对（锁定文件、任务配置、测试集和权重的哈希）；冻结并登记（第 10 节）；P 的八个任务及第 5 节的环境核对；S；C1；C2；冻结的分析脚本；报告。

## 9. 分析代码

分析脚本只读逐题输出和冻结的题目对应表，计算第 6、7 节的各项，写出一个结果文件。它在任何模型评测之前写好、用模拟的逐题输出测试过，并冻结（SHA-256）。

## 10. 评测之前

本设计、锁定文件和分析脚本在任何模型评测之前冻结（SHA-256）并登记。与它们的偏离在报告中逐条列出。

## 11. 范围

只评测 1B/100B 这一配置；K1 到 K3 和各次要对比仍沿用公开表的解读，没有逐题层面的不确定性。以填空测试时未插入题目的负变化来自评分规则还是题目本身，通过 acc_mutual_info 的结果做描述性考察。

## 12. 相对草案 v01 的改动

- 四个 1B/100B 模型都在同一环境中评测；H6 不再使用公开表的数值。
- 纳入每个 WinoGrande 题对的两名成员：题目集合、两种删除策略、H7。
- H3 增加直接的跨格式外溢差 Delta_format。
- H1 把方向和大小分开；H5 改为给出容许界的非劣效表述；H6 增加全部题目上的准确率和符号一致。
- 含绝对值的统计量用矩形区间；WinoGrande 按题对重抽样，模型、格式和策略之间共用抽样。
- 环境核对把所有行的级别格子合在一起计数。
- 每次调用一个任务，带清单和续跑；依赖版本写进锁定文件；任务配置中固定数据集修订版；删去任务配置提交的备选条款，因为该目录在 f9abf4b7 中存在。
- 评分指标的敏感性（acc_norm、acc_mutual_info），描述性。
- 冻结和登记提前到任何模型评测之前（v01：S 的任何输出产生之前）；写明多部分假设的判定规则；工作量计入 acc_mutual_info 的无条件计算。
