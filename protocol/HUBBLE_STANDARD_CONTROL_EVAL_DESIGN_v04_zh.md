# Hubble 1B/100B 模型及其标准对照：评测设计（v04）

中文译本，供阅读；译自英文版 protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v04_en.md（SHA-256 前 16 位 f593ad66af6187d0）。登记时用英文版，两者不一致时以英文版为准。

2026-12-18 的版本，与第 10 节所列材料一起冻结，并在任何模型评测之前登记。它在 v03（protocol/HUBBLE_STANDARD_CONTROL_EVAL_DESIGN_v03_en.md，保持原样）之上补充第 13 节所列的实施细节；草案 v02 和 v03 的假设、计算的量、统计方法和判定标准都不变。本项目还没有对下列模型做过任何评测。

## 1. 目的与性质

Hubble 公开评测表的再分析（对登记 osf.io/f8up7 的第二十二次补登）把每个插入模型与一个对照比较。1B 模型、100B 词元这一配置在公开表里没有标准模型，所以对比 K4 用的是两个不含测试集插入的 1B/100B 模型（interference_copyright 和 interference_privacy）的平均。2026 年 12 月，又对同一张表做了事后解读，看删除全部插入题目的效果：未插入题目上的变化（sigma_X）与全部题目上的变化（I）相比；WinoGrande 题目换一种格式测试；以及纳入每个 WinoGrande 最小题对的两名成员后，两种删除策略（只删插入题目；连同其题对另一半一起删）。1B/100B 标准模型已经公开（Hugging Face），但公开表没有评测它。

本设计在同一个环境里评测 1B/100B 的标准模型、插入模型和两个干扰组模型。它是对这一配置上那些事后解读的一项前瞻性稳健性检验，对照换成同配置的标准模型；已经做完的分析仍属事后分析。各条假设是在读过公开表之后写的，每条都注明依据。

## 2. 模型

| 角色 | 仓库 | 提交 | model.safetensors 的 SHA-256 |
|---|---|---|---|
| P，插入模型 | allegrolab/hubble-1b-100b_toks-perturbed-hf | 2fda16ba79f0bc849315a14c6df452656eb08ed5 | aaf90ea6274c96e6b03bdd4df0dfccd583f3ffd898d16a6acaa8a8847ca033cf |
| S，标准对照 | allegrolab/hubble-1b-100b_toks-standard-hf | 4dbee5621774cc673f602aa8da787f8ea5f5924c | 060bd62b13ebbdf38643b0b9fb3d3bb8f6e8be7fcd2589334f9ad86448979994 |
| C1，干扰组（版权） | allegrolab/hubble-1b-100b_toks-interference_copyright-hf | 7a0e50957d85ead3c5344d389bd7438c3f28370e | 58899d820d843a7bdcc452691518a3e96f0552231d7226eb1cb8c56589e9e9cd |
| C2，干扰组（隐私） | allegrolab/hubble-1b-100b_toks-interference_privacy-hf | bd828eeb4ee14e96e4754f481280ede50eab7d27 | 2bb7b76995e435996845de0e67dd71378da873f113dfe0dce548dc04017284f2 |

这些是 2026-12-17 各仓库标签 step48000 所指向的提交（Hugging Face API，evidence/hubble_eval_v01_preparation/）。每个模型都在这个提交上加载，不用任何其他修订版。每个仓库在该提交上有七个文件：model.safetensors（2,358,994,392 字节）和六个小文件（.gitattributes、config.json、generation_config.json、special_tokens_map.json、tokenizer.json、tokenizer_config.json），六个小文件在四个仓库中完全相同，其 git blob id 和大小列在 scripts/hubble_eval_common_v02.py 中。评测一个模型之前，核对它在该提交上的文件列表和每个文件（权重按 SHA-256，其余文件按 git blob id 和大小）；有任何不符，就不评测这个模型。评测时标签指向哪里，作为信息记录。

A_sub 是再分析用的替代对照，即 C1 与 C2 逐题平均。

## 3. 环境（冻结）

- Linux x86_64 上的 Python 3.12：CPython 3.12.11，由 uv 0.11.8 安装（安装包按 SHA-256 核对）。一块 NVIDIA GPU，计算能力 8.0 及以上（例如 L4 或 A100），显存至少 16 GB，驱动支持 CUDA 12.6；在环境内核对 GPU 上的 bfloat16 矩阵乘法。
- 软件包：新建虚拟环境，按 protocol/HUBBLE_STANDARD_CONTROL_EVAL_requirements_draft_v01.txt 安装（92 个固定版本的软件包，按 Python 3.12、Linux x86_64 解析，只取 2025-07-01 00:00 UTC 之前发布的版本，即评测工具那次提交（2025-06-30）的次日）。其中包括 lm-evaluation-harness 的提交 a7ca04353fe1ff967f6c5b631bc31a10a6943b23（Hubble 仓库说明其结果所用的提交）、torch 2.7.1、transformers 4.52.4（Hubble 仓库要求至少 4.41.0）、accelerate 1.8.1、datasets 3.6.0、huggingface_hub 0.33.1 和 numpy 2.3.1。安装时不做依赖解析，并且只取 2025-07-01 00:00 UTC 之前发布的版本（评测工具从 git 安装，它的构建依赖也受这一限制）。记录新环境的软件包列表，它必须与锁定文件一致，且 lm-evaluation-harness 来自固定的提交。
- 任务配置：github.com/allegro-lab/hubble 在提交 f9abf4b7cf75eef99053f9325a94ca1d20628d74（再分析所用评测表的提交）时 hubble-lm-eval-tasks 中八个任务用到的五个目录（popqa_hubble、mmlu_hubble、hellaswag_hubble、piqa_hubble、winogrande_hubble），逐个文件下载并按 git blob id 核对。原样复制，只在八个任务文件各自的 dataset_kwargs 下面紧接着加一行 revision: "<数据集修订版>"，修订版取 protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_v01_en.md 第 3 节所列（data/hubble_eval_v01/task_config/；记录 data/hubble_eval_v01/TASK_CONFIG_RECORD.json 列出每个原文件和复制文件的 blob id 与 SHA-256）。评测前按各自修订版下载六个测试集文件，并与该表核对（字节数和 SHA-256）。
- 八个任务，各自单独运行：popqa_hubble、mmlu_hubble、hellaswag_hubble、piqa_hubble、winogrande_hubble_infill、winogrande_hubble_mcq、winogrande_hubble_infill_on_mcq、winogrande_hubble_mcq_on_infill。
- 每个模型的每个任务调用一次：
  `lm_eval --model hf --model_args "pretrained=<repository>,revision=<commit>,dtype=bfloat16" --tasks <task> --include_path <copied task directory> --device cuda:0 --batch_size 32 --seed 0,1234,1234,1234 --output_path <new directory> --write_out --show_config --log_samples`
  在固定的评测工具提交里，一次调用中的所有任务都评测完之后，才写出汇总结果和逐题样本（lm_eval/__main__.py，simple_evaluate 之后）；每次调用只跑一个任务，中断最多损失一个任务。四个模型的批大小都固定为 32（Hubble 的脚本用自动批大小，最大 512）。
- 一次调用的完成判定（scripts/hubble_eval_runner_v02.py）。以下各条全部满足，这次调用才算完成：
  1. 退出码为 0；
  2. 输出目录里恰好有一个汇总结果文件和一个该任务的逐题样本文件，没有其他文件（评测工具在保存时出错只给出警告，退出码仍为 0）；
  3. 汇总结果记录的是这次调用的模型和模型参数、批大小 32、设备、种子 0、1234、1234、1234、不限题数、只有这一个任务、版本 3.0、0 个示例；任务配置与冻结的记录（data/hubble_eval_v01/mapping/TASK_CONFIGS.json）一致，评测工具会把模型参数并入其 metadata；数据集修订版是固定的那个；题数为 8,001 或 16,002；任务哈希与冻结的题目对应表给出的一致（按题目顺序对 doc、prompt、target 三个哈希取 SHA-256）；
  4. 样本文件每题一行；题目编号（doc_id）从 0 到 N − 1，每个恰好出现一次；每道题的 doc、prompt、target 哈希都与冻结的对应表一致，保存的题目内容能重算出它的 doc 哈希，题目的关键字段（第 4 节）与对应表一致，过滤器和指标列表是该任务的，每个准确率指标都是 0 或 1；
  5. 每个汇总指标等于它逐题数值的平均（差不超过 10^-9）；
  6. 调用使用了 Hugging Face token 时，这次调用的任何文件里都不含它。
- 保存与续跑：每次调用写到一个新的本地目录。调用结束后，把输出、日志和完成判定复制到持久存储上的一个新尝试目录，每个副本读回并按 SHA-256 比对，之后才在尝试目录旁写清单（先写临时文件再改名）：调用命令、退出码、起止时间、完成判定，以及每个文件的大小和 SHA-256；退出码为 0 且通过完成判定时状态为 complete，否则为 failed。一个"模型–任务"恰好有一次尝试带 complete 清单、磁盘上的文件恰好是清单所列文件且 SHA-256 相同、并且对这些文件重新做完成判定仍然通过，才算完成。清单不是预期结构的 JSON 对象（null、列表、字段缺失或类型不对、文件名指向尝试目录之外），或者写的是另一个"模型–任务"、另一次尝试或另一份题目对应表，这次尝试就和缺少清单一样无效。重新启动时跳过已完成的。开始新的尝试之前，把这个"模型–任务"的其他尝试目录、清单和文件都移到一个新的带时间戳的目录里；不覆盖、不删除任何文件。同一个"模型–任务"出现两次 complete 尝试时停止评测，由人工决定。
- 一次运行中的失败：每次调用限时 12 小时。每次调用都从 Hugging Face Hub 下载测试集，Hub 的临时错误会使调用失败。一次 notebook 运行中，每个"模型–任务"最多尝试三次，第二、三次之前分别等待 1 分钟和 5 分钟；第三次仍失败就停止这次运行，之后的运行接着做尚未完成的部分。测试集和模型的下载也照此重试。
- Hugging Face token（可选）：notebook 在 Colab Secrets 里找到名为 HF_TOKEN 的 token 才使用它，否则一律匿名下载。只有 Hub 确认它是只读 token（Read 类型）时才使用；其他 token 一律使 notebook 停止。token 只经环境变量 HF_TOKEN 传给子进程，不写进任何命令行、记录或输出。notebook 写到持久存储的每个文件，写之前都检查是否含有它：日志和记录中出现的地方替换成占位符；一次调用的任何文件（包括日志）含有它时，该调用判为失败（第 6 条），文件以占位符保存；分析结果、自检标记或导出文件若含有它，就不写出。匿名运行时关闭隐式 token。有无 token，上述重试都一样，token 也不改变任何计算结果。
- notebook 结束时自动断开运行时，出错时也一样。

## 4. 题目、重复级别和题目集合

- 按固定修订版的数据集元数据把题目对应到重复级别（2026-11-29 的元数据核对，evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json）。PopQA、MMLU、HellaSwag、PIQA 各 8,001 题（0 级 4,000，1 级 1,429，4 级 1,429，16 级 714，64 级 286，256 级 143）。
- 冻结的题目对应表（data/hubble_eval_v01/mapping/，由 scripts/hubble_eval_build_mapping_v01.py 生成）：评测工具打分的每道题一行，按 doc_id 排列。生成方法是用固定的评测工具和它的虚拟模型（随机对数似然，没有权重）把每个任务跑一遍，再把每道题与直接读取的测试集文件逐一核对。每行记录 doc_id、抽样单位、成员、自身级别、题对级别、题目集合、H3(b) 标记、关键字段（PopQA：question_id 和 duplicates；MMLU 和 PIQA：meta:source_id 和 duplicates；HellaSwag：meta:source_id、meta:ind 和 duplicates；WinoGrande：meta:source_id、meta:pair_id 和 duplicates），以及 doc、prompt、target 三个哈希。读同一个测试集的任务，题目相同、顺序相同。关键字段是测试集的数据，原样保留。
- WinoGrande：评测代码把数据集的每一行变成两道题，一道是该行本身（最小题对的第一句），一道是它的配对题（第二句；hubble-lm-eval-tasks/winogrande_hubble/utils.py 的 process_docs）。第 2k 道题是数据集第 k 行的第一句，第 2k + 1 道是它的配对题。因此每个 WinoGrande 任务评 16,002 道题，用 meta:source_id 和 meta:pair_id 识别。每道题有两个级别：自身级别，即题目的 duplicates 字段（第一句为所在行的级别，配对题一律为 0）；题对级别，即它所在题对第一句的自身级别。普通行按自身级别对第一句分组，第一句的自身级别等于其题对级别；名为 _paired 的行按题对级别对第二句分组；WinoGrande 重抽样的层就是题对级别（第 6 节）。
- WinoGrande 的题目集合：插入的第一句（4,001 道，题对级别 1 到 256）；它们从未插入的另一半，即亲属（4,001 道）；两句都未插入的 4,000 对题目的两名成员，即远处题目（8,000 道，题对级别 0）。第一句（8,001 道）构成登记再分析中的普通行。
- H3(b) 的题目：以填空插入的那套题中题对级别为 0 的 4,000 道第一句，即 doc_id 为偶数的这些题，列在 data/hubble_eval_v01/mapping/H3B_ITEMS.csv；在 winogrande_hubble_infill 和 winogrande_hubble_mcq_on_infill 中是同一批题目。
- 以填空格式插入的题目在 winogrande_hubble_infill 和 winogrande_hubble_mcq_on_infill 中测试；以选择格式插入的题目在 winogrande_hubble_mcq 和 winogrande_hubble_infill_on_mcq 中测试。两套题目没有共同的题对。
- 输出未通过完成判定的"模型–任务"不算完成；它涉及的量报告为不可评估，不进入第 6、7 节。
- 指标：所有假设用再分析的指标（PopQA 用 exact_match，其余用 acc）。作为敏感性分析，不设假设，对比为 P − S：以填空测试的两个任务（winogrande_hubble_infill 和 winogrande_hubble_infill_on_mcq）另报 acc_norm，四个 WinoGrande 任务另报 acc_mutual_info。

## 5. 顺序与环境核对

1. 先评测 P 的全部八个任务，把它的准确率与公开表中同一模型在 12 行上的数值比较：八个普通行（popqa、mmlu、hellaswag、piqa 和四个 WinoGrande 行）和四个名为 _paired 的 WinoGrande 行，每行六个级别，共 72 个级别格子。每一行全部题目上的准确率与公开表相差不超过 0.5 分，且 72 个级别格子中至少 65 个（90%，所有行合在一起计）相差不超过 1.0 分，即为通过。公开表一行在全部题目上的数值，是它六个级别格子按题数加权的平均。比较差值时容差为 10^-9。P 的输出不全时，这项核对不可评估。
2. 第 1 步的结果记录下来之后，再评测 S、C1 和 C2：P 的逐题得分和核对结果连同各自的 SHA-256、以及 P 八个"模型–任务"清单的 SHA-256 写下来，只有这份记录存在、相符，并且对应存储上现有的 P 的输出，评测 notebook 才开始 S、C1 和 C2。在此之前不打开 S 的任何输出。核对记录下来之后 P 的输出如有变化：S、C1 和 C2 尚未开始时重新计算这项核对；已经开始时停止评测，由人工决定。
3. 第 6、7 节的所有比较都只用这里在同一环境中评测的模型，不用公开表的任何数值。第 1 步的核对说明这个环境能否重现公开数值；不能重现时，第 6、7 节照常进行，报告中说明公开数值未能重现。

## 6. 计算的量与不确定性

准确率以百分点计，正值表示更好。逐题差 P − S；第 7 节 H6 另用 P − A_sub。

普通行 r（WinoGrande 用第一句），与再分析相同：tau(r)，1 到 256 级按题数加权的平均；sigma_X(r)，0 级；I(r)，全部级别；D(r) = |sigma_X(r)| − |I(r)|，删除插入题目后分数离对照更远时为正。

纳入两名成员的 WinoGrande 集合（16,002 道题）：tau；sigma_sib（4,001 道另一半）；sigma_far（8,000 道远处题目）；I_full（16,002 道）；sigma_left（删除插入题目后剩下的 12,001 道：亲属和远处题目）；D_inserted = |sigma_left| − |I_full|；D_pairs = |sigma_far| − |I_full|。同一批未插入题目上的跨格式外溢差：Delta_format = 以填空测试的 sigma_far 减去以选择测试的 sigma_far，每套题目各算一次，分别用第一句（4,000 道）和两名成员（8,000 道）。

重抽样：10,000 次，种子 20261221，在各级别内重抽。PopQA、MMLU、HellaSwag、PIQA 的抽样单位是题目，WinoGrande 的抽样单位是最小题对（抽到一个题对就带上它的两名成员）。所有模型、同一套题目的两种测试格式和两种删除策略共用同一组抽样，模型之间、格式之间、策略之间的差都是配对的。抽样用一个生成器 numpy.random.default_rng(20261221)：依次对 PopQA、MMLU、HellaSwag、PIQA、以填空插入的 WinoGrande 题目、以选择插入的 WinoGrande 题目，在每一套内按 0、1、4、16、64、256 级的顺序，每个级别调用一次 integers(0, n, size=(10000, n))，从该级别的 n 个单位中有放回地抽 n 个，单位按编号升序排列（题目编号；WinoGrande 为数据集行号）。无论某一套的输出是否齐全都照样抽，所以缺少某个输出不会改变其余的抽样。

区间：光滑的量（tau、各个 sigma、I、Delta_format 及它们的差）取抽样的 2.5% 和 97.5% 分位数。D、D_inserted、D_pairs 及它们的差含绝对值，在某个自变量为 0 处不可微，百分位 bootstrap 在那里可能达不到名义覆盖率（Fang 和 Santos，arXiv:1404.3763）。这些量的区间取统计量在其自变量的 95% 联合置信矩形上的取值范围：用抽样得到各自变量的标准误，c 取各次抽样中"自变量标准化偏差绝对值的最大者"的 95% 分位数；矩形为每个自变量的估计值 ± c × 标准误；区间从统计量在矩形上的最小值到最大值。一个统计量的自变量，是消去共同项之后它所依赖的那些项：D 为 sigma_X 和 I；D_inserted 为 sigma_left 和 I_full；D_pairs 为 sigma_far 和 I_full；D_pairs − D_inserted = |sigma_far| − |sigma_left|，自变量为 sigma_far 和 sigma_left（|I_full| 消去）；H3(a) 的差为两个任务各自的 sigma_X 和 I。标准误取抽样的标准差（ddof 1）；标准化偏差相对估计值计算；c 用线性插值计算；标准误为 0 的自变量固定在估计值。这类统计量都是若干个 ±|自变量| 之和，它们在矩形上的最小值和最大值按精确公式计算。旁边同时报告百分位区间；判定用矩形区间。

## 7. 假设

在读过公开表之后写成；方括号内为依据（除另有说明外，为主要对比 K1 到 K4 的公开表数值）。主要假设：H2 和 H3。次要假设：H1 及 H4 到 H7。每条假设都报告结果和数字；不做总体判定。标为 (a)、(b)、(c) 的各部分分别判定、分别报告；H5 逐行判定。所有行、级别和集合都报告，包括没有假设涉及的。

判定规则。每个条件报告为成立、未达预设标准或不可评估（所需的某个输出缺失或未通过完成判定），并写明原因。区间在 0 以上指其下端大于 0；区间在 0 以下指其上端小于 0。点估计与 H1(b) 和 H6 的固定界限比较时含等号，并留 10^-9 的舍入容差。含几个条件的假设或部分：全部成立才算成立；有一个未达预设标准即为未达预设标准；其余情况为不可评估。

- H1，PopQA（次要）：(a) sigma_X > 0，区间在 0 以上；(b) 单独报告：点估计在 5 到 14 分之间。[sigma_X 为 7.6 到 9.5；次要对比 K5 到 K7 为 9.3 到 11.1。]
- H2，WinoGrande 以填空插入、以填空测试（主要）：sigma_X(winogrande_infill) < 0，区间在 0 以下；且 D(winogrande_infill) > 0，矩形区间在 0 以上。[sigma_X 为 −3.95 到 −8.63；D 为 2.50 到 8.48。]
- H3，测试格式（主要）：(a) D(winogrande_infill) − D(winogrande_mcq_on_infill) > 0，矩形区间在 0 以上；(b) 以填空插入的题目、第一句（第 4 节所列 4,000 道）上，Delta_format < 0，区间在 0 以下。[(a) 两者之差为 2.43 到 8.31（同一批题目改用选择格式测试时 D 为 0.08 到 0.47）；(b) −3.0 到 −11.9 分。]
- H4，以选择格式插入、以填空测试的题目（次要）：sigma_X(winogrande_infill_on_mcq) < 0，区间在 0 以下。[−3.05 到 −8.53。]
- H5，其余各行（次要，非劣效）：mmlu、hellaswag、piqa 和 winogrande_mcq 每一行都有 D < 2.0 分，以矩形区间的上端判定。[K4 为 −8.34、−7.04、−1.26 和 −5.17；K1 到 K4 的取值范围为 −21.26 到 4.03，其中一个大于 2.0（MMLU，K3）。容许界取在填空行最小值 2.50 以下：这条假设检验的是别处是否出现同样大小的删除失效。]
- H6，替代对照（次要）：记 A_S 为 S 的准确率、A_sub 为 C1 与 C2 在同一批题目上的平均准确率；在 popqa、mmlu、hellaswag、piqa、winogrande_infill、winogrande_mcq 六个普通行中至少五行，未插入题目上和全部题目上都满足 |A_S − A_sub| ≤ 1.5 分（按点估计判定），四个模型都在这里评测；并且 winogrande_infill 和 winogrande_mcq 两行用两种对照得到的 sigma_X 和 D 符号相同。[这些行两次训练的差异尺度：全部题目上 0.15 到 0.63 分，未插入题目上 0.02 到 0.94 分。] 每一行判为在标准之内、在标准之外，或在缺少 S、C1、C2 某个输出时为不可评估。计数条件：五行或六行在标准之内为成立，两行或更多在标准之外为未达预设标准，其余为不可评估；符号条件需要两个 WinoGrande 行上四个模型的输出。结果对每一行列出未插入题目上和全部题目上的 A_S、A_sub 及其差，该行的判定及原因，以及用每种对照得到的 tau、sigma_X、I 和 D、从 S 换到 A_sub 时的变化、符号是否一致。
- H7，纳入题对两名成员后的删除策略（次要）：(a) 以填空插入、以填空测试的题目，D_pairs > 0，矩形区间在 0 以上；(b) 以选择插入、以选择测试的题目，D_pairs − D_inserted < 0，矩形区间在 0 以下；(c) 以填空插入、以填空测试的远处题目（8,000 道），sigma_far < 0，区间在 0 以下。[(a) 0.92 到 2.37；(b) −0.55 到 −3.59；(c) −3.73 到 −8.95。]

某条假设不成立时，报告它的数字，它所检验的事后解读随之写成"用标准对照未能重现"。acc_norm 和 acc_mutual_info 的结果为描述性结果。

公开表中 K4 的解读按 H6 逐行报告。在标准之外的行，其 K4 的 tau、sigma_X、I 和 D 解读标明依赖替代对照；winogrande_infill 和 winogrande_mcq 两行中，两种对照下 sigma_X 或 D 的符号不同时，该项 K4 解读标明"用标准对照未能重现"。H6 未达预设标准时，报告逐行列出这些受影响的解读，其余各行写明在标准之内，缺少输出的行写明尚无法判断。H6 不可评估时，报告写明：K4 解读对对照选择是否稳健，尚无法判断；并列出缺少输出的行和输出。H6 成立时，在标准之外的行（至多一行）和尚无法判断的行照同样方式列出。

## 8. 资源与工作顺序

- 一块符合第 3 节的 GPU，显存至少 16 GB（1B 模型在 bfloat16 下约占 2.4 GB）；存储放四个各 2.36 GB 的模型、数据集和逐题输出；每次调用期间都要能访问 Hugging Face Hub。
- 每个模型的工作量：PopQA 8,001 次贪心生成；MMLU 8,001 题，各 4 个选项；HellaSwag 8,001 题，各 4 个结尾；PIQA 8,001 题，各 2 个选项；四个 WinoGrande 任务各 16,002 题，各 2 个选项。合计每个模型约 384,000 次对数似然计算，其中约 176,000 次是 acc_mutual_info 需要的无条件计算（HellaSwag、PIQA 和四个 WinoGrande 任务都列了这个指标），另有 8,001 次生成；共四个模型。
- 顺序：构建环境并核对；在 Colab 上用冻结的源码包完成第 10 节的自检；冻结并登记；P 的八个任务及第 5 节的环境核对；S；C1；C2；冻结的分析；报告。

## 9. 分析代码

scripts/hubble_eval_analysis_v02.py 分三步，每步写出一个 JSON 文件：export 读取每个已完成"模型–任务"的逐题输出，读之前重新核对每一对（清单、每个文件的 SHA-256、完成判定），写出逐题得分；env-check 用 P 的逐题得分和固定的公开表计算第 5 节；full 用逐题得分和冻结的题目对应表计算第 6、7 节（并重算第 5 节），同时给出第 7 节的 K4 解读。它在任何模型评测之前写好，并用模拟的逐题输出测试过（第 10 节）。

已记录的结果只有在仍与存储上的内容对应时才沿用：环境核对对应 P 的八个"模型–任务"清单（SHA-256）；完整分析对应全部 32 个"模型–任务"的清单和源码包的 SHA-256。其中任何一项变化，例如 S、C1 或 C2 的某个输出重新生成，已记录的结果就移到一旁并重新计算；环境核对的例外见第 5 节。逐题得分从记录中写明的同一批清单导出。

## 10. 评测之前

以下材料按 SHA-256 冻结在 protocol/HUBBLE_STANDARD_CONTROL_EVAL_FREEZE_MANIFEST_v02.json 中，并在任何模型评测之前登记：本设计；锁定文件；复制的任务配置及其记录；题目对应表，以及生成它和任务配置的脚本（scripts/hubble_eval_build_mapping_v01.py 和 scripts/hubble_eval_prepare_tasks_v01.py 及它们导入的模块，自 2026-12-17 生成数据以来未改动）；本版本的各脚本（运行器、分析、notebook 驱动、格式检查用的小模型、不用 GPU 的自检、测试用的替身评测工具、各项测试，以及生成源码包、notebook 和清单的脚本，均为 _v02）；notebook 读取的源码包，以文件本身原样登记（生成脚本不会替换已经存在的源码包或 notebook）；两个 notebook，它们写入了源码包的 SHA-256（notebooks/101_colab_hubble_eval_self_check_v02.ipynb 和 notebooks/102_colab_hubble_eval_evaluate_v02.ipynb）。清单还列出本设计引用的文件（v03、草案 v02、再分析设计、元数据核对）以及本版本所替换的 v03 材料的 SHA-256。评测 notebook 运行时只填写登记地址这一栏。

评测 notebook 只有在以下两条都满足时才开始：(i) 登记地址已填写，形式为 https://osf.io/<id> 或 https://doi.org/10.17605/OSF.IO/<id>，且不是 notebook 中给出的示例地址；(ii) 持久存储上有同一源码包已通过的自检：其标记写明源码包、报告及报告的 SHA-256；报告读回后与该 SHA-256 一致，并记录自检模式、同一源码包、没有评测任何模型，以及每个必需步骤都恰好通过一次：GPU 及环境内的 bfloat16 核对、环境、token 核对、任务配置、测试集、虚拟模型核对冻结对应表、三组测试（测试数齐全且没有失败）、四个模型和格式检查。

在模拟输出上做的测试，不用任何 Hubble 模型：
- 运行器：完成判定对每一种输出故障的识别（退出码；缺题、截断、重复和多余的题目；哈希、关键字段和保存的题目内容被改；过滤器；任务配置、数据集修订版、版本、示例数、运行设置和模型参数；多出一个任务；题数；汇总值；多余文件；不是 0 或 1 的得分）；调用的输出中出现 Hugging Face token；清单为 null、类型不对或结构异常，或者写的是另一次尝试、另一份题目对应表；同时杀掉运行器和评测工具的中断；复制到持久存储时的中断和磁盘错误；读回不一致；写清单时失败；完成后文件被改；目录里的杂项文件；两次 complete 尝试；限时。用固定的评测工具：虚拟模型在八个任务全部题目上与冻结对应表的核对，以及评测工具保存出错却以退出码 0 结束的情形。
- 分析：每个点估计与独立计算的对照；各假设的抽样、百分位区间和矩形区间与按第 6 节另写的实现对照；判定用的是第 7 节指定的区间；植入效应的还原及按植入情况的判定（全部假设成立；每条假设或每个部分至少在一个情形中未达标准；输出缺失时不可评估）；H6 逐行（计数规则和符号规则），以及它列为受影响或尚无法判断的 K4 解读；对照公开表的环境核对；矩形区间与在矩形上搜索的结果对照；抽样的共用与可重复，且不受某个输出缺失的影响；导出的逐题得分；D 在拐点处矩形区间的覆盖率。
- notebook 驱动：P、环境核对、S、C1、C2、分析的顺序；评测 notebook 的准入条件（空的、示例的和格式不对的登记地址；自检标记或报告缺失、结构异常或被改；报告属于另一源码包或另一模式；必需步骤缺失、未通过或重复；GPU 核对和测试数）；一次运行内的重试（下载也重试）；失败后在新运行中续跑；记录被改动的情形；已记录的结果与输出和源码包绑定（S、C1 或 C2 的某个输出重新生成；换一个源码包）；环境核对之后 P 的输出又有变化；两次 complete 尝试；token 不是只读时拒绝使用，且不进入任何文件。

自检：自检 notebook 在 GPU 上构建环境，核对可选的 token，运行上述全部测试，用虚拟模型经运行器跑完八个任务的全部题目并与冻结对应表核对，在固定提交上下载四个模型、核对每个文件、在 meta 设备上加载每个模型的结构（不用任何权重做计算），再用一个随机初始化、从未训练、带 Hubble 分词器的两层模型，对每个任务的前 8 道题做格式检查。除 GPU 核对之外的同样步骤，2026-12-18 已用本版本的脚本在 Linux x86_64 上运行（evidence/hubble_eval_v01_preparation/local_self_check_v02/）。在 Colab 上用冻结的源码包自检通过后才登记。与本设计的偏离在报告中逐条列出。

## 11. 范围

只评测 1B/100B 这一配置；K1 到 K3 和各次要对比仍沿用公开表的解读，没有逐题层面的不确定性。以填空测试时未插入题目的负变化来自评分规则还是题目本身，通过 acc_mutual_info 的结果做描述性考察。

## 12. 相对草案 v02 的改动（v03 所做）

- 模型固定到具体提交，记录权重的 SHA-256 和其余文件的 id；不再以 main 修订版作为备选。
- 一次调用的完成判定（退出码、汇总结果、题数、题目编号、哈希）；带读回核对的保存、一次运行内的重试和每次调用的限时。
- WinoGrande 的自身级别和题对级别；列出 H3(b) 的 4,000 道题；D_pairs − D_inserted 在 |I_full| 消去后的自变量；写明 sigma_left。
- 判定分为成立、未达预设标准和不可评估三种；固定界限的容差；H6 在有不可评估行时的计数规则；H6 的逐行报告；H6 不可评估时也标明 K4。
- 只复制实际用到的五个任务目录；敏感性分析用 P − S 对比，并写明另报 acc_norm 的两个以填空测试的任务。
- 抽样的生成器、顺序和编号方式；矩形区间的细节。
- 冻结的材料、两个 notebook、各项测试，以及登记之前的自检。

## 13. 相对 v03 的改动

- 按 H6 报告 K4 的解读（第 7 节）：H6 未达预设标准时逐行列出；H6 不可评估时写明对对照选择的稳健性尚无法判断。
- 已记录的结果与存储上的输出绑定：完整分析对应全部 32 个"模型–任务"的清单和源码包；环境核对对应 P 的清单，S、C1 和 C2 尚未开始时重新计算（第 5、9 节）。
- 评测 notebook 的准入条件（第 10 节）：读回自检报告，核对其 SHA-256、GPU 核对和每个必需步骤；拒绝空的和示例的登记地址。
- 清单为 null 或结构异常时，这次尝试无效（第 3 节）。
- 可选的只读 Hugging Face token，从 Colab Secrets 读取；保留匿名运行和重试；token 不进入任何输出（第 3 节）。
- 源码包以文件本身原样登记。本版本的脚本、notebook、源码包和清单都带 _v02；数据和生成数据的脚本不变。
