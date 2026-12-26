# 普遍性研究补登记修正 B：按位置比较的 50% 标记按 2.4 节取值，判定实施中的两处计算改用数组运算

状态：修正。修正的对象是第十二次补登（https://osf.io/y42m7 ）登记的修正 A 的实施脚本 `scripts/prevalence_engine_v01.py` 和 `scripts/prevalence_run_v01.py`（修正记录 `protocol/prevalence_rules_amendment_a_record_v01.json`）。修正于 2026-11-24 决定，在判定的第一次运行之中；修正记录 `protocol/prevalence_rules_amendment_b_record_v01.json`。

## 1. 修正什么

1. 按位置比较的 50% 标记。第 7 节第 5 条的核对在第一次运行中发现：来源 BOM_WEATHER 的一条评测序列（Moirai-2，A023 第 18536 行），按第 7 节算出的敏感性分析结果与冻结的 classify() 不同（兄弟标记），运行按设计停下。原因是实施在按位置比较的配对上直接比较数值，把数值不一致的副本标为“分歧”；而按 2.4 节，按位置比较的副本只有通过对齐核对才交出自身数据，通过时至少 99% 的位置一致，不可能分歧，不通过时自身数据不证实任何时间点，也不可能分歧，冻结的 identity() 对交给它的副本从不给出这个标记。清单不完整时，按第 7 节第 2 条找到一条按位置比较的“分歧”副本就停止查找，真正分歧的按时间点比较的副本因此没有找到。
2. 两处计算的速度。来源 M4_COMP（GIFT-Eval 和 Chronos Benchmark II 的 M4 数据，约 147,000 条评测序列；三个模型的语料副本各有 53,000 到 100,000 条，编号不可用）按修正 A 的脚本算不完：`members()`（第 7 节第 3 条）在清单不完整时对全部身份未定的副本逐个判断有没有入训记录；`_find_diverging()`（第 7 节第 2 条）在评测序列或副本的有效读数少于 128、任何配对都不可能分歧时，仍要把全部副本逐批算完。

## 2. 修正后的计算

1. `E.pair_states()`：按位置比较的配对，50% 标记一律为 0，不再比较数值，与冻结的 identity() 对按 2.4 节交给它的副本给出的结果相同；身份状态的计算不变。
2. `members()`：有入训记录的副本按模型先算成布尔数组（`classify_source()` 每个模型算一次，经 `classify_unit()` 传入）；选出的副本与修正 A 相同。
3. `_find_diverging()`：批次、批次的顺序和每个设定的标记都与修正 A 相同。一个批次里所有配对的 50% 标记都只能是 0 时（比较方式为 none 或按位置比较、评测序列没有有效读数，或者可能的共同读数，即与 `E.scan()` 相同的上界 cmax，少于 128），这一批的标记直接设为 0，不再调用 `E.pair_states()`。

## 3. 不变的部分

规则文本、冻结的判定函数、修正 A 的规则、记录的内容和格式、其他脚本都不变。第 1 项改正敏感性分析中按位置比较的配对；第 2、3 项只改变计算方式。

## 4. 核对

1. 测试只用虚构数据（`scripts/test_prevalence_amendment_b_v01.py`）。没有按位置比较时，`members()` 的 40 组随机输入、`_find_diverging()` 的 6 组序列、`classify_source()` 的 8 组与修正 A 的版本结果完全相同（修正 A 的版本原样保存在 `evidence/prevalence_v01/rules_v01/as_amended_a/`，测试直接调用）。有按位置比较时：重现了第一次运行中停下的情形，修正 A 的核对报错、修正 B 的核对通过；6 组主分析和敏感性分析的结果与把全部副本交给冻结的 classify() 的结果相同；按位置比较的配对从不得到 50% 标记。全部测试记录在 `evidence/prevalence_v01/rules_v01/TESTS_AMENDMENT_B_v01.log`。
2. 用修正 B 的脚本重算第一次运行已经算出的一部分记录，与修正 A 算出的记录逐条比较，全部相同，包括有按位置比较的 M4_COMP、M3_COMP 和 CIF2016；第一次运行停下的那条评测序列，修正 B 的核对通过（来源、条数和结果见 `evidence/prevalence_v01/rules_v01/RECOMPUTE_AMENDMENT_B_v01.json`）。重算只用于比较，不写入运行结果。

## 5. 文件与顺序

- 修改的脚本：`scripts/prevalence_engine_v01.py`、`scripts/prevalence_run_v01.py`；修改的测试：`scripts/test_prevalence_engine_v01.py`（按位置比较的测试改为对照按 2.4 节交给冻结函数的副本）；新增测试 `scripts/test_prevalence_amendment_b_v01.py`；`scripts/test_record_prevalence_rules_amendment_a_registration_v01.py` 改为使用修正 A 的版本。运行脚本只在规则、修正 A 和修正 B 的登记记录都存在且修正 B 的核对通过时才运行。
- 修正 B 在 OSF 登记生效、登记记录写好之后才装入项目。有按位置比较的配对的来源（M4_COMP、BOM_WEATHER、CIF2016、M3_COMP）用修正 A 算出的记录移出运行结果，保留备查，这些来源用修正 B 从头重算；其他来源用修正 A 算出的记录保留，没有算完的来源用修正 B 继续。每个来源换用时已有的记录条数写在进展记录里。

## 6. 顺序

修正 B 于 2026-11-24 决定，此时第一次运行已经开始；修正 A 算出的记录没有做过任何统计，类别和占比都没有汇总过，身份冲突清单也还没有生成。
