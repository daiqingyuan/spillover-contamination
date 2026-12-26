"""Builds design text v07 of the from-scratch pretraining control from v06 (pinned by SHA-256) by replacements that each match once.

Numbers of the third rehearsal, of the CPU rehearsal and of the bootstrap simulation are read from their evidence files; the
test counts are given on the command line (one number per test file, in the order of the table of section 6).
Usage: python3 protocol/build_pretrain_scratch_design_text_v07.py DATE N_REFERENCE N_CORPUS N_DATA N_JOB N_RUNNER N_BUILDER N_VERIFIER N_ANALYSIS N_FREEZE [--preview OUT]
--preview writes to OUT and uses placeholders when the third rehearsal has not been verified yet.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_v01 as S
import run_pretrain_scratch_v01 as R

SRC, DST = ROOT / 'protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v06.md', ROOT / 'protocol/PRETRAIN_SCRATCH_DESIGN_DRAFT_v07.md'
SRC_SHA = '3e7109196f6b0a281070a411138f4ee5e54a3cbbdeef4b1ca826db96e8bdd817'
EV = ROOT / 'evidence/pretrain_scratch_v01'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def third_rehearsal(preview):
    path = EV / 'sessions/rehearsal3_verification.json'
    if not path.exists():
        assert preview, 'The third rehearsal has not been verified'
        return None
    v = read(path)
    assert v['status'] == 'passed_session_export_verification' and v['evidence'] is False and v['gpu'] == 'NVIDIA A100-SXM4-40GB', 'Unexpected record of the third rehearsal'
    run, out = ROOT / v['run_copy'], {}
    for w in D.PILOT_WORLDS:
        job = f'{w}_C_r10'
        r = read(run / 'out/jobs' / job / 'result.json')
        pack = D.load_pack(R.PACK, w)
        model = D.unit_losses(np.load(run / 'out/jobs' / job / 'forecasts.npy'), pack)
        naive = D.unit_losses(np.stack([S.seasonal_naive(pack['contexts'][t]) for t in range(3)]), pack)
        assert r['record']['steps'] == 72000 and r['status'] == 'passed'
        out[w] = dict(seconds=r['training_seconds'] / 72, loss=r['record']['mean_loss_last_tenth'], first=r['record']['first_loss'], model=model.mean(axis=1), naive=naive.mean(axis=1),
                      better=int((model[0] < naive[0]).sum()))
    return out


def main(argv):
    preview = None
    if '--preview' in argv:
        preview = Path(argv[argv.index('--preview') + 1]); argv = argv[:argv.index('--preview')]
    date, counts = argv[0], [int(x) for x in argv[1:10]]
    assert len(counts) == 9
    assert hashlib.sha256(SRC.read_bytes()).hexdigest() == SRC_SHA and (preview or not DST.exists())
    t = SRC.read_text(encoding='utf-8')
    cpu, boot, r3 = read(EV / 'rehearsal_cpu_v02/RESULT.json'), read(EV / 'BOOTSTRAP_PROPERTIES_v01.json'), third_rehearsal(preview)
    pr, nd = cpu['pilot_rule'], boot['distributions']['normal']
    pct = lambda x: f'{100 * x:.1f}%'
    f3 = lambda x: f'{x:.3f}'

    def once(old, new):
        nonlocal t
        assert t.count(old) == 1, (t.count(old), old[:60])
        t = t.replace(old, new)

    def line(prefix, new):
        nonlocal t
        hits = [x for x in t.split('\n') if x.startswith(prefix)]
        assert len(hits) == 1, (prefix, len(hits))
        t = t.replace(hits[0], new)

    if r3:
        a, b = r3['world_01'], r3['world_02']
        third = (f"- 第三次（119 号 Notebook）：world_01 和 world_02 的对照臂按正式的 72,000 步并排训练。两个作业都完成，没有出现非有限值；每 1,000 步用 {a['seconds']:.1f} 和 {b['seconds']:.1f} 秒；"
                 f"训练损失从 {a['first']:.1f}、{b['first']:.1f} 降到最后十分之一步的均值 {a['loss']:.2f}、{b['loss']:.2f}。每步的批次摘要和损失已回存 Drive。\n")
        third_read = (f"第三次预演里 72,000 步的对照模型在两个试点世界 64 个评价单元上的平均缩放 MAE——world_01：pre {f3(a['model'][0])}、post_near {f3(a['model'][1])}、post_far {f3(a['model'][2])}"
                      f"（季节朴素 {f3(a['naive'][0])}、{f3(a['naive'][1])}、{f3(a['naive'][2])}；pre 期 {a['better']} 个单元比季节朴素好）；world_02：pre {f3(b['model'][0])}、post_near {f3(b['model'][1])}、"
                      f"post_far {f3(b['model'][2])}（季节朴素 {f3(b['naive'][0])}、{f3(b['naive'][1])}、{f3(b['naive'][2])}；pre 期 {b['better']} 个单元比季节朴素好）。")
    else:
        third, third_read = '- 第三次（119 号 Notebook）：【预览：尚未核验】\n', '【预览：第三次预演读过的数】'

    once('设计草案 v06（2026-11-21，未冻结，供冻结前审定）', f'设计草案 v07（{date}，未冻结，供冻结前审定）')
    once('本版（v06）加入两次 Colab 工程预演的结果和“同一轮作业并排运行”，其余沿用 v04。',
         'v06 加入两次 Colab 工程预演的结果和“同一轮作业并排运行”；本版（v07）按冻结前的三份独立复核修改，并加入第三次预演的结果和据此改写的能力条件（第 0 节第 12–21 条），其余沿用 v04。')
    once('到本版为止，没有训练过任何处理臂（Q、C′）；Colab 上的两次工程预演只训练对照臂，不算证据。v04、v05 保留。',
         '到本版为止，按本方案规定的结构、步数和曝光次数进行的试点和确认性训练都没有开始；冻结前做过的工程预演、其中处理臂出现过的场合和读过的数，在第 6 节逐项列出。v04、v05、v06 保留。')
    once('## 0. 相对 v04 的改动（第 1–8 条为 v05，第 9–11 条为 v06）', '## 0. 相对 v04 的改动（第 1–8 条为 v05，第 9–11 条为 v06，第 12–21 条为 v07）')
    once('11. **两次 Colab 工程预演的结果和冻结前读过的数**（第 6 节）。\n',
         '11. **两次 Colab 工程预演的结果和冻结前读过的数**（第 6 节）。\n'
         '12. **冻结前的状态如实写全**（第 6 节）：处理臂在工程预演和训练自检里出现过的场合、读过的数。v06 写的“没有训练过处理臂”不准确。\n'
         '13. **R2 以 R1 成立为前提**，并写定结论的写法（第 5 节）。\n'
         '14. **步数写定为 72,000，取消测速会话**（第 4 节第 1 条）；上面第 5、6 条里关于测速会话和步数下限的写法随之作废。\n'
         '15. **试点规则加一条“方向一致”**，并写明区间的含义（第 4 节第 3 条）；试点的包一档一档生成（第 4 节第 2 条）。\n'
         '16. **失败与重跑**（第 7 节，新增）。\n'
         '17. **冻结的约束落到每个脚本**（第 8 节）：打包、核验、分析都核对冻结记录；正式的包要有登记记录才能生成；分析读入预测前核对 SHA-256。\n'
         '18. **每步的批次摘要和损失回存 Drive**；同一轮里有作业失败时停止其余作业（第 3 节）。\n'
         '19. **统计性质与敏感性分析**（第 5 节）：8 个世界的区间、符号翻转检验、R3 的可判定性和 ±0.10 的来由。\n'
         '20. **其他**：换 mini 时补充登记的范围（第 4 节第 4 条）；并列比较列四个模型族；post 期的量按代码实际给出的写；第三次预演的结果（第 6 节）。\n'
         '21. **能力条件改写**（第 4 节第 3 条、第 5 节）：各世界合起来低于季节朴素预测，且单个世界不高于它的 1.10 倍。第三次预演之后定。\n')
    once('按 200,000 步、批次 256 计算，一条真实序列平均被抽到约 4,215 次，一条合成序列约 51 次。',
         '按 72,000 步、批次 256 计算，一条真实序列平均被抽到约 1,517 次，一条合成序列约 18 次。只有一个窗口的序列（长度恰为 144），它的那个窗口就出现这么多次，与 r = 1000 的曝光同一量级；解释曝光强度时以此为参照。')
    once('- 测速：一个会话，只训练对照臂 2,000 步。\n',
         '- 允许的 GPU：NVIDIA A100-SXM4-40GB 和 A100-SXM4-80GB。一个世界的三臂总在同一个会话里训练，所以在同一块 GPU 上；不同会话可以落在两种型号中的任一种，每个会话的型号都报告。三次预演都在 40GB 型号上。\n')
    once('然后是训练作业；第一个世界的对照臂另外再跑一次，必须与第一次逐位相同。\n',
         '然后是训练作业；第一个世界的对照臂另外再跑一次，必须与第一次逐位相同。\n'
         '- 训练自检训练的是曝光臂：用研究的 tiny 结构、world_01 的 Q 臂、r = 3、批次 32，训练 30 步，跑两遍再加一遍参考实现，只比较三者是否逐位相同，记录的只有权重的哈希；它不产生任何用于判读的数。每个会话都这样做一次。\n')
    once('confirm_a、confirm_b 各轮 3、4、3 个作业。测速作业单独运行。\n', 'confirm_a、confirm_b 各轮 3、4、3 个作业。同一轮里有作业失败时，其余作业立即停止，会话结束（第 7 节）。\n')
    once('- 单个作业超时 10,800 秒，超时按失败处理。按步数规则，单独运行的一次训练不超过 3,600 秒；', '- 单个作业超时 10,800 秒，超时按失败处理。单独运行的一次训练约 3,600 秒；')
    once('- 每一步的批次摘要和完整损失曲线留在 Drive 的运行目录；导出的是作业记录、预测值和分箱的损失。',
         '- 每一步的批次摘要和完整损失曲线在每轮结束时回存 Drive 的运行目录（`big/`），它们的 SHA-256 记在导出里；导出的是作业记录、预测值和分箱的损失。核验用的是作业记录里的逐步对照结果。')
    line('1. **步数**：', '1. **步数**：每次训练 72,000 步，批次 256；试点和确认性运行用同一个步数，没有测速会话。来由：v04 定的规则是“单独运行时能在 3,600 秒内完成的最大千步整数，不超过 200,000”；'
                          '两次预演里单独运行的测速是每 1,000 步 49.9 秒和 48.9 秒，按规则得 72,000 和 73,000，取较小的。第三次预演用这个步数把两个试点世界的对照臂训练了一遍（第 6 节）。')
    once('前一个 r 的结果按第 3 条判为不满足之后，才运行下一个 r 的会话。',
         '前一个 r 的结果按第 3 条判为不满足之后，才运行下一个 r 的会话：下一档的包只有在前一档的判定记录写出且为“不满足”之后才能生成，会话的运行器也核对这份记录；分析时还要求后一档会话的开始时间晚于前一档判定的写出时间。')
    a, b = t.index('3. **选择**：'), t.index('4. **都不满足**：')
    t = t[:a] + ('3. **选择**：选第一个同时满足下列条件的 r。损失是 pre 期的缩放 MAE；能力一条用全部 64 个单元，其余各条只用曝光单元。合并的效应是两个世界各自曝光单元均值的平均。'
                 '区间这样算：在每个世界内对 16 个曝光单元有放回重抽 10,000 次（生成器 `numpy.random.SeedSequence([20261121, 4])`），取百分位 95% 区间。\n'
                 '   - 能力（v07 改写）：两个试点世界合起来，C 的平均缩放 MAE 低于季节朴素预测；并且每个试点世界里 C 的均值不高于季节朴素的 1.10 倍；\n'
                 '   - 曝光效应：loss(Q) − loss(C) 的区间整体低于 0；\n'
                 '   - 方向一致（v07）：两个试点世界各自的曝光效应都小于 0；\n'
                 '   - 安慰剂：曝光效应的绝对值大于 loss(C′) − loss(C) 的绝对值；\n'
                 '   - 强度：曝光效应的绝对值不小于安慰剂效应区间半宽的 10 倍（半宽为 0 时这一条按字面成立）。\n\n'
                 '   这个区间描述的是已经训练出来的这几个模型在 16 个曝光单元之间的离散程度，不包含“重新训练一次”带来的随机性；两个只差几个窗口的模型之间可以有一个各单元同方向的整体偏移，'
                 '安慰剂和强度两条用来挡这种偏移。试点规则的用途是挑一个够用的曝光次数，它不是对曝光效应的检验。\n') + t[b:]
    line('4. **都不满足**：', '4. **都不满足**：换 mini 尺寸，用同样的规则再试一次；仍不满足就停止，不做确认性运行，如实报告试点结果。换 mini 之前提交补充登记。补充登记要给出：mini 的结构参数'
                           '（取自 `autogluon/chronos-bolt-mini` 的 config.json）、新的会话名和记录文件名（不覆盖 tiny 的记录）、按第 1 条的规则对 mini 测速得到的步数，以及因此改动的文件（设计 JSON、'
                           '运行器里固定的设计哈希、打包的阶段表）。不能改：第 3 条的各个条件及其阈值、r 的档位与升序、试点世界、种子的派生方式、第 5 节的判读。')
    line('5. **不看要检验的结果**：', '5. **不看要检验的结果**：试点只看曝光单元上的曝光效应、安慰剂效应和对照模型的能力，不看兄弟或远处单元。试点会话的导出里有三臂在全部 64 个单元上的预测值；'
                                 '试点世界上兄弟和远处单元的量，在确认性分析写出之后才计算，作为探索性结果报告。升序取第一个满足条件的 r，选的是最小够用的曝光次数，确认性世界上的效应可能比试点上的小；选定之后不再换 r。')
    line('| R2 ', '| R2 兄弟相对远处更有利 | 先要求 R1 成立；满足后看 σ_sib − σ_far 的区间 | 前提不满足为"无法判断（R1 未确立）"；区间整体低于 0 为"成立"；整体高于 0 为"方向相反"；其余为"未确立" |')
    once('- **R3 的报告**：', '- **R2 的含义与结论的写法**（v07）：R2 比较的是兄弟与远处单元的相对差，R1 不成立时不作判读，差值与区间照报。能力检查通过、R1 和 R2 都成立时，才概括为“曝光改善了曝光单元，'
         '且兄弟单元相对远处单元更有利”。要写“兄弟单元自身也得到改善”，须同时给出 σ_sib 的合并值与区间，且该区间整体低于 0。σ_sib、σ_far 各自的合并值与区间随 R2 一并报告。\n'
         '- **R3 的可判定性**（v07）：λ_far 的区间要落进 ±0.10，大致要求 σ_far 在世界之间的标准差不超过 |τ| 的十分之一；“每一次重抽 τ 都小于 0”接近于要求 8 个世界的 τ 同号。从头训练的两个模型之间有整体偏移，'
         'R3 以“无法判断”收场是预期内的结果之一。±0.10 与已登记的曝光强度研究判定 λ 稳定所用的界相同（`protocol/intensity_wiki_design_v01.json`）。\n'
         f"- **8 个世界的区间**（v07）：世界数为 8 时，百分位区间比名义水平窄。用本研究的重抽行模拟（`evidence/pretrain_scratch_v01/BOOTSTRAP_PROPERTIES_v01.json`）：世界级的量服从均值为 0 的正态分布时，"
         f"“区间整体低于 0”出现的比例为 {pct(nd['interval_entirely_below_0'])}（名义 2.5%），区间覆盖 0 的比例为 {pct(nd['coverage_of_0'])}（名义 95%）；分布偏斜时更差。R1 要求两个区间同时低于 0，"
         f"没有效应时出现的比例约 {pct(boot['R1_double_condition_without_effect'])}。这与论文主网格的做法一致，判读不变。另外并列报告一项不用重抽的敏感性分析：对 τ、τ − τ_P、σ_sib − σ_far，"
         '按世界做符号翻转的精确检验（2^8 = 256 种符号组合，统计量为均值，双侧 p 值，最小可能值 2/256），并逐世界列出 τ、σ_sib、σ_far。敏感性分析只作描述。\n'
         '- **R3 的报告**：')
    line('- **能力检查在先**', '- **能力检查在先**（v07 改写）：8 个世界合起来，C 的平均缩放 MAE 低于季节朴素预测（周期 7）；并且至少 6 个世界里 C 的均值不高于季节朴素的 1.10 倍。'
         '不满足时，R1–R3 照算照报，但标为"模型能力不足，不作解释"。原来的写法是每个世界都要低于季节朴素。第三次预演里对照模型在 world_01 上明显更好、在 world_02 上与季节朴素打平（第 6 节），'
         '10% 这个界是看过这两个试点世界的对照臂之后定的，没有用到处理臂或确认性世界。对照模型和季节朴素预测的平均缩放 MAE、中位数和更好的单元数逐世界列出。')
    once('post 期的同名量、与继续训练（主网格同一批世界）的并列比较。',
         'post 期的合并点值（评分器给出的 σ_T 和 σ_XT，近期与远期，Q 与安慰剂各一组；评分器不把 post 期分成兄弟和远处）、与继续训练的并列比较（主网格四个模型族在同一批世界上政策 Q 的合并量）。确认性世界在主网格下的结果在本研究冻结前已知。')
    rows = (('`pretrain_scratch_v01.py`', '模型、计划、三臂材料、参考训练、预测、判读、符号翻转检验'), ('`pretrain_scratch_corpus_v01.py`', '语料规则与清单'),
            ('`pretrain_scratch_data_v01.py`', '语料读取与摘要、批次装配、世界材料与材料包、窗口规则、试点的各个条件'), ('`pretrain_scratch_job_v01.py`', '一次训练作业（与参考训练逐位相同）、逐步批次摘要、与对照臂的逐步对照'),
            ('`run_pretrain_scratch_v01.py`', '会话运行器（门槛、训练、重复、分轮；试点各档的顺序；对冻结记录和登记记录的核对）'), ('`build_pretrain_scratch_colab_v01.py`', '打包与 Notebook（沿用已审过的模板；作业按轮并排运行）'),
            ('`verify_pretrain_scratch_session_v01.py`', '会话导出的核验'), ('`analyze_pretrain_scratch_v01.py`', '试点判定、确认性分析（只运行一次）'),
            ('`freeze_pretrain_scratch_v01.py`', '冻结：设计状态、运行器里固定设计的 SHA-256、冻结记录'))
    a, b = t.index('| `pretrain_scratch_v01.py` |'), t.index('共 87 项测试通过。')
    t = t[:a] + ''.join(f'| {n} | {c} | {k} 项 |\n' for (n, c), k in zip(rows, counts)) + '\n' + t[b:]
    once('共 87 项测试通过。', f'共 {sum(counts)} 项测试在冻结前通过（记录 `evidence/pretrain_scratch_v01/TESTS_BEFORE_FREEZE_v01.txt`）；冻结之后，其中针对“未冻结”状态的测试按设计跳过。')
    once('**两次 Colab 工程预演**（只训练对照臂，不算证据；', '**三次 Colab 工程预演**（作业只训练对照臂，不算证据；')
    once('同一世界的 6 次（world_01）和 4 次（world_02）测速训练最终权重各自逐位相同。\n', '同一世界的 6 次（world_01）和 4 次（world_02）测速训练最终权重各自逐位相同。\n' + third)
    a, b = t.index('**冻结前读过的数**：'), t.index('确认性分析还并列给出主网格')
    t = t[:a] + ('**冻结前训练过什么、读过什么**（v07 改写）。按本方案规定的结构、步数和曝光次数进行的试点和八个世界的确认性训练都没有开始。冻结前处理臂（Q、C′）出现过的场合，以及读过的数：\n\n'
                 '1. CPU 整链预演（`evidence/pretrain_scratch_v01/rehearsal_cpu_v02/`）：微型结构（d_model 32，编码器、解码器各 1 层；不是研究用的结构），300 步，批次 16，r = 3，语料为 5 个小数据集加第一个合成文件；'
                 'world_01、world_02、world_09、world_10、world_11 各训练三臂，共 15 个作业。它算出并记录了：试点规则的数（曝光效应 '
                 f"{pr['tau']:.4f}，区间 {pr['tau_interval'][0]:.4f} 到 {pr['tau_interval'][1]:.4f}；安慰剂效应 {pr['placebo']:.4f}，区间 {pr['placebo_interval'][0]:.4f} 到 {pr['placebo_interval'][1]:.4f}；"
                 '当时的四个条件为能力不满足、曝光满足、安慰剂满足、强度不满足）；world_09–11 上的判读（按当时的写法：R1 方向相反、R2 成立、R3 无法判断）和能力检查（模型 '
                 f"{cpu['competence']['model_mean']:.3f}，季节朴素 {cpu['competence']['naive_mean']:.3f}，没有一个世界更好）。这个模型比季节朴素预测差一倍多，这些数没有科学意义；world_09–11 是确认性世界。\n"
                 '2. 加窗口规则之前中断的第一次 CPU 运行（`_to_delete/pretrain_scratch_rehearsal_cpu_v01_before_window_rule/`）：同样的微型结构，world_01、02、09 的三臂和 world_10 的 C、Q 有输出，没有结果文件，'
                 '没有算出任何效应；读过的是训练损失（从二十几升到几万，窗口规则因此加入，第 2.3 节）。\n'
                 '3. 训练自检：三次 Colab 预演各运行一次，用研究的 tiny 结构训练 world_01 的 Q 臂 30 步（批次 32，r = 3），只比较逐位是否相同，记录的只有权重的哈希，没有读过它的损失或预测。\n'
                 '4. 三次 Colab 预演的测速和训练作业只有对照臂。读过的数：对照臂的损失曲线；第一次预演里 3,000 步的对照模型在 world_01 的 64 个评价单元上的平均缩放 MAE——pre 0.878、post_near 1.659、post_far 0.590，'
                 '季节朴素预测为 1.107、1.674、0.936，pre 期有 38 个单元比季节朴素好；' + third_read
                 + '另外读过主网格四个公开模型在继续训练之前对两个试点世界同一批单元的预测，作为参照：pre 期平均缩放 MAE 在 world_01 为 0.79 到 0.82，在 world_02 为 0.82 到 0.87（`evidence/pretrain_scratch_v01/REHEARSAL_NOTES_v03.md`）。能力条件的 10% 这个界是读过这些数之后定的。\n\n'
                 '确认性世界在主网格（继续训练）下的结果在本研究冻结前已知。\n\n') + t[b:]
    once('确认性分析还并列给出主网格（继续训练，Chronos-2）在同一批世界上政策 Q 的合并量，只作描述。', '确认性分析还并列给出主网格（继续训练）四个模型族在同一批世界上政策 Q 的合并量，只作描述。')
    a = t.index('## 7. 顺序')
    t = t[:a] + '''## 7. 失败与重跑（v07 新增）

- **记录**：每个会话的每次尝试都留在 Drive 上并报告，不删、不改。会话记录里写明同一会话此前的运行。
- **作业开始之前的故障**（建立环境、下载语料、GPU 型号不符、门槛未通过）：除训练自检外没有训练任何模型。用同一个包和 Notebook 再运行；每次尝试都报告。
- **作业开始之后会话没有完成**（作业失败、超时、运行时断开）：Notebook 拒绝同一会话的第二次运行。这个会话已经回存的预测值不读取。用同一套冻结的设计和代码、新的会话名重跑整个会话，重跑之前提交补充登记，写明原因和新的会话名；分析使用重跑的会话。训练是确定的（同一训练重复两次逐位相同，不同会话之间、并排运行时也相同），所以重跑得到的数与原会话本应得到的数相同。
- **非有限值**（损失、梯度范数、参数或预测不是有限值；同一型号的 GPU 上重跑会原样重现，所以不重跑）：
  - 门槛里出现：研究停止，如实报告。
  - 试点会话里任何一个作业出现：这个 r 判为不满足，接着试下一个 r（第 4 节第 2、4 条）。
  - 确认性会话里出现：该世界的三臂都不进入判读；同一会话里其余世界的训练按上一条的办法重跑完成。失败的世界不超过 2 个时，R1–R3 和能力检查在其余世界上按同样的规则计算（重抽的世界数为其余世界数；能力检查的门槛为不少于其余世界数的四分之三，向上取整）并注明；超过 2 个时 R1–R3 记为“无法判断”。
  - 冻结的分析代码只处理各会话齐全的情形。出现本条的情形时，执行上述规则所需的代码改动写进补充登记，在读取该阶段任何预测值之前提交。
- **预算**：一个阶段用到第 4 节第 6 条的上限而没有完成时，停在那里并报告，不追加。
- 三个确认性会话全部核验通过之前，不计算任何确认性世界的损失或差值。确认性分析只运行一次。

## 8. 顺序

1. （已做）语料规则、清单、下载、统计；脚本与测试；CPU 预演。
2. （已做）三次 Colab 工程预演；核验其导出。冻结前的三份独立复核（第 9 节）。
3. 冻结设计、试点规则和全部脚本；OSF 补登（作者提交）。登记生效并写好登记记录（`protocol/pretrain_scratch_osf_registration_v01.json`）之前，正式阶段的包不能生成（打包脚本核对）。冻结之后，打包、核验和分析在运行前都核对设计、脚本和基础文件与冻结记录一致，会话运行器核对设计的 SHA-256 和训练常数。
4. 试点会话：先只生成 r = 10 的包；核验并按第 4 节判定；不满足才能生成下一档的包 → 选定 r。
5. 确认性三个会话 → 核验 → 分析运行一次（读入每份预测前核对它与核验记录里的 SHA-256 相同）→ 独立复算。

## 9. 冻结前的复核

冻结前做了三份独立复核（设计与统计；代码与流程；另一份独立复核），意见和逐条的处理记在 `protocol/PRETRAIN_SCRATCH_REVIEW_v01.md`。采纳后改动的规则：R2 以 R1 成立为前提；试点加“方向一致”；步数写定、取消测速会话；失败与重跑（第 7 节）。没有采纳的：把试点的安慰剂条件加到 3 倍余量；让试点另外读安慰剂臂在全部单元上的差值。
'''
    assert '测速会话 → ' not in t.split('## 0.')[1].split('## 1.')[0].split('12. ')[1], 'stale text'
    (preview or DST).write_text(t, encoding='utf-8')
    print(hashlib.sha256((preview or DST).read_bytes()).hexdigest(), len(t.splitlines()), 'lines;', sum(counts), 'tests')


if __name__ == '__main__':
    main(sys.argv[1:])
