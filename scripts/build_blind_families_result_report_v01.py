#!/usr/bin/env python3
"""Result report of the station blind test of new model families (Chinese reading copy).

Reads the output of stage 2 and of the independent recomputation (evidence/blind_families_v02/analysis), the stored
replay of the calibration families and the dated records of the study, and writes

  evidence/blind_families_v02/BLIND_FAMILIES_RESULT_v02_zh.md        the report
  evidence/blind_families_v02/BLIND_FAMILIES_AFTER_RESULT_v01.json   two descriptions that were defined after the
                                                                     results were seen

Every count and value of the report is read from these files. A sentence that states a finding is tied to the data by a
check; when a check fails the script stops and writes nothing. No declaration, score, line or verdict is computed here,
except in the two descriptions of section 12, which use the reader of scripts/blind_families_analysis_v02.py.

Standard library and numpy.
    python3 -I -B scripts/build_blind_families_result_report_v01.py
"""
import collections
import csv
import decimal
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import blind_families_analysis_v02 as AN

A = ROOT / AN.OUT
OUT_MD = ROOT / 'evidence/blind_families_v02/BLIND_FAMILIES_RESULT_v02_zh.md'
OUT_JSON = ROOT / 'evidence/blind_families_v02/BLIND_FAMILIES_AFTER_RESULT_v01.json'
REPLAY = ROOT / 'evidence/blind_families_v02/replay_calibration_v02'
NAME = dict(timemoe='Time-MoE', timer='Timer', flowstate='FlowState', t0gamma='t0-gamma',
            chronos2='Chronos-2', moirai2='Moirai-2', timesfm25='TimesFM-2.5', tirex='TiRex')
DOM = dict(ghcn='GHCN', usgs='USGS')
STATUS = dict(reliable_and_usable='可靠且可用', reliable_but_too_conservative='可靠但过于保守', unreliable='不可靠')
SHARED = ('flowstate_ghcn_b', 't0gamma_ghcn_a', 't0gamma_ghcn_b')
RULE = dict(plain='常规区间', margin='范围余量')


def need(ok, what):
    if not ok:
        raise SystemExit('stopped: the data do not support the sentence: ' + what)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows_of(p):
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def yes(r, k):
    return r[k] == 'True'


def pct(a, b):
    share = decimal.Decimal(100 * a) / decimal.Decimal(b)
    return f"{share.quantize(decimal.Decimal('0.1'), rounding=decimal.ROUND_HALF_UP)}%"


def table(head, body):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in body])


def rule_row(label, rule, n, x, key):
    return [label, RULE[rule], f"{x['covered']}/{n}（{pct(x['covered'], n)}）", f"{x['declared']}/{n}（{pct(x['declared'], n)}）",
            f"{x['opposite']}（上限 {x['opposite_allowed']}）", x['clearly_correct'], STATUS[x[key]]]


def ratios(rows):
    q = np.array([abs(float(r['clean_gap'])) / float(r['margin']) for r in rows])
    return dict(comparisons=len(q), median=float(np.median(q)), quartiles=[float(v) for v in np.percentile(q, [25, 75])], below_1=int((q < 1).sum()))


def without_shared_runtime(families):
    """S1 with the three sessions that shared a runtime left out: t0-gamma has no world in GHCN, FlowState worlds 1 to 8."""
    reader = AN.Reader({f: 'new' for f in families}, allow_control=True)
    M = AN.margins()
    worlds = {}
    for f in families:
        for d in AN.DOMAINS:
            ws = reader.complete_worlds(f, d)
            for s in SHARED:
                fam, dom, grp = s.split('_')
                if (fam, dom) == (f, d):
                    ws = [w for w in ws if (int(w.split('_')[1]) <= AN.GROUP_SIZE) != (grp == 'a')]
            worlds[(f, d)] = ws
    out = []
    for d in AN.DOMAINS:
        for s in AN.DESIGNS:
            for a, b in itertools.combinations(families, 2):
                ws = AN.pair_worlds(worlds, a, b, d)
                if len(ws) < AN.MIN_WORLDS:
                    continue
                x = [reader.exposed_retained(a, d, w, s) - reader.exposed_retained(b, d, w, s) for w in ws]
                c = np.array([reader.clean_retained(a, d, w, s) - reader.clean_retained(b, d, w, s) for w in ws])
                g = AN.gap_row(x, M[(d, s)]['B_unk'])
                out.append(dict(domain=d, **g, **AN.score(g, float(c.mean()), AN.MC.t_interval(c))))
    res = dict(sessions_left_out=list(SHARED), judged=len(out), judged_by_domain=dict(collections.Counter(r['domain'] for r in out)))
    for rule in ('plain', 'margin'):
        res[rule] = {k: sum(r[f'{rule}_{f}'] for r in out) for k, f in (('declared', 'declares'), ('covered', 'covers'), ('opposite', 'opposite'), ('clearly_correct', 'clearly_correct'))}
    return res


def main():
    for p in (OUT_MD, OUT_JSON):
        need(not p.exists(), f'{p.name} is written once')
    res = json.loads((A / 'STAGE2_RESULT.json').read_text())
    rec = json.loads((A / 'RECOMPUTATION.json').read_text())
    seal = json.loads((A / 'STAGE1_SEAL.json').read_text())
    need(res['stage1_sha256'] == seal['sha256'] == sha(A / 'STAGE1_DECLARATIONS.json'), 'the sealed file is the one that stage 2 scored')
    need(rec['status'] == 'agrees with the analysis' and rec['analysis_stage2_sha256'] == sha(A / 'STAGE2_RESULT.json'), 'the recomputation agrees with this result')
    need(all(sha(A / n) == s for n, s in res['tables'].items()), 'the tables are those of stage 2')
    S = res['summary']
    fams = res['families']
    s1, s2, s3 = (rows_of(A / f'{n}_COMPARISONS.csv') for n in ('S1', 'S2', 'S3'))
    sp = rows_of(A / 'FAMILY_SPILLOVERS.csv')
    design = json.loads((ROOT / AN.DESIGN).read_text())
    note = json.loads((ROOT / 'protocol/blind_families_shared_runtime_note_v01.json').read_text())
    reg25 = json.loads((ROOT / 'protocol/blind_families_registration_record_v02.json').read_text())
    reg26 = json.loads((ROOT / AN.STAGE1_REGISTRATION).read_text())
    sel = json.loads((ROOT / AN.SELECTION).read_text())
    ver = [json.loads(p.read_text()) for p in sorted((ROOT / AN.SESSIONS).glob('*_verification.json'))]
    formal = [v for v in ver if v['session'] in res['sessions']['expected']]
    need(len(formal) == 16 == len(res['sessions']['verified']) and not res['sessions']['left_out'], 'sixteen sessions, none left out')
    need(all(v['nonfinite_jobs'] == [] and v['stopped_families'] == [] for v in formal), 'no non-finite training')
    gpus = sorted({v['gpu'] for v in formal})
    need(len(gpus) == 1, 'one GPU model')

    # two descriptions defined after the results
    after = dict(id='blind_families_after_result_v01', written_utc=datetime.now(timezone.utc).isoformat(),
                 status='defined after the results of stage 2 were seen; descriptions, no part of a verdict',
                 stage2_sha256=sha(A / 'STAGE2_RESULT.json'), script_sha256=sha(__file__),
                 clean_gap_over_margin=dict(
                     note='absolute clean gap divided by the margin of its cell, over the judged comparisons with both models exposed',
                     new_pairs_S1=dict(both=ratios(s1), **{d: ratios([r for r in s1 if r['domain'] == d]) for d in AN.DOMAINS}),
                     calibration_pairs_replay=dict(both=ratios(rows_of(REPLAY / 'S1_COMPARISONS.csv')), **{d: ratios([r for r in rows_of(REPLAY / 'S1_COMPARISONS.csv') if r['domain'] == d]) for d in AN.DOMAINS}),
                     new_against_calibration_S3=dict(both=ratios(s3))),
                 S1_without_the_sessions_of_the_shared_runtime=without_shared_runtime(fams))
    q = after['clean_gap_over_margin']
    w = after['S1_without_the_sessions_of_the_shared_runtime']

    # sentences of section 1, each tied to the data
    n1, m1, p1 = S['S1']['judged'], S['S1']['margin'], S['S1']['plain']
    n2, m2, p2 = S['S2']['judged'], S['S2']['margin'], S['S2']['plain']
    n3, m3, p3 = S['S3_reported_only']['judged'], S['S3_reported_only']['margin'], S['S3_reported_only']['plain']
    by = S['by_domain_descriptive']
    need(m1['verdict'] == m2['verdict'] == 'reliable_and_usable', 'both verdicts of the range margin')
    need(all(by[s][d]['margin']['descriptive_status'] == 'reliable_and_usable' for s in ('S1', 'S2') for d in AN.DOMAINS), 'the lines hold in each domain')
    need(m1['covered'] == n1 and m2['covered'] == n2 and m1['opposite'] == m2['opposite'] == p1['opposite'] == p2['opposite'] == 0, 'full coverage and no opposite declaration')
    neg = sum(float(r['spillover']) < 0 for r in sp)
    clear = sum(json.loads(r['spillover_interval'])[1] < 0 for r in sp)
    outside = [r for r in sp if not yes(r, 'point_in_range')]
    need(neg == len(sp) == 48 and {r['family'] for r in outside} == {'flowstate'} and all(yes(r, 'interval_meets_range') for r in sp), 'the spillovers of the new families')
    up1, up2 = S['descriptive']['S1']['given_up_by_the_margin'], S['descriptive']['S2']['given_up_by_the_margin']
    need(up1['pooled']['opposite'] == up2['pooled']['opposite'] == 0, 'no opposite declaration among those given up')
    need(by['S1']['ghcn']['plain']['covered'] / by['S1']['ghcn']['judged'] < 0.85 and by['S2']['ghcn']['plain']['covered'] / by['S2']['ghcn']['judged'] < 0.85, 'coverage of the plain interval in GHCN')
    opp3 = [r for r in s3 if yes(r, 'plain_opposite')]
    need(len(opp3) == p3['opposite'] and all(r['domain'] == 'ghcn' and not yes(r, 'margin_declares') and not yes(r, 'clean_gap_clear') for r in opp3), 'the opposite declarations of S3')

    t = lambda s: s[:19].replace('T', ' ')
    L = []
    P = L.append
    P('# 站点领域新模型家族盲测：结果报告 v02\n')
    P(f"结果文件写出时间 {t(res['written_utc'])} UTC。设计登记 {reg25['registration_url']}，封存的宣布登记 {reg26['registration_url']}。本文的数字由 `scripts/build_blind_families_result_report_v01.py` 从结果文件读出。\n")
    P('## 1 结论\n')
    P(f"- **主要判定（S1，范围余量）：{STATUS[m1['verdict']]}。** {n1} 个比较全部作出判定。干净差距全部落在放宽后的区间里（{m1['covered']}/{n1}），宣布 {m1['declared']} 个（{pct(m1['declared'], n1)}），方向判错 {m1['opposite']} 个。登记的三条线是覆盖率至少 85%、判错不超过 {m1['opposite_allowed']} 个、宣布率至少 20%。")
    P(f"- **次要检验（S2）的判定相同**：覆盖 {m2['covered']}/{n2}，宣布 {m2['declared']} 个（{pct(m2['declared'], n2)}），判错 {m2['opposite']} 个。GHCN 和 USGS 分开看，S1 和 S2 的三条线也都满足（描述）。")
    P(f"- **外溢在四个新家族上全部重现。** 四个家族、两个领域、六个设计共 {len(sp)} 个外溢，全部为负，其中 {clear} 个的 95% 区间不含零。{len(sp) - len(outside)} 个落在四个校准家族给出的范围里；{len(outside)} 个超出，都属于 FlowState。")
    need(p1['verdict'] == p2['verdict'] == 'reliable_and_usable', 'the plain interval meets the three lines as well')
    P(f"- **这次检验没有分出两条规则的高下。** 合并两个领域时，常规区间也满足三条线：S1 覆盖 {p1['covered']}/{n1}（{pct(p1['covered'], n1)}），S2 覆盖 {p2['covered']}/{n2}（{pct(p2['covered'], n2)}），{p1['declared']} 个和 {p2['declared']} 个宣布都没有判错方向。按登记的读法，余量是否减少方向错误这一点没有信息，只报告余量放弃的宣布：S1 {up1['pooled']['number']} 个，S2 {up2['pooled']['number']} 个，其中没有判错的。")
    P(f"- **两条规则的差别在差距的大小上**：常规区间在 GHCN 上的覆盖率是 {pct(by['S1']['ghcn']['plain']['covered'], by['S1']['ghcn']['judged'])}（S1）和 {pct(by['S2']['ghcn']['plain']['covered'], by['S2']['ghcn']['judged'])}（S2），低于 85%；余量在两个领域都是 100%。")
    P(f"- **S3（新家族对校准家族，只报告，不判定）**：常规区间 {p3['declared']} 个宣布里有 {p3['opposite']} 个方向相反，余量 {m3['declared']} 个宣布里有 {m3['opposite']} 个。校准家族参与了定余量，所以这一组不作为检验。\n")

    P('## 2 过程\n')
    P(table(['时间（UTC）', '事项'], [
        [t(design['frozen_utc']), '设计 v02 冻结'],
        [t(reg25['registered_utc']), f"设计登记（第二十五次补登，{reg25['registration_url']}）"],
        [t(sel['created_utc']), '学习率试点分析，四个候选全部入选：' + '，'.join(f"{NAME[f['family']]} {f['learning_rate']:.0e}".replace('e-0', 'e-') for f in sel['selected'])],
        [t(max(v['jobs_completed_utc'] for v in formal)), f"最后一个正式会话的作业完成；16 个会话，{sum(v['jobs'] for v in formal):,} 个作业，GPU 均为 {gpus[0]}"],
        [t(seal['sealed_utc']), '第一阶段的宣布封存（没有打开对照模型的预测）'],
        [t(reg26['registered_utc']), f"封存文件登记（第二十六次补登，{reg26['registration_url']}）"],
        [t(res['written_utc']), '第二阶段：打开对照模型的预测并计分，运行一次'],
        [t(rec['written_utc']), '独立复算，与分析一致']]) + '\n')

    P('## 3 三条线\n')
    P('合并两个领域的 S1 和 S2 给判定；分领域的状态和 S3 只作描述。\n')
    body = []
    for lab, key, x in (('S1 合并', 'verdict', S['S1']), ('S1 GHCN', 'descriptive_status', by['S1']['ghcn']), ('S1 USGS', 'descriptive_status', by['S1']['usgs']),
                        ('S2 合并', 'verdict', S['S2']), ('S2 GHCN', 'descriptive_status', by['S2']['ghcn']), ('S2 USGS', 'descriptive_status', by['S2']['usgs']),
                        ('S3 合并', 'descriptive_status', S['S3_reported_only']), ('S3 GHCN', 'descriptive_status', by['S3']['ghcn']), ('S3 USGS', 'descriptive_status', by['S3']['usgs'])):
        for rule in ('margin', 'plain'):
            body.append(rule_row(lab, rule, x['judged'], x[rule], key))
    P(table(['比较集合', '规则', '覆盖', '宣布', '反向宣布', '明确正确', '状态'], body) + '\n')
    need(all(x[r]['clear_reversals'] == 0 for x in (S['S1'], S['S2'], S['S3_reported_only']) for r in ('plain', 'margin')), 'no clear reversal')
    P('三个集合、两条规则下，清楚的反转（反向宣布且干净差距的区间不含零）都是 0 个。\n')

    P('## 4 外溢与校准范围\n')
    P('外溢是暴露训练减去对照训练后，保留单位上 scaled MAE 的变化，单位 1e-4；负值表示误差变小。校准范围由 Chronos-2、Moirai-2、TimesFM-2.5、TiRex 给出，上端都是 0。粗体是超出范围的值。\n')
    body = []
    for d in AN.DOMAINS:
        for s in AN.DESIGNS:
            c = {r['family']: r for r in sp if r['domain'] == d and r['design'] == s}
            one = next(iter(c.values()))
            need(float(one['r_plus']) == 0.0, 'the upper end of the range is zero')
            body.append([DOM[d], s, f"[{1e4 * float(one['r_minus']):.1f}, 0]"] + [(f"{1e4 * float(c[f]['spillover']):.1f}" if yes(c[f], 'point_in_range') else f"**{1e4 * float(c[f]['spillover']):.1f}**") for f in fams])
    P(table(['领域', '设计', '校准范围'] + [NAME[f] for f in fams], body) + '\n')
    P('超出范围的三个：' + '；'.join(f"{DOM[r['domain']]} {r['design']}，超出端点 {100 * (float(r['spillover']) / float(r['r_minus']) - 1):.1f}%" for r in outside) + f"。{len(sp)} 个外溢的区间都与校准范围相交。\n")
    un = [r for r in sp if json.loads(r['spillover_interval'])[1] >= 0]
    P('区间含零的一个：' + '；'.join(f"{NAME[r['family']]} {DOM[r['domain']]} {r['design']}" for r in un) + '。\n')

    P('## 5 失败的四个层次（范围余量）\n')
    lev = ('a_model_outside_the_calibration_range', 'spillover_above_the_margin', 'not_covered', 'opposite_declarations')
    P(table(['比较集合', '有模型在校准范围之外', '外溢（差）超出余量', '没有被覆盖', '反向宣布'],
            [[lab, *[x['levels'][k] for k in lev]] for lab, x in (('S1 合并', S['S1']), ('S1 GHCN', by['S1']['ghcn']), ('S1 USGS', by['S1']['usgs']), ('S2 合并', S['S2']), ('S2 GHCN', by['S2']['ghcn']),
                                                                  ('S2 USGS', by['S2']['usgs']), ('S3 合并', S['S3_reported_only']))]) + '\n')
    P(f"与校准规模参照值的对照（描述）：S1 的外溢差超出余量的比例是 {S['S1']['outside_range']}/{n1}，参照上界 1/3；S2 是 {S['S2']['outside_range']}/{n2}（{pct(S['S2']['outside_range'], n2)}），参照上界 1/5。S2 的这些比较只来自 {len(outside)} 个不同的外溢。\n")

    P('## 6 余量改变了什么\n')
    P('S1 里常规区间没有盖住干净差距的比较（余量全部盖住）：\n')
    f4 = lambda v: f'{float(v):.4f}'
    P(table(['领域', '设计', '家族对', '删除后差距', '常规区间', '干净差距', '余量'], [[DOM[r['domain']], r['design'], f"{NAME[r['A']]} / {NAME[r['B']]}", f4(r['gap']), '[' + ', '.join(f4(v) for v in json.loads(r['interval'])) + ']', f4(r['clean_gap']), f4(r['margin'])]
                                                                               for r in s1 if not yes(r, 'plain_covers')]) + '\n')
    P(f"S2 里有 {n2 - p2['covered']} 个，暴露一方是 " + '、'.join(f"{NAME[k]}（{v}）" for k, v in collections.Counter(r['A'] for r in s2 if not yes(r, 'plain_covers')).items()) + '，都在 GHCN。\n')
    need(all(r['domain'] == 'ghcn' for r in s2 if not yes(r, 'plain_covers')), 'uncovered comparisons of S2 in GHCN')
    P('S1 里余量放弃的宣布（常规区间宣布了，容差不超过余量），方向都正确：\n')
    P(table(['领域', '设计', '家族对', '删除后差距', '容差', '余量', '干净差距'], [[DOM[r['domain']], r['design'], f"{NAME[r['A']]} / {NAME[r['B']]}", f4(r['gap']), f4(r['tolerance']), f4(r['margin']), f4(r['clean_gap'])]
                                                                              for r in s1 if yes(r, 'plain_declares') and not yes(r, 'margin_declares')]) + '\n')
    u = up2['pooled']
    P(f"S2 里放弃 {u['number']} 个：{u['clearly_correct']} 个明确正确，{u['same_direction_clean_gap_not_clear']} 个方向相同但干净差距的区间含零。\n")

    P('## 7 等数名单（描述）\n')
    body = []
    for lab in ('S1', 'S2'):
        for scope, zh in (('pooled', '合并'), ('ghcn', 'GHCN'), ('usgs', 'USGS')):
            e = S['descriptive'][lab]['equal_number'][scope]
            body.append([f'{lab} {zh}', e['range_margin']['number'], e['range_margin']['opposite'], e['range_margin']['clearly_correct'], e['largest_tolerances']['opposite'], e['largest_tolerances']['clearly_correct'], e['in_both']])
            need(e['range_margin']['opposite'] == e['largest_tolerances']['opposite'] == 0, 'the two lists do not differ in errors')
    P(table(['范围', '个数', '余量：反向', '余量：明确正确', '名单：反向', '名单：明确正确', '两者共有'], body) + '\n')
    P('两份名单都没有反向宣布，这次没有显示差别。\n')

    P('## 8 按家族对、按家族（描述）\n')
    P(table(['S1 家族对', '比较', '常规：宣布 / 覆盖 / 反向', '余量：宣布 / 覆盖 / 反向'], [[' / '.join(NAME[f] for f in k.split('|')), v['judged'], f"{v['plain_declares']} / {v['plain_covers']} / {v['plain_opposite']}", f"{v['margin_declares']} / {v['margin_covers']} / {v['margin_opposite']}"]
                                                                                  for k, v in S['descriptive']['S1']['by_pair'].items()]) + '\n')
    P(table(['S2 暴露 / 干净', '比较', '常规：宣布 / 覆盖 / 反向', '余量：宣布 / 覆盖 / 反向'], [[' / '.join(NAME[f] for f in k.split('>')), v['judged'], f"{v['plain_declares']} / {v['plain_covers']} / {v['plain_opposite']}", f"{v['margin_declares']} / {v['margin_covers']} / {v['margin_opposite']}"]
                                                                                   for k, v in S['descriptive']['S2']['by_pair'].items()]) + '\n')
    po = [S['descriptive'][lab]['pairs_with_an_opposite_declaration'] for lab in ('S1', 'S2')]
    need(all(v == 0 for x in po for v in x.values()), 'no pair with an opposite declaration')
    P('S1 的 6 对和 S2 的 12 个有序对里，没有一对出现反向宣布。\n')
    b1, b2 = S['descriptive']['S1']['by_family'], S['descriptive']['S2']['by_family']
    cell = lambda v: f"{v['judged']} / {v['plain_not_covered']} / {v['margin_not_covered']} / {v['spillover_above_the_margin']}"
    need(all(v['plain_opposite'] == v['margin_opposite'] == 0 for b in (b1, b2) for v in b.values()), 'no opposite declaration in the counts by family')
    P('每个新家族参与的比较，四个数依次是：比较数、常规区间没有覆盖的、余量没有覆盖的、外溢（差）超出余量的。反向宣布都是 0。\n')
    P(table(['家族', 'S1', 'S2：作为暴露一方', 'S2：作为干净一方'], [[NAME[f], cell(b1[f]), cell(b2[f]['as_exposed_model']), cell(b2[f]['as_clean_model'])] for f in fams]) + '\n')
    body = []
    for lab in ('S1', 'S2'):
        for f, v in S['descriptive'][lab]['leave_one_family_out'].items():
            body.append([lab, '去掉 ' + NAME[f], v['judged'], f"{v['margin']['covered']} / {v['margin']['declared']} / {v['margin']['opposite']}", STATUS[v['margin']['descriptive_status']],
                         f"{v['plain']['covered']} / {v['plain']['declared']} / {v['plain']['opposite']}", STATUS[v['plain']['descriptive_status']]])
            need(v['margin']['descriptive_status'] == 'reliable_and_usable', 'the status of the margin with one family left out')
    P(table(['集合', '家族', '比较', '余量：覆盖 / 宣布 / 反向', '余量状态', '常规：覆盖 / 宣布 / 反向', '常规状态'], body) + '\n')
    P('去掉任何一个新家族，余量的三条线仍然满足。\n')

    P('## 9 S3 里常规区间的反向宣布\n')
    P(table(['领域', '设计', '新家族 / 校准家族', '删除后差距', '干净差距', '干净差距的区间', '余量'], [[DOM[r['domain']], r['design'], f"{NAME[r['A']]} / {NAME[r['B']]}", f4(r['gap']), f4(r['clean_gap']), '[' + ', '.join(f4(v) for v in json.loads(r['clean_gap_interval'])) + ']', f4(r['margin'])] for r in opp3]) + '\n')
    g3 = [r for r in s3 if yes(r, 'plain_declares') and not yes(r, 'margin_declares')]
    P(f"这几对模型在干净训练下几乎打平，暴露训练拉开了差距。余量对它们都不宣布。S3 里余量一共放弃 {len(g3)} 个宣布：{sum(yes(r, 'plain_opposite') for r in g3)} 个反向，{sum(yes(r, 'plain_clearly_correct') for r in g3)} 个明确正确，{sum(not yes(r, 'plain_opposite') and not yes(r, 'plain_clearly_correct') for r in g3)} 个方向相同但干净差距的区间含零。\n")

    P('## 10 登记的读法逐条对照\n')
    P(table(['设计 8.3 节的读法', '这次'], [
        ['S1 可靠且可用：余量在这几个没有参与校准的家族上、两个领域合并时成立', '成立；两个领域各自的三条线也满足'],
        ['常规区间在 S1 和 S2 中都没有反向宣布：对“余量减少错误”不提供信息，只报告余量放弃的宣布数', f"出现了这种情形；放弃 {up1['pooled']['number']} 个（S1）和 {up2['pooled']['number']} 个（S2）"],
        ['等数名单、按家族对和按家族的计数只作描述', '见第 7、8 节']]) + '\n')

    P('## 11 偏离与说明\n')
    P(f"1. 三个正式会话共用一个运行环境（{note['created_utc'][:10]}）：`{'`、`'.join(SHARED)}`。所依据的站点运行设计写的是每个会话一个笔记本、一个运行环境；这里一个笔记本依次执行三份冻结笔记本。改动在三个会话开始之前、也在任何正式会话的导出被打开之前记录（`protocol/blind_families_shared_runtime_note_v01.json`），并随第二十六次补登上传。每个会话各自安装环境、各自过工程门、各自核验，重复作业完全一致。影响见第 12 节。")
    P(f"2. 封存文件的第一次登记提交（{reg26['earlier_submission']['id']}）因平台存档出错被平台移除，同一份草稿再次提交后得到 {reg26['registration_url'].split('/')[-1]}，文字和文件相同。")
    P('3. 余量表、候选、学习率规则、比较集合、区间、规则、名单和三条线在登记后没有改动；分析脚本与冻结记录一致。没有会话被排除，没有世界缺失。\n')

    P('## 12 看到结果之后另算的两项描述\n')
    P('这两项在看到结果之后才定义，不进入任何判定（`BLIND_FAMILIES_AFTER_RESULT_v01.json`）。\n')
    a1, c1 = q['new_pairs_S1']['both'], q['calibration_pairs_replay']['both']
    P(f"1. 常规区间为什么没有判错方向。新家族之间的干净差距相对余量大得多：|干净差距| / 余量的中位数是 {a1['median']:.1f}（四个校准家族之间是 {c1['median']:.1f}），小于 1 的比较有 {a1['below_1']}/{a1['comparisons']} 个（校准家族之间 {c1['below_1']}/{c1['comparisons']} 个）。差距大于余量、外溢差又没有超出余量时，方向不会翻转。")
    need(w['margin']['covered'] == w['judged'] and w['margin']['opposite'] == w['plain']['opposite'] == 0, 'the result without the shared runtime')
    P(f"2. 去掉共用运行环境的三个会话。S1 剩 {w['judged']} 个可判的比较（GHCN {w['judged_by_domain']['ghcn']}，USGS {w['judged_by_domain']['usgs']}）；余量覆盖 {w['margin']['covered']}/{w['judged']}，宣布 {w['margin']['declared']}，反向 {w['margin']['opposite']}；常规区间覆盖 {w['plain']['covered']}/{w['judged']}，宣布 {w['plain']['declared']}，反向 {w['plain']['opposite']}。结论不变。\n")

    P('## 13 复算与文件\n')
    ties = rec['exact_ties']['list']
    need(len(ties) == rec['exact_ties']['number'] and all(x['comparison'].startswith('S3 ') for x in ties), 'exact ties only in S3')
    P(f"独立复算（`scripts/blind_families_recompute_v02.py`，不调用分析脚本）核对 {rec['values_and_flags_compared']:,} 个数值和判定、{rec['summary_values_compared']:,} 个汇总值，最大绝对差 {rec['largest_absolute_difference']:.1e}。恰好落在阈值上的并列有 {len(ties)} 处，只出现在 S3，来自外溢本身就是范围端点的校准家族，按登记的规则取分析脚本的判定。\n")
    files = ['STAGE1_DECLARATIONS.json', 'STAGE1_SEAL.json', 'STAGE2_RESULT.json', 'RECOMPUTATION.json', 'S1_COMPARISONS.csv', 'S2_COMPARISONS.csv', 'S3_COMPARISONS.csv', 'FAMILY_SPILLOVERS.csv']
    P(table(['文件（evidence/blind_families_v02/analysis/）', 'SHA-256'], [[f'`{n}`', f'`{sha(A / n)}`'] for n in files]) + '\n')
    P('每个比较的全部宣布和计分在三张 COMPARISONS 表里，每个外溢及其区间在 FAMILY_SPILLOVERS 里。\n')
    text = '\n'.join(L)
    OUT_JSON.write_text(json.dumps(after, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    OUT_MD.write_text(text, encoding='utf-8')
    print(sha(OUT_MD), OUT_MD.relative_to(ROOT)); print(sha(OUT_JSON), OUT_JSON.relative_to(ROOT))


if __name__ == '__main__':
    main()
