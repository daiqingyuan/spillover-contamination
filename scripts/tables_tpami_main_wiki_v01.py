"""Markdown tables for the TPAMI main grid (Wikipedia), rendered from stored results only.

Reads each family's RESULT.json (written by the frozen scripts/analyze_tpami_main_wiki_v01.py) and, if given, the
cross-family JSON (scripts/cross_family_tpami_main_wiki_v01.py). Nothing is re-estimated: every number printed is a
value stored in those files, formatted as point [2.5%, 97.5%] with three decimals. The batch-2 worlds (world_09..16)
are confirmatory for sigma_sib, sigma_far and the saturation dependence (plan pooling.confirmatory_worlds); 16-world
pools are secondary; tau is set by the learning-rate calibration and is shown for reference only.
Usage: python3 tables_tpami_main_wiki_v01.py --families chronos2 timesfm25 moirai2 tirex [--cross CROSS.json] --out OUT.md
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / 'evidence/tpami_main_wiki_v01'
NAMES = {'chronos2': 'Chronos-2', 'timesfm25': 'TimesFM 2.5', 'moirai2': 'Moirai-2', 'tirex': 'TiRex'}
LOW = ('Q', 'L', 'S', 'T')
HALF = ('Z', 'Z_complement', 'R', 'half_pooled')
CONTRASTS = ['lambda_sib[Q]-lambda_sib[half_pooled]', 'lambda_sib[L]-lambda_sib[half_pooled]',
             'lambda_sib[S]-lambda_sib[half_pooled]', 'lambda_sib[T]-lambda_sib[half_pooled]',
             'lambda_far[L]-lambda_far[Q]', 'lambda_far[S]-lambda_far[Q]', 'lambda_far[T]-lambda_far[Q]',
             'lambda_T_near[half_pooled]-lambda_T_far[half_pooled]', 'lambda_T_near[Q]-lambda_T_far[Q]',
             'lambda_T_near[T]-lambda_T_far[T]']
RECOVERY = ('recovery_G', 'recovery_T_near', 'recovery_T_far', 'recovery_Theta_near', 'recovery_Theta_far')


def fmt(x, digits=3):
    if not x or x.get('point') is None:
        return 'NA'
    iv = x.get('interval')
    s = f"{x['point']:+.{digits}f}"
    if iv and iv[0] is not None:
        s += f" [{iv[0]:+.{digits}f}, {iv[1]:+.{digits}f}]"
    if x.get('draws_dropped'):
        s += f" ({x['draws_dropped']}*)"
    return s


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def q(r, metric, group, bs, name):
    return r['pooled'][metric][group]['overall'][bs]['quantities'].get(name)


def engineering(results):
    rows = []
    for fam, r in results.items():
        for sess, e in r['engineering'].items():
            if not isinstance(e, dict) or 'jobs' not in e:
                continue
            rep = [x.get('bitwise_identical_predictions') for x in e.get('repeats', [])]
            rows.append([NAMES.get(fam, fam), sess, f"{e['passed']}/{e['jobs']}", len(e.get('nonfinite') or []),
                         f"{e.get('elapsed_seconds', 0) / 60:.1f}", ', '.join(str(x) for x in rep) or 'NA',
                         ', '.join(sorted(set(e.get('gpus') or [])))])
    return table(['模型族', '会话', '通过/作业', '非有限作业', '用时（分）', '重复作业逐位相同', 'GPU'], rows)


def confirmatory(results, metric):
    rows = []
    for fam, r in results.items():
        rows.append([NAMES.get(fam, fam), 'λ_sib'] + [fmt(q(r, metric, g, 'batch2', 'lambda_sib')) for g in LOW + ('half_pooled',)])
        rows.append(['', 'λ_far'] + [fmt(q(r, metric, g, 'batch2', 'lambda_far')) for g in LOW] + ['—'])
        rows.append(['', '(σ_sib−σ_far)/τ'] + [fmt(q(r, metric, g, 'batch2', 'sib_minus_far_over_tau')) for g in LOW] + ['—'])
    return table(['模型族', '量', 'Q (1/4)', 'L (1/8)', 'S (1/16)', 'T (1/32)', '半饱和合并 (1/2)'], rows)


def contrasts(results, metric):
    rows = []
    for c in CONTRASTS:
        rows.append([c] + [fmt(r['saturation_contrasts'][metric]['batch2'].get(c)) for r in results.values()])
    return table(['对比（第2批）'] + [NAMES.get(f, f) for f in results], rows)


def recovery(results, metric, bs):
    rows = []
    for fam, r in results.items():
        for g in ('half_pooled',) + LOW:
            rows.append([NAMES.get(fam, fam) if g == 'half_pooled' else '', g] + [fmt(q(r, metric, g, bs, k)) for k in RECOVERY])
    return table(['模型族', '政策', 'Ĝ/τ', 'T̂/τ 近', 'T̂/τ 远', 'Θ̂/τ 近', 'Θ̂/τ 远'], rows)


def tau_reference(results, metric):
    rows = []
    for fam, r in results.items():
        for bs in ('all16', 'batch2'):
            rows.append([NAMES.get(fam, fam) if bs == 'all16' else '', bs] +
                        [fmt(q(r, metric, g, bs, 'tau'), 4) for g in ('Z', 'half_pooled') + LOW])
    return table(['模型族', '世界', 'Z', '半饱和合并', 'Q', 'L', 'S', 'T'], rows)


def time_spillover(results, metric):
    rows = []
    for fam, r in results.items():
        for g in ('half_pooled', 'Q', 'T'):
            rows.append([NAMES.get(fam, fam) if g == 'half_pooled' else '', g,
                         fmt(q(r, metric, g, 'batch2', 'lambda_T_near')), fmt(q(r, metric, g, 'batch2', 'lambda_T_far')),
                         fmt(q(r, metric, g, 'all16', 'lambda_T_near')), fmt(q(r, metric, g, 'all16', 'lambda_T_far'))])
    return table(['模型族', '政策', 'λ_T 近（第2批）', 'λ_T 远（第2批）', 'λ_T 近（16个世界）', 'λ_T 远（16个世界）'], rows)


def checks(results):
    rows = []
    for fam, r in results.items():
        ci = r['composition_identity']['max_residual_by_batch_set']
        tu = r['T_unexposed_strata']['scaled_mae']['batch2']
        rows.append([NAMES.get(fam, fam), r['record_count'], f"{r['max_identity_residual']:.1e}",
                     f"{max(ci.values()):.1e}", fmt(tu.get('ratio_to_tau_T')), r.get('learning_rate')])
    return table(['模型族', '记录数', '恒等式最大残差', '组成恒等式最大残差', 'T 未曝光层变化/τ_T（第2批）', '学习率'], rows)


def covariate(results, metric):
    rows = []
    for fam, r in results.items():
        for g in ('Q', 'L'):
            e = r['bins'][metric][g]['batch2'].get('exposure_mapping_covariate') or {}
            t = e.get('tertiles', {})
            rows.append([NAMES.get(fam, fam) if g == 'Q' else '', g] +
                        [fmt((t.get(k) or {}).get('sigma_far_over_pooled_tau')) for k in ('lower_third', 'middle_third', 'upper_third')] +
                        [fmt((e.get('within_world_slope') or {}).get('over_pooled_tau'))])
    return table(['模型族', '政策', 'σ_far/τ 下三分位', '中三分位', '上三分位', '世界内斜率/τ'], rows)


def bridge(results, metric):
    rows = []
    for fam, r in results.items():
        cb = r['control_bridge'][metric]
        for comp, names in (('Z_vs_Z_py', ('tau', 'sigma_sib', 'DE', 'sigma_T_near', 'sigma_T_far')),
                            ('Q_vs_Q_py', ('tau', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'sigma_T_near', 'sigma_T_far'))):
            m = cb[comp]['mean_over_worlds']
            rows.append([NAMES.get(fam, fam) if comp == 'Z_vs_Z_py' else '', comp, cb[comp]['n_worlds']] +
                        ['; '.join(f"{k} {m[k]['same_date']:+.4f}/{m[k]['previous_year']:+.4f}" for k in names if k in m)])
    return table(['模型族', '比较', '世界数', '同日期/前一年对照（四个世界的平均）'], rows)


def cross(cross_path, metric):
    c = json.loads(Path(cross_path).read_text())
    rows = []
    for pair, d in c['paired_differences'].items():
        a, b = pair.split('-')
        label = f"{NAMES.get(a, a)} − {NAMES.get(b, b)}"
        rows.append([label, 'λ_sib'] + [fmt(d[metric][g]['batch2'].get('lambda_sib')) for g in LOW + ('half_pooled',)])
        rows.append(['', 'λ_far'] + [fmt(d[metric][g]['batch2'].get('lambda_far')) for g in LOW] + ['—'])
        rows.append(['', 'T̂/τ 远（16个世界，半饱和）', fmt(d[metric]['half_pooled']['all16'].get('recovery_T_far')), '', '', '', ''])
    chk = '; '.join(f"{NAMES.get(f, f)} {v['max_relative_point_difference']:.1e}" for f, v in c['consistency_with_family_results'].items())
    return table(['差（前者减后者）', '量', 'Q', 'L', 'S', 'T', '半饱和合并'], rows), chk, hashlib.sha256(Path(cross_path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--families', nargs='+', required=True)
    ap.add_argument('--cross', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    results, shas = {}, {}
    for fam in a.families:
        path = OUT_ROOT / fam / 'RESULT.json'
        results[fam] = json.loads(path.read_text())
        assert results[fam]['family'] == fam and results[fam]['status'] == 'passed_tpami_main_wiki_descriptive_analysis', fam
        shas[fam] = hashlib.sha256(path.read_bytes()).hexdigest()
    m = 'scaled_mae'
    parts = [
        '# TPAMI 主网格（Wikipedia）结果表 v01',
        '',
        f"由 `scripts/tables_tpami_main_wiki_v01.py` 从已存结果生成（{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}），不重新估计。"
        '格式：点估计 [2.5%, 97.5%]，区间是按世界重抽样（10,000 次，SeedSequence [2420474105, 40]）的描述性区间，不是检验；'
        '括号里带 * 的数是因该次抽样中量无定义而丢弃的抽样数。主指标尺度 MAE（lag-7 尺度）。'
        '按冻结的分析计划，σ_sib、σ_far 与饱和度依赖以第2批 8 个世界（world_09..16）为确认性结果，16 个世界合并为次要结果；'
        'τ 的大小由学习率校准决定，只作参考。',
        '',
        '来源：' + '；'.join(f"`evidence/tpami_main_wiki_v01/{f}/RESULT.json` sha256 {s[:16]}…" for f, s in shas.items()),
        '',
        '## 1. 工程核验', '', engineering(results), '',
        '## 2. 记录与恒等式', '', checks(results), '',
        '## 3. 确认性结果：近邻溢出与远处单位（第2批，尺度 MAE）', '',
        'λ_sib = σ_sib/τ（双胞已曝光的未曝光单位），λ_far = σ_far/τ（双胞未曝光的未曝光单位）；括号里是全局饱和度。'
        '半饱和政策下每对都有一个成员曝光，所以没有 λ_far。', '', confirmatory(results, m), '',
        '## 4. 饱和度对比（第2批，尺度 MAE，同一组抽样的配对差）', '', contrasts(results, m), '',
        '## 5. 时间方向溢出', '', time_spillover(results, m), '',
        '## 6. 恢复比例（观察性比较找回的曝光效应份额）', '', '### 16 个世界（次要）', '', recovery(results, m, 'all16'), '',
        '### 第2批', '', recovery(results, m, 'batch2'), '',
        '## 7. τ（参考，不作为发现）', '', tau_reference(results, m), '',
        '## 8. 曝光映射协变量（第2批；双胞未曝光单位与已曝光单位的最大相关，按三分位）', '', covariate(results, m), '',
        '## 9. 敏感性：lag-1 尺度与原始 MAE（第2批）', '', '### lag-1 尺度', '', confirmatory(results, 'scaled_mae_lag1'), '',
        '### 原始 MAE', '', confirmatory(results, 'mae'), '',
        '## 10. 对照桥（world_09..12；同日期对照与前一年对照，尺度 MAE）', '', bridge(results, m), '',
    ]
    cs = {f: r['cross_session_reproduction'] for f, r in results.items() if r.get('cross_session_reproduction')}
    if cs:
        rows = []
        for fam, c in cs.items():
            models, n, bit, pmax, emax = set(), 0, True, 0.0, 0.0
            for w, d in c.items():
                for model, p in d['predictions'].items():
                    models.add(model)
                    n += 1
                    bit &= bool(p.get('bitwise_identical'))
                    pmax = max([pmax] + [p[t]['max_abs_difference'] for t in ('pre', 'post_near', 'post_far') if t in p])
                for groups in d['estimands'].values():
                    for qs in groups.values():
                        emax = max([emax] + [abs(v['difference']) for v in qs.values() if isinstance(v, dict) and v.get('difference') is not None])
            rows.append([NAMES.get(fam, fam), len(c), ', '.join(sorted(models)), n, bit, f'{pmax:.1e}', f'{emax:.1e}'])
        parts += ['## 11. 跨会话复现（Chronos-2：TPAMI 会话与第1块第一次会话）', '',
                  table(['模型族', '世界数', '模型', '比较数', '全部逐位相同', '预测最大绝对差', '估计量最大绝对差'], rows), '']
    if a.cross:
        t, chk, sha = cross(a.cross, m)
        parts += ['## 12. 跨模型族配对差（第2批，同一组抽样）', '',
                  f"来源 `{a.cross.relative_to(ROOT) if a.cross.is_absolute() else a.cross}` sha256 {sha[:16]}…；"
                  f"从 RECORDS.csv 重算的合并点与各族 RESULT.json 的最大相对差：{chk}。", '', t, '']
    a.out.write_text('\n'.join(parts) + '\n', encoding='utf-8')
    print(a.out)


if __name__ == '__main__':
    main()
