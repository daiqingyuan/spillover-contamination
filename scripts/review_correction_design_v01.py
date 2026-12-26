# Public copy (2026-12-23); the original, SHA-256 025f6e0c4f7633ad38ac88dfe80f8ad57b21da7ead10d514bdbb29916aa7a85b, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Algebraic/support and execution-rival review; no model or correction fitting."""
from datetime import datetime,timezone
import hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/CORRECTION_RIVAL_DESIGN_REVIEW_v01.json'
MD=ROOT/'evidence/CORRECTION_RIVAL_DESIGN_REVIEW_v01.md'
INPUTS={}
POLICIES=('C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3')

def require(ok,message):
    if not ok:raise RuntimeError(message)

def read(path):
    b=path.read_bytes();INPUTS[str(path.relative_to(ROOT))]=hashlib.sha256(b).hexdigest();return json.loads(b)

def arrays(path):
    INPUTS[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}

def composition(z):
    pair=z.reshape(32,2);code=2*pair[:,0]+pair[:,1];counts=np.bincount(code,minlength=4)
    require(int(z.sum())==int(counts[1]+counts[2]+2*counts[3]),'Exposure identity')
    require(int(counts[0]-counts[3])==32-int(z.sum()),'n00-n11 identity')
    return dict(exposed_units=int(z.sum()),n00=int(counts[0]),n01=int(counts[1]),n10=int(counts[2]),n11=int(counts[3]),
        canonical_exposed_pair_count=int(32-counts[0]),unit_saturation=float(z.mean()),double_pair_fraction=float(counts[3]/32))

def fixtures():
    # Every observed half-exposure E loss is identical in these two worlds.
    # The C reference differs, so the original Z-vs-C target differs.
    loss=lambda own,twin,p,g:2-.3*own-.2*twin-.1*own*twin+g*(p-.5)
    observed=[]
    for own,twin in [(0,0),(0,1),(1,0),(1,1)]:
        a,b=loss(own,twin,.5,0.),loss(own,twin,.5,.4)
        require(a==b,'Half-exposure observational equivalence');observed.append(a)
    target_a=loss(1,0,.5,0.)-loss(0,0,0.,0.)
    target_b=loss(1,0,.5,.4)-loss(0,0,0.,.4)
    require(abs(target_a+.3)<1e-12 and abs(target_b+.1)<1e-12,'Counterexample target')
    # Feasible, genuinely crossed macro-factor example, with all local states.
    proposed=[];matrix=[]
    for p in (.375,.5):
        for d in (.125,.25):
            pi=[1-2*p+d,p-d,p-d,d];counts=np.array(pi)*8
            require(np.all(counts>0) and np.all(counts==counts.astype(int)) and counts.sum()==8,'Per-family support')
            proposed.append(dict(unit_saturation=p,double_pair_fraction=d,per_family_pair_counts_00_01_10_11=counts.astype(int).tolist()))
            for own,twin in [(0,0),(0,1),(1,0),(1,1)]:matrix.append([1,own,twin,own*twin,p,d,p*d])
    rank=int(np.linalg.matrix_rank(matrix));require(rank==7,'Crossed specified-model rank')
    # Full finite-grid rank still cannot prove an unrestricted extrapolation to C.
    gap=lambda p:3.2*(p-.375)*(p-.5)
    require(gap(.375)==gap(.5)==0 and abs(gap(0.)-.6)<1e-12,'Finite macro grid counterexample')
    return dict(names=['half_saturation_pair_count_identity','same_E_observables_different_C_target','crossed_macro_feasibility','full_specified_model_rank','finite_grid_does_not_identify_arbitrary_global_response'],
        observational_equivalence=dict(E_losses=observed,target_A=target_a,target_B=target_b,reference_C_A=loss(0,0,0.,0.),reference_C_B=loss(0,0,0.,.4)),
        proposed_feasible_macro_grid=proposed,proposed_specified_response_model_rank=rank,
        finite_grid_counterexample_C_difference=gap(0.))

def main():
    require(not OUT.exists() and not MD.exists(),'Preserve prior review')
    baseline=read(ROOT/'evidence/SPILLOVER_CORRECTION_DIAGNOSTIC_BASELINE_v01.json')['sha256']
    for p,h in baseline.items():require(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,'Prior file changed '+p)
    design=read(ROOT/'protocol/spillover_correction_design_v01.json')
    records=[];rank_records=[];duplicate_state_checks=0;execution=[]
    for w in design['worlds']:
        ass=arrays(ROOT/w['dataset_dir']/'assignments.npz');m={('E_original' if k=='original_Z' else k):v for k,v in ass.items()}
        for name,z in m.items():
            c=composition(z);regime='single' if name in ('E_original','E_complement') else 'block' if name.startswith('E_block') else 'panel'
            require(c['exposed_units']==32 and c['n00']==c['n11'],'Fixed-half identity')
            require(c['n11']==dict(single=0,panel=8,block=16)[regime],'Regime composition')
            records.append(dict(world_key=w['world_key'],policy=name,regime=regime,**c))
        for i in range(64):
            matrix=[];panel_codes=[]
            for name,z in m.items():
                c=composition(z);own,twin=int(z[i]),int(z[i^1]);matrix.append([1,own,twin,own*twin,c['double_pair_fraction'],c['unit_saturation']])
                if name.startswith('E_P'):panel_codes.append(2*own+twin)
            A=np.asarray(matrix,dtype=float);r1=int(np.linalg.matrix_rank(A[:,:5]));r2=int(np.linalg.matrix_rank(A))
            require(r1==5 and r2==5,'Unexpected design support/rank')
            require(sorted(panel_codes)==[0,1,2,3],'Panel repetition count');duplicate_state_checks+=1
            rank_records.append((r1,r2))
        run=ROOT/f"evidence/colab_spillover_correction_part{w['part_id']}_completed_v01/scientific"/w['world_key']
        seeds=set();initials=set();schedules=[]
        for name in POLICIES:
            result=read(run/'arms'/name/'result.json');audit=read(run/'arms'/name/'audit.json');cfg=read(run/'arms'/name/'final_model/config.json')
            require(result['status']=='passed' and result['actual_verified_optimizer_updates']==96,'Training incomplete')
            require(result['base_all_state_unchanged'] is True and result['base_initial_state_sha256']==result['base_final_state_sha256'],'Base changed')
            require(audit['events'][0]['fresh_optimizer_state'] is True and audit['events'][0]['initial_state_sha256']==result['base_initial_state_sha256'],'Fresh optimizer/base')
            require(result['configuration']['seed']==w['training_seed'] and audit['metadata']['seed']==w['training_seed'],'Seed changes within comparison')
            require(cfg['dropout_rate']==.1,'Dropout config changed')
            require(result['precision']['exact_bitwise_reproducibility_claimed'] is False
                and result['historical_environment_contract']['bitwise_common_random_numbers_verified'] is False,'Unexpected bitwise claim')
            seeds.add(result['configuration']['seed']);initials.add(result['base_initial_state_sha256'])
            schedules.append([b['fragment_ids'] for b in audit['intended_batches']])
        require(len(seeds)==len(initials)==1 and all(x==schedules[0] for x in schedules),'Within-world seed/base/schedule differ')
        execution.append(dict(world_key=w['world_key'],policies=9,training_seed=w['training_seed'],same_initial_base=True,fresh_optimizers=True,same_fragment_schedule=True,dropout_rate=.1,bitwise_CRN_verified=False,exact_policy_same_seed_replicates=0))
    mapping=read(ROOT/'evidence/CORRECTION_MAPPING_DIAGNOSTIC_v01.json')
    family=read(ROOT/'evidence/CORRECTION_FAMILY_DIAGNOSTIC_v01.json')
    walsh=read(ROOT/'evidence/CORRECTION_MAPPING_WALSH_v01.json')
    f=fixtures()
    summary=dict(status='completed_saved_data_rival_and_design_review',created_utc=datetime.now(timezone.utc).isoformat(),
        prior_frozen_files_preserved=len(baseline),post_hoc_development=True,new_model_execution=False,correction_fitted=False,
        regime_compositions=records,unit_support_rank_checks=len(rank_records),local_plus_linear_paircomposition_rank=5,
        with_constant_half_unit_saturation_rank=5,with_constant_half_unit_saturation_columns=6,
        panel_units_with_exactly_one_observation_per_state=duplicate_state_checks,within_panel_same_state_remote_replicates=0,
        execution_controls=execution,fixtures=f,
        observed_mapping_overall=[{k:row[k] for k in ['G','mean','rms','centered_rms','signed_mean_energy_fraction','prediction_rms','target_crossing_fraction']}
            for row in mapping['pooled_pre_scaled_all_states'] if row['state']=='all'],
        observed_fixed_walsh_modes=walsh['pooled_pre_scaled_all'],
        stage_decisions=['If same-policy same-seed variability is comparable to the original defect, resolve reproducibility/variance before structural attribution.', 'If same-policy noise is small, compare independent same-state assignments within a fixed pair-composition regime.', 'If within-regime instability remains above a prospectively fixed tolerance/noise margin, stop a state-only local mapping; otherwise test cross-composition transport separately.', 'Crossed p,d is an optional hypothesis-driven macro-response experiment, with original-versus-new target declared and C retained for validation.'],
        observed_weekly_scale_attribution=family['focus']['world_03/weekly']['scale_attribution'],
        observed_weekly_means=family['focus']['world_03/weekly']['scaled_mae']['means'],
        conclusions=['All non-C policies expose 32 units but differ in canonical exposed-pair count and pair-state mix.',
            'Observed same-state instability crosses these macro regimes, so it is not an isolated remote-identity contrast.',
            'Counts are exact support facts, not proof of independent information or the learned causal channel.',
            'Reset/base/optimizer/schedule controls reduce gross engineering confounds; no identical-policy repeat measures numerical floor.',
            'Dropout=.1 makes a distinct training-seed axis substantively different from same-seed runtime replication.',
            'E-only arbitrary original-Z-versus-C identification remains impossible without assumptions; known C enables validation.',
            'Within-regime replication diagnoses conditional stability but cannot itself bridge original Z or full-sham C.',
            'A crossed p,d macro grid can separate chosen response terms but cannot identify unrestricted extrapolation to p=0.'],
        input_sha256=INPUTS,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    require('torch' not in sys.modules,'No model runtime permitted')
    with OUT.open('x') as out:json.dump(summary,out,indent=2);out.write('\n')
    report='''# 同状态不稳定的替代解释与下一轮设计审查

2026-11-06（Australia/Perth）。仅复核已保存分配、预测诊断及执行证据；没有训练、推理、拟合校正或修改旧规则。独立基础世界仍为4个。以下是事后机制审查和设计建议，不是因果机制已经识别。

## 已核实的结构混杂

全部非C政策都曝光32/64个单位，但“哪些双胞对得到canonical标签”及双胞状态的总体组成不同：

| 政策组 | 00对 | 01+10对 | 11对 | 含canonical曝光单位的对数 |
|---|---:|---:|---:|---:|
| 原Z/互补 | 0 | 32 | 0 | 32 |
| P0–P3 | 8 | 16 | 8 | 24 |
| B/互补 | 16 | 0 | 16 | 16 |

64份实际E分配均符合这张表。同状态01/10比较的是P与Z，同状态00/11比较的是P与B；所以改变的不只是远端曝光身份，还改变了远端双胞状态组成。32/24/16只是canonical标签覆盖对数，不能自动解释为32/24/16份独立信息：sham未来也共享潜参数、在高G下共享相关创新，canonical/sham混合还改变训练目标协方差。forward的group_ids隔离不排除共享权重与梯度更新的耦合。

固定50%曝光时，必有n00=n11。原Z宏观组成n11=0时不可能同时观测00。为了给某对补00、同时保持总曝光32，必须在其他地方引入11。这个支持缺口不能仅靠多跑同样的原Z世界消除。每个单位在P面板内每种状态只有一次，共512个单位检查均如此；当前没有固定P宏观组成的同状态远端身份重复。

## 数学上能学到什么

把单位局部状态写为x、y，d=n11/32，p为单位曝光比例。当前每单位的设计矩阵[1,x,y,xy,d]均为5/5满秩；加入p=.5这一列后仍只有5/6秩。指定线性d项可以在代数上拟合，并不意味着d是被独立识别的真实机制，也不证明对d=0的00或p=0的C作外推有效。

反例：令L=2−.3x−.2y−.1xy+g(p−.5)。g=0与g=.4在全部半曝光E政策下给出完全相同损失，C却分别为2与1.8，原Z有限参考分别为−.3与−.1。同一套E-only候选不能区分它们。实际C已经观测到，所以本研究可验证偏差；限制是候选在不读取C时不能排除这种全局响应，而不是说拥有C的受控实验无法识别其自身参考。

## 执行替代解释的核对

72个训练模型均从同一冻结底座复制，原底座不变，每次使用新AdamW优化器。同一G单元内9个政策共用训练种子和片段顺序；不是有意给不同政策使用不同随机种子。每模型96次更新完整，两个部分实际GPU均为A100-SXM4-80GB。现有证据不支持把差异解释成少训、权重串接、旧预测误用或不同曝光剂量。

但相同政策没有重复训练，执行也不宣称逐位可重现，GPU数值波动的幅度尚未测量。实际保存模型dropout_rate=.1：同政策同种子重复主要检查运行时/数值变动；同政策不同训练种子会改变dropout与优化轨迹，是另一条随机性轴。两种重复都不是新的独立数据世界。底座重置阻止已学习权重跨政策延续，不能替代数值噪声测量或排除随时间变化的运行影响。

## 与当前新诊断一致的判断

整体同状态损失差RMS在低/高G为0.01559/0.01410，而其有符号总体均值仅约−0.000031/+0.000116。均值平方只占相应均方差的约0.000395%/0.006775%，中心化RMS几乎不变。它主要表现为单位/状态方向异质性，不支持“只差一个统一总偏移”的解释。预测本身也发生差异，不能把现象完全归为MAE取绝对值的显示伪象；这仍不能唯一定位其学习机制。

进一步的固定Walsh分解使用四状态顺序00/01/10/11。若损失只受到线性n11总项加性平移，同状态差应只有(1,−1,−1,1)组成模式。实际这个投影仅占低/高G总能量19.17%/16.51%；own与twin模式合计79.65%/82.17%。因此，“只给损失加一个线性n11修正项”也不足以解释实测同状态差。模式是代数描述，不是识别出的生物/模型因果通道；全局预测变化经过MAE、局部交互、不同P模型身份和优化变化都可能投影到其他模式。不能由此排除所有全局响应。

低G weekly base02的M00平均scaled损失0.861662，小于C的0.867855；因此C−M00为+0.006193，局部校正使原本−0.001126的偏差转为正。raw偏差同为正，固定尺度加权的协方差项只有约0.000023，不能把失败归结为近零分母。这个结果直接定位的是局部对照已改变，训练为何使它改变仍有待辨别。

## 建议的设计顺序

1. 另立小型运行稳定性协议，在完全相同的数据、政策、起点、训练种子、片段顺序、GPU和软件下做独立新运行，检查最终状态与预测差异。不得把它当原批失败重试或挑选较好结果。再单列不同训练种子重复，测量dropout/优化轨迹变动；预先规定覆盖范围、噪声容忍值和重复数。
2. 若运行噪声不足以解释当前幅度，先补固定P组成（每族00/01/10/11各2对）的独立随机分配面板，让同一单位同一状态在相同总体状态组成下出现多次，仅改变远端身份。这样才能分别观察“远端身份变了”和“总体双胞组成变了”。它估计的是固定宏观环境下的稳定性，不能直接证明原Z或全shamC的对照有效。
3. 若确有组成依赖，再用单独冻结的宏观响应实验，把p（单位曝光比例）与d（双曝光对比例）交叉变化，明确允许的响应模型及验证方式。一个精确可行、各族均支持四状态的2×2例子为p∈{.375,.5}、d∈{.125,.25}，每族8对的00/01/10/11计数依次为(3,2,2,1)、(4,1,1,2)、(1,3,3,1)、(2,2,2,2)。这只是设计可行性例子，不是已冻结的下轮规模。

该2×2对[1,x,y,xy,p,d,pd]的指定模型提供7/7秩，但有限p点不能识别任意p响应：3.2(p−.375)(p−.5)在所有这些E点为0，在C处仍为.6。线性、平滑性、局部性等必须是明示假设，不能凭满秩图表或新拟合误差下降视为已证实。

各阶段应预先写明继续/停止规则：若同政策同种子波动已与原不稳定幅度相当，先解决可重现性或重新定义方差目标，不把原差异当作远端外溢的唯一证据；若噪声较小，才进入固定组成内的远端身份重复。若固定组成、同状态差仍超过预先设定的容忍值及噪声余量，停止仅靠双胞状态的局部映射；若趋于稳定，再单独检验跨组成迁移。不同训练种子改变dropout轨迹的结果应单列，不能混成新增独立世界。新协议可以在这些分支后停止，不需预先无条件跑完整宏观面板。

## 估计对象不能悄悄更换

保留原目标delta_Z=U_Z−C时，新面板只增加机制诊断和假设检验；不能改用P政策自身参考后，把更好的数字称作修复了原Z审计。若改研究固定p,d下的条件随机政策对比，应明确改名为另一有限政策估计对象：固定总量时单单位翻转往往伴随远端补偿，不能声称其他单位完全不变的孤立直接效应。即使同状态稳定，p=.5的局部00也不因此等同p=0的C。

本轮最有信息价值的下一步是区分运行/优化随机性、固定组成内的身份影响和跨组成响应。直接扩大固定50%政策的基础世界数可以提高描述精度，不能补齐这个支持与识别缺口。本文只讨论设计。

来源：[结构与执行核对JSON](CORRECTION_RIVAL_DESIGN_REVIEW_v01.json)、[同状态诊断](CORRECTION_MAPPING_DIAGNOSTIC_v01.json)、[分族诊断](CORRECTION_FAMILY_DIAGNOSTIC_v01.json)、[Walsh分解](CORRECTION_MAPPING_WALSH_v01.json)、[冻结设计](../protocol/spillover_correction_design_v01.json)、[完整结果](SPILLOVER_CORRECTION_COMBINED_RESULT_v01.md)。
'''
    with MD.open('x') as out:out.write(report)
    print(json.dumps({k:summary[k] for k in ['status','prior_frozen_files_preserved','unit_support_rank_checks','local_plus_linear_paircomposition_rank','with_constant_half_unit_saturation_rank','panel_units_with_exactly_one_observation_per_state','within_panel_same_state_remote_replicates','new_model_execution']},indent=2))

if __name__=='__main__':main()
