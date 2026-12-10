
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE/'runs/duet_fra_smoke_20261118'


def main():
    assert json.loads((RUN/'independent_verification.json').read_text(encoding='utf-8'))['status']=='passed'
    cfg = json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    provenance = json.loads((RUN/'provenance.json').read_text(encoding='utf-8'))
    prediction = pd.read_csv(RUN/'predictions.csv')
    fields = ['country','information_sets','data_directory','quality','seed','device','torch_threads',
              'batch_size','max_epochs','early_stopping_patience','learning_rate','weight_decay',
              'gradient_clip_norm','development_max_samples']
    comparison_parts = []
    previous_runs = [HERE/'runs/timexer_fra_smoke_20261118',HERE/'runs/itransformer_fra_smoke_20261118']
    for previous in previous_runs:
        pcfg = json.loads((previous/'config.json').read_text(encoding='utf-8'))
        pprov = json.loads((previous/'provenance.json').read_text(encoding='utf-8'))
        for key in fields:
            assert cfg[key]==pcfg[key]
        assert provenance['data']==pprov['data']
        for record in pprov['code']:
            assert hashlib.sha256((HERE/record['path']).read_bytes()).hexdigest()==record['sha256']
        ppred = pd.read_csv(previous/'predictions.csv')
        keys = ['split','information_set','sample_id']
        a = prediction[prediction.information_set.isin(['L','C'])].sort_values(keys).reset_index(drop=True)
        b = ppred[ppred.information_set.isin(['L','C'])].sort_values(keys).reset_index(drop=True)
        assert a[keys].equals(b[keys])
        for key in ['target_date','cutoff_date','history_start','issue_time_utc']:
            assert a[key].equals(b[key])
        assert np.array_equal(a.y_true,b.y_true)
        pmetrics = pd.read_csv(previous/'metrics.csv')
        comparison_parts.append(pmetrics[pmetrics.information_set.isin(['L','C'])])
        for model in ['latest','weekly']:
            a = prediction[prediction.model.eq(model)].sort_values(['split','sample_id'])
            b = ppred[ppred.model.eq(model)].sort_values(['split','sample_id'])
            assert np.array_equal(a.y_pred,b.y_pred)
    comparison_parts.append(pd.read_csv(RUN/'metrics.csv'))
    comparison = pd.concat(comparison_parts,ignore_index=True)
    comparison.to_csv(RUN/'paired_smoke_comparison.csv',index=False,encoding='utf-8-sig')
    scope = dict(same_data_hashes_dates_labels_cutoffs_and_baselines=True,
                 same_common_rules=fields, same_primary_target_loss='training-label standardized MAE',
                 native_auxiliary_difference='DUET retains original load/importance CV-squared loss with coefficient 1',
                 evaluation_difference='DUET retains Gumbel mask sampling with one fixed seeded draw per sample',
                 previous_model_code_hashes_unchanged=True, formal_model_ranking=False,
                 scope='France, five epochs, training seed11, development first30days; no2024')
    (RUN/'comparison_scope.json').write_text(json.dumps(scope,ensure_ascii=False,indent=2),encoding='utf-8')
    table = ['| 方法 | 2022验证MAE：361日 | 2023开发样例MAE：30日 |','| --- | ---: | ---: |']
    labels = [('latest','baseline','最近可用值'),('weekly','baseline','同星期历史值'),
              ('TimeXer_adapted','L','TimeXer本地L'),('TimeXer_adapted','C','TimeXer跨境C'),
              ('iTransformer_adapted','L','iTransformer本地L'),('iTransformer_adapted','C','iTransformer跨境C'),
              ('DUET_adapted','L','DUET本地L'),('DUET_adapted','C','DUET跨境C')]
    for model,group,label in labels:
        v = comparison[(comparison.model==model)&(comparison.information_set==group)].set_index('split')
        table.append(f'| {label} | {v.loc["validation","mae"]:.4f} | {v.loc["development","mae"]:.4f} |')
    training = pd.read_csv(RUN/'training_summary.csv').set_index('group')
    reload = json.loads((RUN/'reload_verification.json').read_text(encoding='utf-8'))
    report = f'''# 法国DUET小样例报告

日期：2026年11月18日。状态：法国L/C短训练、权重保存、新进程重载和独立评分核验通过。未开展正式排名或2024评价。

## 本次运行

原作者固定提交`dcc6e6780a9138731b64b9b5398a94a1d97033f0`，973份原文件与MIT许可证完整保留且校验一致。通过外部适配器加载DUET核心，未改原模型/层文件，未安装无关benchmark框架依赖。

与此前两模型相同，训练1061个法国样本，验证为2022年361日，开发样例仅2023-01-01至2023-01-30。历史28日、截止D−2，只监督第二步D日的本国CI，使用相同的目标日历线性分支和尺度换算。两个模型加两个基准共保存1564条逐日预测。

## 实际结果

MAE单位kg CO2/MWh，越低越好。两列评价年份与日期范围不同，应分别阅读。

{chr(10).join(table)}

本次DUET验证期C低于L；开发30日C略高于L，且两组均未超过最近可用值。方向在两个时期不一致。结果完整保留，未据此改变参数、评分日期或主要指标。小样例不能证明跨境信息有效/无效，也不能选出论文最优模型。

当前C同时加入邻国CI和物理流，仍需N/F组才能拆分物理流的独立增量。完整RMSE见metrics.csv，判断以预定MAE为主。

## 训练与评价差异说明

共同设置为CPU4线程、batch32、学习率0.001、AdamW、种子11、最多5轮。DUET取2个专家、top-k1、路由隐藏32、模型隐藏32、1层4头、移动平均核7。

DUET原生训练还包含importance/load的变异系数平方均衡损失，固定作者系数1直接相加，未静默删去。日志分别保留主要标准化MAE、辅助损失及总损失；独立核验总损失等于两项之和。检查点仍按验证原单位MAE选择。

原通道掩码在eval仍进行Gumbel采样。本轮外部适配器逐样本固定评价种子11，保留一次原生采样，同时保护并恢复全局CPU随机数状态。通过了重复预测、批次顺序/大小检查，未改成软掩码或概率阈值。这使评价耗时较高；正式实验还需核查采样种子/重复采样敏感性。

| 项目 | 本地L | 跨境C |
| --- | ---: | ---: |
| 原始数值变量 | 13 | 23 |
| 历史输入通道 | 32 | 52 |
| 可训练参数 | {int(training.loc['L','trainable_parameters'])} | {int(training.loc['C','trainable_parameters'])} |
| 完成轮次 | {int(training.loc['L','epochs_completed'])} | {int(training.loc['C','epochs_completed'])} |
| 验证最优轮次 | {int(training.loc['L','best_epoch'])} | {int(training.loc['C','best_epoch'])} |
| 训练及逐轮验证循环秒数，不含启动等 | {training.loc['L','training_seconds']:.3f} | {training.loc['C','training_seconds']:.3f} |

两组差40个参数来自原生逐通道RevIN仿射参数，已如实记录。时间不能直接解释为纯训练速度差，因为DUET采用逐样本固定采样评价。

## 核验与交付

- 6项适配检查通过：目标步/通道/尺度、原生辅助损失梯度、真实参数反向训练、原输入不变、评价重复与批次/RNG不变性、目标日历与样本/源码校验，部分合并在同一检查中。
- 新进程重载1564条预测，最大绝对差{reload['max_absolute_difference']:.3g}，在1e-5阈值内。
- 日期、标签、D−7周基准、检查点、全部MAE/RMSE、辅助损失日志和源码/数据校验通过独立核验。
- 与TimeXer、iTransformer的数据哈希、日期、标签、截止日、基准及共同训练预算一致。损失和推理差异记录在comparison_scope.json，没有把它们描述成完全相同的算法设置。
- 原作者代码与原始窗口未改，前两模型代码校验值保持一致。日志、权重、预测、配置与来源完整保存。

运行命令见项目README_DUET法国小样例.md，适配细节见DUET_ADAPTATION.md。正式多国、多信息组、多种子实验仍未执行；本文问题二的可靠性调权也未在本轮训练。

下一项候选为MSGNet法国L/C小样例。用户亲自复跑可以后续集中安排，不影响模型接入推进。
'''
    (RUN/'法国DUET小样例报告.md').write_text(report,encoding='utf-8')
    files = set()
    for root in ['data/windows_28d_v1','upstream/DUET','runs/duet_fra_smoke_20261118']:
        files.update(p for p in (HERE/root).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    selected = ['README_先看这里.md','README_DUET法国小样例.md','DUET_ADAPTATION.md','CHANGELOG.md',
                'duet_adapter.py','duet_experiment.py','run_duet_smoke.py','predict_duet.py','verify_duet_run.py',
                'fetch_duet.py','package_duet_smoke.py','daily_forecast_common.py','load_windows.py',
                'check_environment.py','setup_environment.ps1','requirements-cpu.txt','requirements.txt','requirements-lock.txt',
                'configs/smoke/duet_fra.json','tests/test_duet_adapter.py','upstream/duet_source.json',
                'reports/duet_adapter_tests_20261118.log','reports/duet_fra_smoke_20261118.log',
                'reports/duet_run_verification_20261118.log']
    files.update(HERE/name for name in selected)
    files.update((HERE/'upstream').glob('DUET_*.zip'))
    for previous in previous_runs:
        for name in ['config.json','metrics.csv','provenance.json','training_summary.csv']:
            files.add(previous/name)
    destination = HERE/'deliverables/法国DUET小样例_代码数据模型结果_20261118.zip'
    assert not destination.exists(),'Refusing to replace an existing delivery'
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            relative = path.relative_to(HERE)
            assert '.venv' not in relative.parts and '.cache' not in relative.parts
            bundle.write(path,relative.as_posix())
    with zipfile.ZipFile(destination) as bundle:
        assert bundle.testzip() is None
        count = len(bundle.namelist())
    record = dict(archive=destination.name,files=count,bytes=destination.stat().st_size,
                  sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),crc_passed=True,
                  no_environment_or_api_secrets=True)
    (HERE/'deliverables/法国DUET小样例_交付校验.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(record,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
