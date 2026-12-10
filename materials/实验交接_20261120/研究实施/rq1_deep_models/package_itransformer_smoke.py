
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE/'runs/itransformer_fra_smoke_20261118'
PREVIOUS = HERE/'runs/timexer_fra_smoke_20261118'


def main():
    verification = json.loads((RUN/'independent_verification.json').read_text(encoding='utf-8'))
    assert verification['status'] == 'passed'
    current_cfg = json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    previous_cfg = json.loads((PREVIOUS/'config.json').read_text(encoding='utf-8'))
    shared = ['country', 'information_sets', 'data_directory', 'quality', 'seed', 'device',
              'torch_threads', 'batch_size', 'max_epochs', 'early_stopping_patience',
              'learning_rate', 'weight_decay', 'gradient_clip_norm', 'loss', 'development_max_samples']
    for field in shared:
        assert current_cfg[field] == previous_cfg[field]
    current_prov = json.loads((RUN/'provenance.json').read_text(encoding='utf-8'))
    previous_prov = json.loads((PREVIOUS/'provenance.json').read_text(encoding='utf-8'))
    assert current_prov['data'] == previous_prov['data']
    for record in previous_prov['code']:
        assert hashlib.sha256((HERE/record['path']).read_bytes()).hexdigest() == record['sha256']
    pnew = pd.read_csv(RUN/'predictions.csv')
    pold = pd.read_csv(PREVIOUS/'predictions.csv')
    key = ['split', 'information_set', 'sample_id']
    a = pnew[pnew.information_set.isin(['L','C'])].sort_values(key).reset_index(drop=True)
    b = pold[pold.information_set.isin(['L','C'])].sort_values(key).reset_index(drop=True)
    assert a[key].equals(b[key])
    for field in ['target_date', 'cutoff_date', 'history_start', 'issue_time_utc']:
        assert a[field].equals(b[field])
    assert np.array_equal(a.y_true.to_numpy(),b.y_true.to_numpy())
    baseline_new = pnew[pnew.information_set.eq('baseline')].sort_values(['model', 'split', 'sample_id']).reset_index(drop=True)
    baseline_old = pold[pold.information_set.eq('baseline')].sort_values(['model', 'split', 'sample_id']).reset_index(drop=True)
    assert np.array_equal(baseline_new.y_pred,baseline_old.y_pred)
    current_metrics = pd.read_csv(RUN/'metrics.csv')
    old_metrics = pd.read_csv(PREVIOUS/'metrics.csv')
    comparison = pd.concat([old_metrics[old_metrics.information_set.isin(['L','C'])], current_metrics], ignore_index=True)
    comparison.to_csv(RUN/'paired_smoke_comparison.csv',index=False,encoding='utf-8-sig')
    scope = dict(same_data_hashes=True, same_target_dates_labels_and_cutoffs=True,
                 same_baseline_values=True, same_training_and_evaluation_rules=shared,
                 previous_timexer_code_hashes_unchanged=True,
                 inference='Fixed 5-epoch single-seed France smoke runs only; not a formal best-model ranking')
    (RUN/'comparison_scope.json').write_text(json.dumps(scope,ensure_ascii=False,indent=2),encoding='utf-8')
    table = ['| 方法 | 2022验证MAE：361日 | 2023开发样例MAE：30日 |', '| --- | ---: | ---: |']
    labels = [('latest','baseline','最近可用值'),('weekly','baseline','同星期历史值'),
              ('TimeXer_adapted','L','TimeXer本地L'),('TimeXer_adapted','C','TimeXer跨境C'),
              ('iTransformer_adapted','L','iTransformer本地L'),('iTransformer_adapted','C','iTransformer跨境C')]
    for model,group,label in labels:
        values = comparison[(comparison.model==model)&(comparison.information_set==group)].set_index('split')
        table.append(f'| {label} | {values.loc["validation","mae"]:.4f} | {values.loc["development","mae"]:.4f} |')
    train = pd.read_csv(RUN/'training_summary.csv').set_index('group')
    reload = json.loads((RUN/'reload_verification.json').read_text(encoding='utf-8'))
    report = f'''# 法国iTransformer小样例报告

执行日期：2026年11月18日。状态：法国L/C短训练、保存权重、新进程重载、评分与日期独立核验均通过。用户后续亲自复跑TimeXer不影响本轮执行。

## 任务与范围

原作者仓库固定提交`c2426e68ca13f74aaec08045c5c724d8ad328124`，105个原文件及MIT许可证完整保留，未修改。外部日度适配使用28日历史，截止D−2，只监督模型第二步、本地CI最后通道；目标日历分支与尺度换算均与TimeXer规则一致。

两组各训练1061个样本，使用2022年361个验证样本选择保存权重。开发仅2023-01-01至2023-01-30，共30个目标日。两模型、两基准合计1564条逐日预测。一个种子11、最多5轮、无追加调参；2024没有预测或评分。

## 小样例结果与相同日期对照

MAE单位kg CO2/MWh，越低越好。两列年份与日期范围不同，应分别阅读。

{chr(10).join(table)}

本次iTransformer跨境C的MAE低于本地L，验证期和开发样例方向一致；但开发样例两组仍未超过最近可用值。TimeXer本轮短训的L/C方向不同，这提示后续需要在正式预算下检验不同模型如何利用跨境信息，不能据此认定模型依赖性已经得到统计证明。

当前C同时加入邻国CI和方向物理流，尚不能拆分物理流的独立价值。没有做置信区间、显著性或正式最优模型判断。

## 训练记录

| 项目 | 本地L | 跨境C |
| --- | ---: | ---: |
| 原始数值变量 | 13 | 23 |
| 历史输入通道 | 32 | 52 |
| 可训练参数 | {int(train.loc['L','trainable_parameters'])} | {int(train.loc['C','trainable_parameters'])} |
| 完成训练轮次 | {int(train.loc['L','epochs_completed'])} | {int(train.loc['C','epochs_completed'])} |
| 验证最优轮次 | {int(train.loc['L','best_epoch'])} | {int(train.loc['C','best_epoch'])} |
| 训练循环秒数，不含启动等 | {train.loc['L','training_seconds']:.3f} | {train.loc['C','training_seconds']:.3f} |

统一隐藏32、1层、4头、前馈64、学习率0.001、batch32、CPU4线程。iTransformer没有TimeXer的时间分段结构，参数量也不同；这些是模型结构差异，不强行改成相同参数量。

## 验收与代码记录

- 5项接入检查通过，覆盖正确日期步、目标通道、尺度、已知日历、真实参数反向训练、邻国扰动能影响输出和来源不变。
- 首次输入梯度检查发现原代码就地归一化的限制，保留失败日志；改为与任务相符的参数梯度和输入扰动检查，未改作者代码或训练规则。详见`ITRANSFORMER_ADAPTATION.md`。
- 保存模型后在新Python进程重建预测，1564条记录均对应相同日期，最大数值差{reload['max_absolute_difference']:.3g}，在1e-5阈值内。
- 全部保存MAE和RMSE独立重算一致，标签、截止日、基准、检查点、代码和数据校验均通过。
- 与TimeXer的数据哈希、目标日期、标签、截止日、基准及训练规则核对一致；原TimeXer代码校验值未变。对照表为`paired_smoke_comparison.csv`，核对范围为`comparison_scope.json`。

## 保存与运行

`L`与`C`分别保存`best_state.pt`、`model_spec.json`、`training_history.csv`和`training_summary.json`。运行根目录保存配置、环境、来源、逐日预测、指标和独立核验。VS Code运行命令见项目`README_iTransformer法国小样例.md`。

当前仅两个候选主干的小样例完成。下一步可继续DUET与MSGNet，再开展三国L/N/F/C、统一调参预算、多训练种子和完整开发年度的正式比较。日界线与历史发布版本仍采用此前约定的回溯假设。
'''
    (RUN/'法国iTransformer小样例报告.md').write_text(report,encoding='utf-8')
    files = set()
    for name in ['data/windows_28d_v1','upstream/iTransformer','runs/itransformer_fra_smoke_20261118']:
        files.update(p for p in (HERE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    selected = ['README_先看这里.md','README_iTransformer法国小样例.md','ITRANSFORMER_ADAPTATION.md','CHANGELOG.md',
                'daily_forecast_common.py','itransformer_adapter.py','itransformer_experiment.py',
                'run_itransformer_smoke.py','predict_itransformer.py','verify_itransformer_run.py',
                'package_itransformer_smoke.py','fetch_itransformer.py','load_windows.py',
                'check_environment.py','setup_environment.ps1','requirements-cpu.txt','requirements.txt','requirements-lock.txt',
                'configs/smoke/itransformer_fra.json','configs/smoke/timexer_fra.json',
                'tests/test_itransformer_adapter.py','upstream/itransformer_source.json',
                'reports/itransformer_adapter_tests_20261118.log',
                'reports/itransformer_adapter_tests_initial_input_gradient_20261118.log',
                'reports/itransformer_fra_smoke_20261118.log','reports/itransformer_run_verification_20261118.log',
                'reports/itransformer_entry_generation.json']
    files.update(HERE/name for name in selected)
    files.update((HERE/'upstream').glob('iTransformer_*.zip'))
    for name in ['metrics.csv','config.json','provenance.json','training_summary.csv']:
        files.add(PREVIOUS/name)
    destination = HERE/'deliverables/法国iTransformer小样例_代码数据模型结果_20261118.zip'
    assert not destination.exists(), 'Refusing to replace previous delivery'
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            relative = path.relative_to(HERE)
            assert '.venv' not in relative.parts and '.cache' not in relative.parts
            archive.write(path,relative.as_posix())
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        n = len(archive.namelist())
    result = dict(archive=destination.name, files=n, bytes=destination.stat().st_size,
                  sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  crc_passed=True,no_environment_or_api_secrets=True)
    (HERE/'deliverables/法国iTransformer小样例_交付校验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
