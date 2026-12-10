
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE/'runs/timexer_fra_smoke_20261118'


def main():
    checked = json.loads((RUN/'independent_verification.json').read_text(encoding='utf-8'))
    assert checked['status'] == 'passed'
    metrics = pd.read_csv(RUN/'metrics.csv')
    train = pd.read_csv(RUN/'training_summary.csv').set_index('group')
    table = ['| 方法 | 2022验证MAE：361日 | 2023开发样例MAE：30日 |', '| --- | ---: | ---: |']
    for model, group, label in [('latest','baseline','最近可用值'), ('weekly','baseline','同星期历史值'),
                               ('TimeXer_adapted','L','TimeXer日度适配版：本地L'),
                               ('TimeXer_adapted','C','TimeXer日度适配版：跨境组合C')]:
        selected = metrics[(metrics.model == model) & (metrics.information_set == group)].set_index('split')
        table.append(f'| {label} | {selected.loc["validation", "mae"]:.4f} | {selected.loc["development", "mae"]:.4f} |')
    reload = json.loads((RUN/'reload_verification.json').read_text(encoding='utf-8'))
    report = f'''# 法国TimeXer小样例报告

执行日期：2026年11月18日。状态：两组短训练与独立重载、评分核验均已完成。本轮用于检查工程流程，未开展正式模型排名或2024年度评价。

## 完成了什么

使用原作者仓库固定提交`76011909357972bd55a27adba2e1be994d81b327`，完整保留92份原文件，外部适配代码另存。接入法国本地L组、跨境组合C组，各训练5轮；训练1061个样本、2022年验证361个样本，按验证MAE选择保存权重。开发样例为2023-01-01至2023-01-30的30个目标日，两个模型及两个简单基准共保存1564条预测。

主干使用外生变量TimeXer；目标为日平均消费侧参考CI。历史输入截止D−2，原模型设置两步输出，只对第二步D日计算损失，不给解码器真实未来观测。另接入提前已知的目标日历线性分支，并正确换算历史输入尺度、标签尺度与原单位。详见项目`TIMEXER_ADAPTATION.md`。

## 这次的数字

MAE单位为kg CO2/MWh，越低越好。两列评价日期不同，分别阅读，不把2022与2023列的变化当作模型改进幅度。

{chr(10).join(table)}

本次短训练中C组未超过L组；开发样例中L/C均未超过最近可用值。这些结果原样保存，没有为追求正向结果追加调参。只有一个国家、一个种子、最多5轮和30个开发目标日，不能据此认定跨境信息总体无效，也不能认定TimeXer优于或劣于所有候选方法。

## 模型与训练保存情况

| 项目 | 本地L | 跨境C |
| --- | ---: | ---: |
| 原始数值变量 | 13 | 23 |
| 拼接后历史输入通道 | 32 | 52 |
| 可训练参数 | {int(train.loc['L','trainable_parameters'])} | {int(train.loc['C','trainable_parameters'])} |
| 完成训练轮次 | {int(train.loc['L','epochs_completed'])} | {int(train.loc['C','epochs_completed'])} |
| 验证期选择的检查点轮次 | {int(train.loc['L','best_epoch'])} | {int(train.loc['C','best_epoch'])} |
| 训练循环秒数，不含导入等 | {train.loc['L','training_seconds']:.3f} | {train.loc['C','training_seconds']:.3f} |

两组采用相同隐藏维度32、1层、4头、7日分段、batch32、学习率0.001、种子11和CPU 4线程。目标日历另外有6个已知特征。参数量相同源于该TimeXer主干在单目标模式下共享外部变量嵌入，并不表示所有其他模型加入变量后也会保持参数量相同。

L与C的`best_state.pt`、`model_spec.json`、`training_history.csv`和`training_summary.json`分别保存在各自目录。训练历史保留每一轮，不仅保留最优轮。

## 验收证据

- 5项模型适配检查通过：第二步日期和尺度、目标日历通路、真实主干前向与反向、输入未改写、周基准D−7及原文件校验（其中相关不变量合并在同一测试中）。
- 另起Python进程，从保存的权重重建模型并生成同一批1564条预测；原数组与重载文件的最大绝对差为{reload['max_absolute_difference']:.3g}，在1e-5阈值内。两份保存CSV数值重算比较为一致。
- 所有MAE和RMSE均从保存的逐日预测独立重算，与`metrics.csv`一致。
- 预测目标日、输入截止日、标签、训练选权重规则、模型文件与代码校验值核对通过。
- 作者文件与窗口数据保持原样；2024没有预测或评分。

## 如何给老师汇报

已把TimeXer原作者实现接入法国消费侧碳强度的日度预测流程，完成本地与跨境两组短训练，并跑通模型保存、独立重载、逐日预测和评价。当前短训结果尚未体现跨境增量，完整结果和代码已保留。下一步按共同预算开展充分训练、多种子及N/F信息消融，再判断模型精度与跨境信息价值。

这里的“充分训练”仍按验证期早停和预定预算实施，不以跑到跨境组获胜为停止条件。暂不把本轮小样例写成论文有效性结论。

## 下一步与限制

先由用户在VS Code按`README_TimeXer法国小样例.md`复跑一次并读懂配置、日期与目标列，再进入正式开发比较。后续仍需N/F信息组、其他国家和主干、多训练种子、完整2023开发期及冻结后的2024年度评价。日界线、历史发布版本和缺失输入的既有数据口径限制继续保留。
'''
    (RUN/'法国TimeXer小样例报告.md').write_text(report, encoding='utf-8')
    files = set()
    roots = ['data/windows_28d_v1', 'upstream/TimeXer', 'runs/timexer_fra_smoke_20261118']
    for root in roots:
        for path in (HERE/root).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                files.add(path)
    names = ['README_先看这里.md', 'README_TimeXer法国小样例.md', 'TIMEXER_ADAPTATION.md', 'CHANGELOG.md',
             'fetch_timexer.py', 'timexer_adapter.py', 'timexer_experiment.py', 'run_timexer_smoke.py',
             'predict_timexer.py', 'verify_timexer_run.py', 'package_timexer_smoke.py',
             'load_windows.py', 'build_windows.py', 'verify_windows.py', 'package_windows.py',
             'requirements-cpu.txt', 'requirements.txt', 'requirements-lock.txt',
             'setup_environment.ps1', 'check_environment.py', 'configs/smoke/timexer_fra.json',
             'configs/windows_28d_v1.json', 'tests/test_timexer_adapter.py', 'tests/test_window_contract.py',
             'reports/timexer_adapter_tests_20261118.log', 'reports/timexer_fra_smoke_20261118.log',
             'reports/timexer_run_verification_20261118.log', 'upstream/timexer_source.json']
    files.update(HERE/name for name in names)
    files.update((HERE/'upstream').glob('TimeXer_*.zip'))
    destination = HERE/'deliverables/法国TimeXer小样例_代码数据模型结果_20261118.zip'
    assert not destination.exists(), 'Refusing to replace previous delivery'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            relative = path.relative_to(HERE)
            assert '.venv' not in relative.parts and '.cache' not in relative.parts
            archive.write(path, relative.as_posix())
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        count = len(archive.namelist())
    result = dict(archive=destination.name, files=count, bytes=destination.stat().st_size,
                  sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                  archive_crc_passed=True, no_environment_or_api_secrets=True)
    (HERE/'deliverables/法国TimeXer小样例_交付校验.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
