
from pathlib import Path
import hashlib
import json
import zipfile

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data/windows_28d_v1'


def main():
    build = json.loads((DATA / 'build_verification.json').read_text(encoding='utf-8'))
    verify = json.loads((DATA / 'independent_verification.json').read_text(encoding='utf-8'))
    assert verify['status'] == 'passed'
    stats = pd.read_csv(DATA / 'dataset_summary.csv')
    per_group = stats.drop_duplicates(['country', 'information_set'])
    table = ['| 国家 | L本地 | N加邻国CI | F加物理流 | C两者都加 |', '| --- | ---: | ---: | ---: | ---: |']
    for country, name in [('FRA', '法国'), ('DEU', '德国'), ('BEL', '比利时')]:
        counts = per_group[per_group.country.eq(country)].set_index('information_set').numeric_features
        table.append('| ' + name + ' | ' + ' | '.join(str(int(counts[g])) for g in 'LNFC') + ' |')
    report = f'''# 三国28日历史窗口验收报告

状态：已完成建窗，独立核验通过。未训练预测模型，未生成预测精度结果。版本：{build['version']}。

## 本次产物

法国、德国、比利时各1785个国家—目标日样本，总计5355个。每个国家均保存L/N/F/C四组输入，共12份NPZ文件。四组是同一批样本的不同信息版本，不能相加当成新增独立样本。

| 部分 | 目标日范围 | 每国样本 | 三国合计 |
| --- | --- | ---: | ---: |
| 训练 | 2019-02-01—2021-12-27 | 1061 | 3183 |
| 验证 | 2022-01-01—2022-12-27 | 361 | 1083 |
| 开发 | 2023-01-01—2023-12-29 | 363 | 1089 |
| 合计 | — | 1785 | 5355 |

沿用已有划分的边界间隔，没有因输入缺失删除样本。每个国家按训练期实际有报告的发电类别纳入变量：法国11类、德国17类、比利时11类。被排除的21个国家—发电类别列在`excluded_training_empty_generation.csv`。法国海上风电训练期全空，即使后来有报告也不反向纳入本版。

## 共同窗口与日期

目标日为D，发布时间为D−1日18:00 UTC，历史输入从D−29日至D−2日，包含28个连续日。源日按已有日表的UTC聚合口径对齐；CI日界线和历史首次发布时间未完全认证，这是回溯评价的可用性假设，不是已经验证的实时业务回测。

例如，预测2023-06-10：发布于2023-06-09 18:00 UTC，输入为2023-05-12至2023-06-08，共28天；2023-06-09不作为历史输入。

独立核对了全部5355个样本的日期、12份数组中{verify['raw_window_cells_checked']:,}个原值单元及其缺失掩码、标签和标准化值。重复窗口中的单元不是独立观测数。另提供30条可读的独立日期抽查，包含训练/验证边界、跨年、闰日和特殊质量日期。

| 项目 | 核对结果 |
| --- | --- |
| 全部窗口恰好28天、逐日连续、最后输入为D−2 | 通过 |
| L/N/F/C同国家目标日与标签一致 | 通过 |
| 日值对应完整24个UTC小时 | 与已有小时计数核对通过 |
| 方向流与既有邻国配置、日表一致 | 通过 |
| 原始未知值仍为NaN，真实已报告零仍为有效零 | 通过 |
| 训练/验证边界标签可用性检查 | 在既定D−2假设下通过 |
| 177份上游文件、已有日表和新数据负载校验值 | 匹配 |
| 2024建窗、训练或评分 | 均未执行 |

本次复用已审计的日表，并核对上游文件身份与小时完整性记录；没有重做全部XML的小时积分。

## 变量数与数据形状

下表是原始数值变量数，不含缺失掩码和日历；共同的是日期、窗口与处理规则，不要求三个国家列数相同。

{chr(10).join(table)}

L=本地历史CI、负荷、选定发电类别；N=L加邻国历史CI；F=L加流入目标国的方向物理流；C=L加两者。这里的N/F实验组与官方FLAG中的N/F是两套不同含义。

例：法国C组训练数组为`(1061, 28, 23)`，依次表示样本数、历史天数、数值变量数。原始值、可用性掩码和标准化值分开保存；历史和目标日历也单独保存。本地CI固定放在数值数组最后一列，方便后续适配TimeXer。

## 缺失处理与训练期统计量

原始窗口保留NaN；`available_mask=1`仅表示官方文件或已有日表给出了非空日值，不表示直接实测，也不等于N标记。模型计算占位使用本国该变量训练历史日的有限值中位数，标准化使用有限值均值和总体标准差；常数变量的尺度设为1。占位即使数值等于0，也不被解释成物理零。

预处理只使用训练窗口覆盖的1088个不重复历史日：2019-01-03至2021-12-25。重叠窗口没有被重复计入统计权重。目标缩放仅使用1061个训练标签。验证和开发期不参与拟合，L/N/F/C共享同一变量的统计量。

自然缺失保留，未添加人为缺失。尤其法国每个本地窗口都包含至少一个未报告单元，因此不能称为“完全无缺失的正常数据”。这一步没有删除这些窗口，逐变量覆盖与逐组缺失量均已记录。

## 质量记录：1个开发目标F，10条历史CI来源F

德国2023-05-28的官方目标为238.0549813 kg CO2/MWh，标记F。保留原值，不删除、不重算、不再插值。训练和验证标签均为N，开发期德国有362个N和1个F；法国、比利时开发目标各363个N。N也不意味着碳强度为直接物理实测值。

涉及13个国家的2019—2023 CI来源中，共有10条F记录，已列入`ci_F_source_records_audit_only.csv`，受影响的历史窗口另存审计表。历史来源值按既有最终版本保留，FLAG不进入预测输入。

数据包含两种仅用于离线质量筛选的标记：`target_is_N`和`all_three_targets_N`。后者要求同一目标日三个国家标签全部为N。使用共同N日期时，三国开发样本均为362个。当前默认加载全部标签，未在此步替正式实验改变主评分样本；评分阶段应统一锁定全标签或N标签规则，并报告对应敏感性比较。

## 交付文件与下一步

优先阅读本报告、`sample_index.csv`和`independent_date_spotchecks.csv`；数值训练使用`arrays/*.npz`。变量表、训练预处理对象、来源校验、缺口统计、排除变量和F记录审计均在同目录。

下一步接入法国TimeXer小样例，验证日期输出、目标列和保存重载，再扩展到其他模型。数据准备完成不表示模型已跑通或跨境信息有效。
'''
    (DATA / '28日窗口验收报告.md').write_text(report, encoding='utf-8')
    schema = '''# 数据结构与独立运行

## 每份NPZ的关键字段

| 字段 | 形状/含义 |
| --- | --- |
| sample_id, split | 样本标识与既定划分 |
| history_dates | [样本,28]，D−29至D−2 |
| target_dates, cutoff_dates, issue_time_utc | 目标日、最后源日与发布时点 |
| feature_names, target_feature_index | 数值变量名、本地CI所在最后一列 |
| x_raw | float64，[样本,28,变量]，原有NaN保留 |
| available_mask | uint8，同形状；1=有非空值，0=未报告/不完整日 |
| x_scaled | float32，同形状；训练期中位数占位及训练统计量标准化 |
| historical_calendar | float32，[样本,28,6] |
| target_calendar | float32，[样本,6]；目标日历提前已知 |
| y_raw, y_scaled | 官方参考标签及训练期缩放版本 |
| target_flag_audit_only | 事后标签质量，严禁进入预测变量 |
| target_is_N, all_three_targets_N | 离线质量筛选标记，严禁作为预测变量 |

日历6列依次为星期、月份、年内位置的sin/cos，年内位置区分365/366天。

`load_windows.py`默认不向调用者返回事后FLAG字段。它返回数值、掩码、日历、日期和标签。`make_model_sequence`提供可选的共同输入拼接：数值变量(除本地CI)、全部可用性掩码、历史日历、最后放本地CI。目标日历单独返回，后续模型适配须明确接入，不能拿真实未来负荷或物理流代替日历。

这些是统一的数据接口，仍需要模型适配器，不能直接当作四个原仓库已经训练成功。NPZ不含Python对象，使用`allow_pickle=False`加载。

## 在原工作区运行

```powershell
Set-Location 'C:\\Users\\21569\\Documents\\ChatGPT\\学报1\\研究实施\\rq1_deep_models'
# 查看一个法国训练输入，不训练模型。
& '.\\.venv\\Scripts\\python.exe' '.\\load_windows.py' --country FRA --group C --split train
# 从来源日表独立核验全部数组。
& '.\\.venv\\Scripts\\python.exe' '.\\verify_windows.py'
# 检查日期、质量筛选、原始未知保留及标签不能进入模型输入。
& '.\\.venv\\Scripts\\python.exe' -m unittest discover -s tests -p test_window_contract.py -v
# 重建时必须使用一个新的输出目录，拒绝覆盖已有快照。
& '.\\.venv\\Scripts\\python.exe' '.\\build_windows.py' --output '.\\data\\windows_28d_rebuild'
& '.\\.venv\\Scripts\\python.exe' '.\\verify_windows.py' --data '.\\data\\windows_28d_rebuild'
```

全部在本地计算，无须API密钥或大模型API。独立核验和重建依赖原工作区的官方CSV、既有日表和上游文件；下载包不复制625 MiB原始来源。仅加载已交付NPZ则无需重新读取原始来源，可在Python中指定数据目录：

```python
from load_windows import load_windows
batch = load_windows('DEU', 'C', 'development', folder='data/windows_28d_v1', quality='all')
# quality='N'按本国标签筛选；quality='common_N'使用三国共同N目标日期。
print(batch['x_scaled'].shape)
```

## 校验文件

- `payload_manifest.json`：建窗时冻结的数组、CSV及配置等文件，不含其自身和后补的独立核验报告。
- `source_manifest.json`：直接输入和177个上游文件的身份、原脚本与配置身份。
- `build_verification.json`：建窗事实与计数。
- `independent_verification.json`：不调用建窗函数、从日表重建期待值的核验结果。
- `independent_date_spotchecks.csv`：30条可读独立日期抽查，另有更详细的逐窗口单元抽查表。

CI来源为ECON-PowerCI官方v2，来源说明保留在原工作区审计中：https://zenodo.org/records/15987717 。ENTSO-E来源及逐文件校验链保留在source_manifest。消费侧CI为核算参考值，单位kg CO2/MWh。
'''
    (DATA / 'README_数据结构与运行.md').write_text(schema, encoding='utf-8')
    delivery = HERE / 'deliverables'
    delivery.mkdir(exist_ok=True)
    archive = delivery / '三国28日窗口数据包_20261118.zip'
    assert not archive.exists(), 'Refusing to replace an existing delivery archive'
    code = ['build_windows.py', 'verify_windows.py', 'load_windows.py', 'package_windows.py',
            'requirements-cpu.txt', 'requirements.txt', 'requirements-lock.txt',
            'setup_environment.ps1', 'check_environment.py', 'README_先看这里.md',
            'CHANGELOG.md', 'configs/windows_28d_v1.json', 'tests/test_window_contract.py',
            'reports/window_contract_tests_20261118.log']
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(DATA.rglob('*')):
            if file.is_file():
                bundle.write(file, file.relative_to(HERE).as_posix())
        for name in code:
            bundle.write(HERE / name, name)
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        count = len(bundle.namelist())
    record = dict(archive=archive.name, files=count, bytes=archive.stat().st_size,
                  sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  no_venv_or_secret_files=True, code_and_derived_data_only=True)
    (delivery / '数据包校验.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(record, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
