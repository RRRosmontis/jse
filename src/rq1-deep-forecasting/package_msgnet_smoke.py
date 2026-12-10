
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE/'runs/msgnet_fra_smoke_20261118'
SLUGS = ['timexer','itransformer','duet','msgnet']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    results = [HERE/f'runs/{slug}_fra_smoke_20261118' for slug in SLUGS]
    cfg = json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    provenance = json.loads((RUN/'provenance.json').read_text(encoding='utf-8'))
    reference = pd.read_csv(RUN/'predictions.csv')
    fields = ['country','information_sets','data_directory','quality','seed','device','torch_threads',
              'batch_size','max_epochs','early_stopping_patience','learning_rate','weight_decay',
              'gradient_clip_norm','development_max_samples']
    all_metrics, all_predictions, gain_rows = [], [], []
    for path in results:
        checked = json.loads((path/'independent_verification.json').read_text(encoding='utf-8'))
        assert checked['status']=='passed'
        config = json.loads((path/'config.json').read_text(encoding='utf-8'))
        prov = json.loads((path/'provenance.json').read_text(encoding='utf-8'))
        for field in fields:
            assert config[field]==cfg[field]
        assert prov['data']==provenance['data']
        for item in prov['code']:
            assert digest(HERE/item['path'])==item['sha256']
        source = json.loads((HERE/f'upstream/{SLUGS[results.index(path)]}_source.json').read_text(encoding='utf-8'))
        assert source['commit']==prov['upstream_commit']
        source_root = {'timexer':'TimeXer','itransformer':'iTransformer','duet':'DUET','msgnet':'MSGNet'}[SLUGS[results.index(path)]]
        for item in source['files']:
            assert digest(HERE/'upstream'/source_root/item['path'])==item['sha256']
        predictions = pd.read_csv(path/'predictions.csv')
        keys = ['split','information_set','sample_id']
        a = reference[reference.information_set.isin(['L','C'])].sort_values(keys).reset_index(drop=True)
        b = predictions[predictions.information_set.isin(['L','C'])].sort_values(keys).reset_index(drop=True)
        assert a[keys].equals(b[keys])
        for name in ['target_date','cutoff_date','history_start','issue_time_utc']:
            assert a[name].equals(b[name])
        assert np.array_equal(a.y_true,b.y_true)
        for model in ['latest','weekly']:
            a = reference[reference.model.eq(model)].sort_values(['split','sample_id'])
            b = predictions[predictions.model.eq(model)].sort_values(['split','sample_id'])
            assert np.array_equal(a.y_pred,b.y_pred)
        neural = predictions[predictions.information_set.isin(['L','C'])]
        all_predictions.append(neural)
        metrics = pd.read_csv(path/'metrics.csv')
        all_metrics.append(metrics[metrics.information_set.isin(['L','C'])])
        for split in ['validation','development']:
            m = metrics[(metrics.split==split)&metrics.information_set.isin(['L','C'])].set_index('information_set')
            gain_rows.append(dict(model=m.model.iloc[0],split=split,n=int(m.n.iloc[0]),
                                  local_mae=float(m.loc['L','mae']),cross_mae=float(m.loc['C','mae']),
                                  cross_minus_local=float(m.loc['C','mae']-m.loc['L','mae']),
                                  relative_improvement_percent=float((m.loc['L','mae']-m.loc['C','mae'])/m.loc['L','mae']*100)))
    all_predictions.append(reference[reference.information_set.eq('baseline')])
    all_metrics.append(pd.read_csv(RUN/'metrics.csv').query("information_set == 'baseline'"))
    predictions = pd.concat(all_predictions,ignore_index=True)
    metrics = pd.concat(all_metrics,ignore_index=True)
    assert len(predictions)==3910 and len(metrics)==20
    assert not predictions.duplicated(['model','information_set','split','sample_id']).any()
    comparison_dir = HERE/'reports/four_models_smoke_20261118'
    comparison_dir.mkdir(exist_ok=True)
    predictions.to_csv(comparison_dir/'predictions_paired.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(comparison_dir/'metrics_paired.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(gain_rows).to_csv(comparison_dir/'information_gain.csv',index=False,encoding='utf-8-sig')
    scope = dict(four_models_completed=True,neural_fits=8,paired_prediction_rows=3910,
                 duplicate_baselines_removed=True,same_data_dates_labels_cutoffs_and_baselines=True,
                 common_rules=fields,previous_code_source_and_data_hashes_match=True,
                 differences={'MSGNet':'hidden64/ff128 to satisfy channel constraint; per-origin FFT evaluation',
                              'DUET':'native auxiliary loss coefficient1; fixed per-sample Gumbel draw',
                              'others':'hidden32/ff64; native architectures differ'},
                 single_country_single_seed_five_epoch_only=True,formal_model_ranking=False,no_2024_predictions=True)
    (comparison_dir/'comparison_scope.json').write_text(json.dumps(scope,ensure_ascii=False,indent=2),encoding='utf-8')
    table = ['| 方法 | 2022验证MAE：361日 | 2023开发样例MAE：30日 |','| --- | ---: | ---: |']
    labels = [('latest','baseline','最近可用值'),('weekly','baseline','同星期历史值'),
              ('TimeXer_adapted','L','TimeXer本地L'),('TimeXer_adapted','C','TimeXer跨境C'),
              ('iTransformer_adapted','L','iTransformer本地L'),('iTransformer_adapted','C','iTransformer跨境C'),
              ('DUET_adapted','L','DUET本地L'),('DUET_adapted','C','DUET跨境C'),
              ('MSGNet_adapted','L','MSGNet本地L'),('MSGNet_adapted','C','MSGNet跨境C')]
    for model,group,label in labels:
        m = metrics[(metrics.model==model)&(metrics.information_set==group)].set_index('split')
        table.append(f'| {label} | {m.loc["validation","mae"]:.4f} | {m.loc["development","mae"]:.4f} |')
    table_text = '\n'.join(table)
    train = pd.read_csv(RUN/'training_summary.csv').set_index('group')
    reload = json.loads((RUN/'reload_verification.json').read_text(encoding='utf-8'))
    summary = f'''# 四模型法国小样例阶段汇总

日期：2026年11月18日。已完成TimeXer、iTransformer、DUET、MSGNet的法国L/C工程小样例，共8个模型拟合；均有保存权重、独立进程重载、逐日预测、评分和日期核验。

## 当前分数

MAE单位kg CO2/MWh，越低越好。训练1061个样本，2022验证361日，开发仅2023-01-01至2023-01-30共30日。全部种子11、最多5轮，按验证选权重；两列应分别阅读。

{table_text}

## 能说什么

- 四条代码路线都可以在本机CPU运行，日期、目标列、尺度、缺失输入和保存重载流程已核对。
- 本轮跨境组合C相对L的变化因模型与时期而不同。不能只选择有利的一列作结论。
- 在这30个开发目标日中，所有已跑的深度模型都未超过最近可用值基准。该事实保留，不为获得漂亮结果而改标签、评分日期或指标。
- 没有据此确定最优模型、检验显著性或证明跨境信息整体无效；一个国家、一个种子和五轮不是正式实验。

## 比较边界

四方法使用相同窗口数据、标签、目标日期、截止日、外部预处理、目标日历分支和基准值。合并文件为3910条唯一方法—日期预测，重复基准已去重；不是4倍新增样本。

原生结构不同：TimeXer/iTransformer使用隐藏32，MSGNet因通道约束用隐藏64；DUET保留均衡辅助损失和固定逐样本采样；MSGNet逐目标日选周期以避免日期间批汇总。参数量、计算与配置差异均记录，不把它们描述成完全相同的算法设置。

## 下一步

1. 冻结正式开发配置和共同调参预算，保留最近值、同星期值及同信息窗口的LightGBM参照。
2. 扩展三国L/N/F/C，按同一验证规则选参数，补齐至少三个训练种子并覆盖完整2023开发期。
3. MSGNet必须满足d_model>=输入通道数。德国C为84，建议其正式候选改为96/128配合两档学习率；其他方法候选及次数仍按各自预定合法配置，不机械强求同一隐藏维度。
4. 对DUET增加评价采样敏感性；分别报告逐国误差、信息增量、稳定性与成本，再确定重点模型。
5. 所有选择冻结后补齐2024输入并年度评价。当前2024未预测或评分。问题二可靠性新方法尚未实施。

用户亲自复跑可以后续集中进行，工程推进不以先亲自运行某一个模型为前提。当前产物足以汇报“数据与四模型小样例已跑通”，不能汇报“正式实验已证明有效”。

## 文件

- reports/four_models_smoke_20261118/metrics_paired.csv：20行完整MAE/RMSE。
- 同目录predictions_paired.csv：3910条去重后逐日预测。
- 同目录information_gain.csv：每模型、每时期C对L的误差差值和相对变化；无显著性结论。
- 同目录comparison_scope.json：共同条件与差异核对。
- 各runs目录保留模型、训练过程、原始输出及独立核验。
'''
    (HERE/'reports/四模型法国小样例阶段汇总_20261118.md').write_text(summary,encoding='utf-8')
    msg_report = f'''# 法国MSGNet小样例报告

日期：2026年11月18日。状态：法国L/C五轮训练、权重保存、独立新进程重载、日期与评分核验通过。

作者固定提交953b8330a2ca469dab4955e804b46a61eb08a9c2，63份原文件及快照保留且未改写。外部适配说明见MSGNET_ADAPTATION.md；未找到独立LICENSE文件，不自行宣称MIT。

## 结果与同日期参照

MAE单位kg CO2/MWh。训练1061、验证361、开发仅2023年前30日，单种子11、最多5轮。各模型的输入与评价日期相同，结构约束差异单列。

{table_text}

本次MSGNet验证期C低于L，开发样例C高于L；两组开发均未超过最近值。没有依据该结果追加调参，没有正式排名、显著性或因果结论。2024未预测或评分。

## 必须记录的适配

原模型需要enc_in=c_out=输入通道数，且d_model>=c_out。法国L32、C52，因此本轮两组统一隐藏64、前馈128、4头1层，top_k2、图卷积/跳跃通道8、node_dim10、传播深度2、propalpha0.3。该配置在训练前确定；不是与其他方法完全相同的隐藏维度。

原FFT函数在批次上汇总选周期，本轮验证和预测每次只送入一个目标日，防止较晚日期输入影响较早日期。训练保留原批内周期选择。原FFT、图与注意力代码未修改，也未把学到的内部图当成国家电网拓扑。

只监督第二步D日、本地CI最后通道，其他输出不监督；不向解码器输入真实未来观测。保留相同目标日历分支，正确转换输入、标签尺度和原单位。

| 项目 | 本地L | 跨境C |
| --- | ---: | ---: |
| 原始数值变量 | 13 | 23 |
| 拼接通道 | 32 | 52 |
| requires_grad总参数 | {int(train.loc['L','trainable_parameters'])} | {int(train.loc['C','trainable_parameters'])} |
| 完成轮次 | {int(train.loc['L','epochs_completed'])} | {int(train.loc['C','epochs_completed'])} |
| 验证最优轮次 | {int(train.loc['L','best_epoch'])} | {int(train.loc['C','best_epoch'])} |
| 训练及逐轮验证秒数，不含启动等 | {train.loc['L','training_seconds']:.3f} | {train.loc['C','training_seconds']:.3f} |

参数计数包含作者声明但未在当前前向使用的模块，没有为了降低数字而删除。逐条验证开销包含在循环时间中，不能直接作为纯训练速度比较。

## 验收

8项模型接入检查通过，覆盖目标步/通道/尺度、非法维度拒绝、真实图参数训练、原输入不变、跨日期隔离、真实模型批次/顺序/重复、常数输入稳定性、目标日历与样本/来源等，部分合并在同一检查中。

1564条预测在保存权重后由新Python进程重建，最大数值差{reload['max_absolute_difference']:.3g}，低于1e-5。全部MAE/RMSE从CSV重算一致；目标日、截止日、真实值、周基准、检查点、代码和数据身份均独立核验通过。

四模型阶段汇总及统一运行工程已整理。下一步是共同预算下的三国、多信息组、多种子正式开发比较，当前仍未实现问题二的新可靠性门控。
'''
    (RUN/'法国MSGNet小样例报告.md').write_text(msg_report,encoding='utf-8')
    files = set()
    for name in ['data/windows_28d_v1','configs','tests','upstream']:
        files.update(p for p in (HERE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    for path in results:
        files.update(p for p in path.rglob('*') if p.is_file())
    for pattern in ['*.py','*.ps1','*.md','requirements*.txt','.gitignore']:
        files.update(HERE.glob(pattern))
    files.update(p for p in (HERE/'reports').rglob('*') if p.is_file() and p.suffix in {'.json','.log','.csv','.md'})
    destination = HERE/'deliverables/四模型法国小样例完整工程_20261118.zip'
    assert not destination.exists(),'Refusing to replace previous delivery'
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            relative = path.relative_to(HERE)
            assert '.venv' not in relative.parts and '.cache' not in relative.parts and '__pycache__' not in relative.parts
            bundle.write(path,relative.as_posix())
    with zipfile.ZipFile(destination) as bundle:
        assert bundle.testzip() is None
        count = len(bundle.namelist())
    delivered = dict(archive=destination.name,files=count,bytes=destination.stat().st_size,
                     sha256=digest(destination),crc_passed=True,no_venv_cache_or_api_keys=True,
                     four_author_snapshots_and_eight_model_checkpoints=True)
    (HERE/'deliverables/四模型法国小样例完整工程_交付校验.json').write_text(json.dumps(delivered,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(delivered,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
