from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, date, timedelta
import csv, hashlib, json, math

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / '核查资料' / 'econ.csv'
OUT = ROOT / '研究实施' / '首次数据审计'
OUT.mkdir(parents=True, exist_ok=True)
payload = SRC.read_bytes()
md5 = hashlib.md5(payload).hexdigest()
expected = '7609df58ddd32362276b263c9a4517b8'
assert md5 == expected, '文件与已核查的官方v2校验值不匹配，停止实验。'
with SRC.open(encoding='utf-8-sig', newline='') as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)
by = defaultdict(list)
invalid = []
missing_targets = Counter()
all_keys = Counter()
for i, r in enumerate(rows, 2):
    try:
        d = datetime.strptime(r['Timestamp'], '%Y/%m/%d').date()
        all_keys[(r['ISO'],d)] += 1
        if not r['Value'].strip():
            missing_targets[r['ISO']] += 1
            continue
        v = float(r['Value'])
        if not math.isfinite(v):
            raise ValueError('非有限值')
        by[r['ISO']].append((d, v, r['FLAG'], r['Country Name']))
    except (ValueError, KeyError) as e:
        invalid.append({'line': i, 'reason': str(e)})
duplicates = sum(n - 1 for n in all_keys.values())
full_start, full_end = date(2015, 1, 1), date(2024, 12, 31)
full_n = (full_end - full_start).days + 1
summary = []
for c, vals in sorted(by.items()):
    dates = {v[0] for v in vals}
    lo, hi = min(dates), max(dates)
    flags = Counter(v[2] for v in vals)
    summary.append(dict(ISO=c, country=vals[0][3], rows=len(vals), start=str(lo), end=str(hi),
                        missing_within_range=(hi-lo).days+1-len(dates),
                        missing_full_2015_2024=full_n-len(dates),
                        N=flags['N'], F=flags['F'], other_flag=sum(n for k,n in flags.items() if k not in ['N','F']),
                        negative=sum(v[1]<0 for v in vals), min=min(v[1] for v in vals), max=max(v[1] for v in vals)))
manifest = dict(verification_date='2026-11-05', local_file=str(SRC), bytes=len(payload),
                md5=md5, official_md5=expected, match=True,
                sha256=hashlib.sha256(payload).hexdigest(),
                source='https://zenodo.org/records/15987717', version='v2',
                official_filename='ECON-PowerCI_2015_2024.csv',
                paper='https://doi.org/10.1038/s41597-025-05978-7',
                local_timestamp_evidence='Windows CreationTime和LastWriteTime均为2026-10-31 20:17:49；不是独立下载日志，无法确认下载者或传输时间。',
                license='本次网页未明确显示具体条款，待核实；不重新分发原始数据。',
                fields=fields, rows=len(rows), valid_target_rows=sum(len(v) for v in by.values()),
                missing_target_rows=sum(missing_targets.values()), countries=len(by), invalid_rows=invalid,
                duplicate_country_date_extra_rows=duplicates,
                flags=dict(Counter(r['FLAG'] for r in rows)),
                empty_by_field={f:sum(not r[f].strip() for r in rows) for f in fields},
                day_boundary='待查证；日期列没有明确时区', historical_release='无逐条发布时间及历史版本，待查证')
(OUT/'source_and_audit.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'country_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)

# 首次实验仅使用2023开发期；不生成2024预测或比较指标。
assert not invalid and not duplicates, '先处理非法行或重复键，再运行基准。'
predictions, metrics = [], []
for c in ['FRA','DEU','BEL']:
    series={d:(v,flag) for d,v,flag,_ in by[c]}
    day=date(2023,1,1)
    pairs=[]
    while day<=date(2023,12,31):
        if all(day-timedelta(days=lag) in series for lag in [0,2,7]):
            y, flag=series[day]
            a=series[day-timedelta(days=2)][0]
            b=series[day-timedelta(days=7)][0]
            pairs.append((y,a,b))
            predictions.append(dict(ISO=c,target_date=str(day),origin_utc=str(day-timedelta(days=1))+'T18:00:00Z',
                                    horizon=1,y=y,latest_available_lag2=a,weekly_lag7=b,target_FLAG=flag))
        day+=timedelta(days=1)
    for name,j in [('最近可用值 D-2',1),('同星期值 D-7',2)]:
        errors=[p[j]-p[0] for p in pairs]
        n=len(errors)
        metrics.append(dict(country=c,model=name,n=n,
                            MAE=sum(abs(e) for e in errors)/n if n else None,
                            RMSE=math.sqrt(sum(e*e for e in errors)/n) if n else None))
assert all(p['target_date'].startswith('2023-') for p in predictions)
assert all(p['n']>0 for p in metrics)
with (OUT/'baseline_2023_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
(OUT/'baseline_2023_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')

report=['# 首次数据审计与基准实验','',
        '核查日期：2026年11月5日。原文件保持不变。当前只完成结构审计和2023开发期简单基准，尚未完成跨境信息与质量改进实验。','',
        '## 来源核验','',
        f'本地文件MD5为 `{md5}`，与[Zenodo官方v2记录](https://zenodo.org/records/15987717)公开值相同，支持文件内容与该发布版本一致。',
        '文件系统创建与修改时间均为2026年10月31日20:17:49；不能据此确认是谁下载、通过什么方式下载。内容一致性核验不依赖该时间。',
        '来源可信不等于每个值准确，也不等于满足实时预测要求。日界线、历史发布时间、标记传播和许可条款仍需核实。','',
        '## 结构检查','',
        f'- 原文件数据行数：{len(rows):,}；有可用目标值的行数：{sum(len(v) for v in by.values()):,}；目标空值行：{sum(missing_targets.values()):,}；国家数：{len(by)}。',
        f'- N/F及其他标记计数：{manifest["flags"]}。',
        f'- 非法日期或非有限数值行：{len(invalid)}；国家日期重复多余行：{duplicates}。',
        f'- 各字段空值：{manifest["empty_by_field"]}。',
        f'- 有效目标中的N：{sum(s["N"] for s in summary):,}；F：{sum(s["F"] for s in summary):,}。N标记下仍有空目标，不能用FLAG=N替代非空检查。',
        f'- 负值记录：{sum(s["negative"] for s in summary)}。负值或极端值不自动删除。',
        '- 数据论文称113,247条记录；本v2文件实算113,246个非空有限数值，差1条原因待查。论文中应明确版本和计数规则，不直接抄文献样本量。',
        '- 缺失目标行保留在原文件和审计计数中，不填补后用于打分。下表覆盖指有可用目标值的日期，缺日含空目标日期。','',
        '| 国家 | 有效目标行数 | 起日 | 止日 | 区间内缺日 | 完整十年缺日 | F条数 |',
        '|---|---:|---|---|---:|---:|---:|']
for s in summary:
    report.append(f'| {s["ISO"]} | {s["rows"]} | {s["start"]} | {s["end"]} | {s["missing_within_range"]} | {s["missing_full_2015_2024"]} | {s["F"]} |')
report += ['', '## 原始变量表','',
           '| 原字段 | 含义与用途 | 需要复核 |','|---|---|---|',
           '| ISO | 国家代码，关联数据的键 | 与ENTSO-E国家及竞价区口径映射 |',
           '| Country Name | 国家名称，展示及核对 | 不作为连续数值变量 |',
           '| Timestamp | 日度日期，时间索引 | 日界线和时区 |',
           '| Value | 消费侧平均电力碳强度；目标及滞后特征。数据论文口径kg CO₂/MWh | 标签由核算产生；历史发布和修订 |',
           '| FLAG | N原始值/F填补值；训练敏感性和事后分层 | 不等于准确率；目标日标记禁止作预测输入 |',
           '', '字段解释依据[数据说明论文](https://doi.org/10.1038/s41597-025-05978-7)，不是从数值大小猜测。',
           '本文件没有本地分能源发电、负荷和双边电力交换列。需另从ENTSO-E取得，不能声称当前已完成跨境模型。','',
           '## 第一次实验','',
           '国家：法国、德国、比利时，沿用任务书的流程测试候选。仅对2023年开发期计算一天预测，2024仍不生成预测指标。',
           '在D−1日18:00 UTC作预测，假设D−2完整数据已可用；这只是待核实的回溯滞后设定。比较D−2值和D−7值，使用双方共同可预测日期，不插补测试目标，保留N/F。',
           '不训练模型，不调参。较低误差只说明这一开发期的参照水平，不是创新成立证据。','',
           '| 国家 | 方法 | 共同样本数 | MAE | RMSE |','|---|---|---:|---:|---:|']
for m in metrics:
    report.append(f'| {m["country"]} | {m["model"]} | {m["n"]} | {m["MAE"]:.4f} | {m["RMSE"]:.4f} |')
report += ['', '误差单位kg CO₂/MWh。下一步只在开发期构造滞后与日历特征，训练本地模型；同时取得输入数据。正式跨境及质量对照按事先规定的共同样本和评价方案执行。']
(OUT/'首次数据审计与基准结果.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
print(json.dumps({'audit':manifest,'candidate_countries':[s for s in summary if s['ISO'] in ['FRA','DEU','BEL']], 'baseline':metrics},ensure_ascii=False,indent=2))
