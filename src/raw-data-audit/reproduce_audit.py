from pathlib import Path
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
import csv, hashlib, io, json, math, re

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
SRC = ROOT / '核查资料' / 'econ.csv'
raw = SRC.read_bytes()
stat_before = SRC.stat()
hashes = {a: hashlib.new(a, raw).hexdigest() for a in ('md5', 'sha256')}
meta = json.loads((OUT / 'zenodo_v2_metadata.json').read_text(encoding='utf-8-sig'))
versions = json.loads((OUT / 'zenodo_versions.json').read_text(encoding='utf-8-sig'))
official = meta['files'][0]
assert official['checksum'] == 'md5:' + hashes['md5']
assert official['size'] == len(raw)
reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))
fields = reader.fieldnames
rows = list(reader)
assert fields == ['ISO', 'Country Name', 'Timestamp', 'Value', 'FLAG']
start, end = date(2015, 1, 1), date(2024, 12, 31)
calendar = [start + timedelta(days=i) for i in range((end-start).days+1)]
groups, invalid, bykey = defaultdict(list), [], defaultdict(list)
for line, r in enumerate(rows, 2):
    if None in r or any(r[f] is None for f in fields):
        invalid.append({'source_line': line, 'reason': '字段数量异常'})
        continue
    try:
        d = datetime.strptime(r['Timestamp'], '%Y/%m/%d').date()
    except ValueError:
        invalid.append({'source_line': line, 'reason': '非法日期'})
        continue
    v = None
    if r['Value'].strip():
        try:
            v = float(r['Value'])
            if not math.isfinite(v):
                raise ValueError()
        except ValueError:
            invalid.append({'source_line': line, 'reason': '非法或非有限数值'})
            continue
    item = (d, v, r, line)
    groups[r['ISO']].append(item)
    bykey[(r['ISO'], d)].append(item)

def write_csv(name, data, header=None):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header or list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def intervals(days):
    days = sorted(set(days))
    result = []
    for d in days:
        if result and d == result[-1][1] + timedelta(days=1):
            result[-1][1] = d
        else:
            result.append([d,d])
    return result

coverage, spans, missing, flags_country, year_rows = [], [], [], [], []
for iso, items in sorted(groups.items()):
    valid = [x for x in items if x[1] is not None]
    present = {x[0] for x in items}
    valid_dates = {x[0] for x in valid}
    names = sorted({x[2]['Country Name'] for x in items})
    flags = Counter(x[2]['FLAG'] for x in items)
    vf = Counter(x[2]['FLAG'] for x in valid)
    lo, hi = min(valid_dates), max(valid_dates)
    coverage.append(dict(ISO=iso, Country_Name=' / '.join(names), raw_rows=len(items),
                         valid_value_rows=len(valid), blank_value_rows=len(items)-len(valid),
                         first_valid_date=str(lo), last_valid_date=str(hi),
                         valid_interval_count=len(intervals(valid_dates)),
                         missing_between_first_last=(hi-lo).days+1-len(valid_dates),
                         missing_in_full_period=len(calendar)-len(valid_dates),
                         absent_country_date_rows=len(set(calendar)-present),
                         N_all=flags['N'], F_all=flags['F'], N_valid=vf['N'], F_valid=vf['F']))
    for a,b in intervals(valid_dates):
        spans.append(dict(ISO=iso, Country_Name=' / '.join(names), start_date=str(a), end_date=str(b), days=(b-a).days+1))
    for a,b in intervals(set(calendar)-valid_dates):
        missing.append(dict(ISO=iso, start_date=str(a), end_date=str(b), days=(b-a).days+1,
                            meaning='Value为空或国家日期记录缺失；见覆盖表区分'))
    for flag in sorted(flags):
        flags_country.append(dict(ISO=iso, FLAG=flag, all_rows=flags[flag], valid_rows=vf[flag], blank_rows=flags[flag]-vf[flag]))
    for year in range(2015,2025):
        ys = [x for x in items if x[0].year == year]
        year_rows.append(dict(ISO=iso, year=year, all_rows=len(ys), valid_rows=sum(x[1] is not None for x in ys),
                              blank_rows=sum(x[1] is None for x in ys), F_rows=sum(x[2]['FLAG']=='F' for x in ys)))

flag_cross = []
for flag in sorted({r['FLAG'] for r in rows}):
    rr = [r for r in rows if r['FLAG']==flag]
    blank = sum(not r['Value'].strip() for r in rr)
    flag_cross.append(dict(FLAG=flag, all_rows=len(rr), valid_rows=len(rr)-blank, blank_rows=blank,
                           share_all_percent=round(100*len(rr)/len(rows),6),
                           share_valid_percent=round(100*(len(rr)-blank)/sum(x['valid_value_rows'] for x in coverage),6)))
duplicates = [{'ISO':k[0], 'date':str(k[1]), 'records':len(v), 'source_lines':','.join(str(x[3]) for x in v)} for k,v in bykey.items() if len(v)>1]
blank_lines = [dict(source_line=i, **r) for i,r in enumerate(rows,2) if not r['Value'].strip()]
write_csv('国家日期覆盖.csv', coverage)
write_csv('有值连续日期段.csv', spans)
write_csv('无目标值日期段.csv', missing)
write_csv('FLAG分布.csv', flag_cross)
write_csv('各国FLAG分布.csv', flags_country)
write_csv('各国逐年覆盖.csv', year_rows)
write_csv('空目标值记录索引.csv', blank_lines)
write_csv('重复键记录.csv', duplicates, ['ISO','date','records','source_lines'])
write_csv('非法记录.csv', invalid, ['source_line','reason'])

paper = 'https://www.nature.com/articles/s41597-025-05978-7'
source = 'https://zenodo.org/records/15987717'
variables = [
dict(原字段='ISO', 含义='数据发布者使用的国家或地区三字母代码', 类型='字符串/类别', 单位='无', 原始格式或取值='35种；含XKX', 空值数=0, 用途='与Timestamp共同识别记录', 注意事项='保留XKX原码；跨库关联需单独映射，不能直接假定所有代码均为正式ISO 3166-1成员', 依据='本CSV实查；'+paper),
dict(原字段='Country Name', 含义='发布者给出的英文国家或地区名称', 类型='字符串/类别', 单位='无', 原始格式或取值='35种；原名见国家日期覆盖表', 空值数=0, 用途='名称展示与代码映射核对', 注意事项='不自行改写原始名称或以名称模糊匹配合并', 依据='本CSV实查；'+paper),
dict(原字段='Timestamp', 含义='对应日度碳强度的日期标签', 类型='原始文本；可在派生文件解析为日期', 单位='日', 原始格式或取值='YYYY/M/D；2015/1/1—2024/12/31', 空值数=0, 用途='时间索引；与ISO构成键', 注意事项='不是发布时间；未带时区；UTC/当地日界线、夏令时处理均未获证实', 依据='本CSV、论文Data Records及官方计算notebook'),
dict(原字段='Value', 含义='国家日度消费侧平均电力CO₂碳强度，核算计及跨境电力与储能', 类型='数值或空字符串', 单位='kg CO₂/MWh', 原始格式或取值='十进制；原始精度保留；空白不能视为0', 空值数=len(blank_lines), 用途='研究目标变量；历史值可在满足可得性条件后构造滞后变量', 注意事项='是模型核算量；不是边际排放因子或CO₂e；1 kg CO₂/MWh数值等于1 g CO₂/kWh；不在原件转换', 依据=paper+'#Sec7'),
dict(原字段='FLAG', 含义='发布者的填补状态质量标记', 类型='字符串/类别', 单位='无', 原始格式或取值='N=Normal（原有值）；F=Filtered（填补值）', 空值数=0, 用途='质量审计与事后分层', 注意事项='N仍可能对应空Value；N不保证无误差；未确认输入填补怎样传播到目标FLAG；目标日FLAG不可直接当作事前特征', 依据=paper+'（Data preprocessing / Data Records）')
]
write_csv('原始变量表.csv', variables)

nb_path = OUT/'ECON-PowerCI_official.ipynb'
nb = json.loads(nb_path.read_text(encoding='utf-8-sig'))
nb_text = '\n'.join(''.join(c.get('source',[])) for c in nb['cells'])
tz_terms = ['UTC','timezone','tz_localize','tz_convert']
code_findings = {x: len(re.findall(re.escape(x), nb_text, flags=re.I)) for x in tz_terms}
code_evidence = ['# 官方计算代码核查摘录', '', '来源：https://zenodo.org/records/16934373',
                 '只读取代码文本，未运行作者代码。', 'MD5：'+hashlib.md5(nb_path.read_bytes()).hexdigest(),
                 '', '时区关键词计数：'+json.dumps(code_findings), '', '相关原文：', '```python']
for ln in nb_text.splitlines():
    if any(s in ln for s in ['pd.date_range(start=', "fillna(method='bfill')", "fillna(method='ffill')", 'daily_power_2015_2024', 'daily_flow_2015_2024']):
        code_evidence.append(ln)
code_evidence += ['```', '', '结论：代码读取已经日度汇总的输入并生成未带时区的日度日期标签，不能证明上游如何按UTC或当地时间切日。',
                  '代码有后向填补，需警惕修订后回溯数据与当时可用数据的差异；本审计未执行这些填补。']
(OUT/'官方代码核查摘录.md').write_text('\n'.join(code_evidence)+'\n', encoding='utf-8')

observed = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
valid_n = sum(c['valid_value_rows'] for c in coverage)
vals = [x[1] for xs in groups.values() for x in xs if x[1] is not None]
manifest = dict(audit_time_Asia_Shanghai=observed, source_file=str(SRC), bytes=len(raw), hashes=hashes,
                official_checksum=official['checksum'], official_size=official['size'], checksum_match=True,
                source_url=source, metadata_api=meta['links']['self'], displayed_version='v2',
                publication_date=meta['metadata']['publication_date'], record_created=meta['created'], record_modified=meta['modified'],
                license=meta['metadata']['license']['id'], rows=len(rows), fields=fields, countries=len(groups),
                valid_targets=valid_n, blank_targets=len(blank_lines),
                empty_by_field={f:sum(not r[f].strip() for r in rows) for f in fields},
                full_row_duplicate_extra=sum(n-1 for n in Counter(tuple(r[f] for f in fields) for r in rows).values()),
                country_date_duplicate_extra=sum(len(x)-1 for x in bykey.values()), invalid=invalid,
                flag_cross=flag_cross, negative_values=sum(v<0 for v in vals), zero_values=sum(v==0 for v in vals),
                min_value=min(vals), max_value=max(vals),
                country_name_mapping_consistent=all(len({x[2]['Country Name'] for x in xs})==1 for xs in groups.values()),
                all_country_date_grid_present=all(c['absent_country_date_rows']==0 for c in coverage),
                out_of_period_dates=sum(not(start<=x[0]<=end) for xs in groups.values() for x in xs),
                day_boundary_status='unconfirmed', historical_vintage_status='v2 fixed retrospective snapshot; v1 restricted; daily vintages unavailable',
                notebook_md5=hashlib.md5(nb_path.read_bytes()).hexdigest(), notebook_timezone_keyword_counts=code_findings)
assert manifest['notebook_md5'] == 'bf153fb5075894b9e7313546f7baec54'
assert manifest['full_row_duplicate_extra']==0 and manifest['country_date_duplicate_extra']==0 and not invalid
assert valid_n+len(blank_lines)==len(rows)
assert len(rows)==len(calendar)*len(groups)

def md_table(headers, rr):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join('---' for _ in headers)+' |'] +
                     ['| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in r)+' |' for r in rr])

report = f'''# 原始CSV数据审计记录

审计时间（Asia/Shanghai）：{observed}。对象：`核查资料/econ.csv`。本次独立复算，旧审计只作为线索。

## 1. 原件保全与数据身份

只读原文件，没有改名、重排、补值、换单位或增列。审计表、索引和证据全部存入本目录。后续清洗、变量构造和样本筛选必须另存派生数据，并记录输入SHA-256、规则和输出校验值。本次没有运行清洗或预测实验。

| 项目 | 核查结果 |
| --- | --- |
| 原始路径 | `{SRC}` |
| 字节数 | {len(raw):,} |
| MD5 | `{hashes['md5']}` |
| SHA-256 | `{hashes['sha256']}` |
| 官方原文件名 | `{official['key']}` |
| 官方文件校验值 | `{official['checksum']}` |
| 身份核验 | 字节数、MD5与官方v2一致；只证明内容一致，不能证明具体下载人或下载渠道 |
| 发布者/来源 | Zhang, Shujie；[Zenodo数据记录]({source}) |
| 固定版本DOI | https://doi.org/10.5281/zenodo.15987717 |
| 版本族DOI | https://doi.org/10.5281/zenodo.15871501；引用本次输入请固定到v2 DOI |
| 版本标签 | 网页显示v2；API版本序号index=1、is_last=true |
| 元数据publication_date | {meta['metadata']['publication_date']} |
| 仓储记录created / modified | {meta['created']} / {meta['modified']} |
| 本地修改时间 | {datetime.fromtimestamp(stat_before.st_mtime, timezone(timedelta(hours=8))).isoformat()}；仅是文件属性，不等于发布时间或下载日志 |
| 编码和结构 | 可按UTF-8读取；逗号分隔；5列；无原始BOM={not raw.startswith(bytes([239,187,191]))} |

publication_date早于仓储created时间，两个字段均照实保留，不能以任一日期推导2015—2024年的逐日可用时间。官方元数据原文保存在`zenodo_v2_metadata.json`。

## 2. 原始结构与质量

- 数据行（不含表头）：{len(rows):,}；35个国家或地区；{len(calendar):,}个日期标签，范围2015-01-01—2024-12-31。
- 非空有限目标：{valid_n:,}（{valid_n/len(rows):.4%}）；空目标：{len(blank_lines):,}（{len(blank_lines)/len(rows):.4%}）。空白不等于0。
- 各字段空值：`{json.dumps(manifest['empty_by_field'],ensure_ascii=False)}`。
- 完全重复多余行：{manifest['full_row_duplicate_extra']}；ISO+日期重复多余行：{manifest['country_date_duplicate_extra']}；非法日期、字段数量异常、非法或非有限数值：{len(invalid)}。
- 每国均有完整的3,653行日期网格，国家日期记录缺行=0。所谓缺日是该日期Value为空，不是CSV少了一行。
- 国家代码与名称在本文件内一一对应。XKX按发布者原码保留，跨库映射另行处理。
- 负值：{manifest['negative_values']}；零值：{manifest['zero_values']}；数值范围：{min(vals)}—{max(vals)} kg CO₂/MWh。未根据极值删样本。

### FLAG与目标空值交叉核查

{md_table(['FLAG','所有行','有值行','空目标行','占所有行%','占有值行%'], [[f[x] for x in ['FLAG','all_rows','valid_rows','blank_rows','share_all_percent','share_valid_percent']] for f in flag_cross])}

N也对应空Value，不能用FLAG=N代替非空检查。F表示填补状态，不能解释为所有异常或不可信记录；N也不保证输入未经处理。原始FLAG如何从上游变量传播至消费侧目标，现有说明未给出足够细节。

论文Data Records报告113,247条，本v2实算113,246个非空有限目标，差1条；原因未证实，不能改数据凑数。论文的文字样本量与CSV总行数（127,855）也不是同一统计口径。[数据论文]({paper})

## 3. 国家与有值日期

“起日—止日”不意味着区间内全部有值；精确连续区间见`有值连续日期段.csv`，完整无值区间见`无目标值日期段.csv`。下面“区间内空日”只在首个至末个有值日之间计数。所有国家原始网格均为2015—2024完整日期。

{md_table(['ISO','原始国家名称','有值日数','空值日数','首个有值日','末个有值日','区间内空日','F行数'], [[c[k] for k in ['ISO','Country_Name','valid_value_rows','blank_value_rows','first_valid_date','last_valid_date','missing_between_first_last','F_all']] for c in coverage])}

北马其顿（MKD）需特别查看分段覆盖，不能只按最早和最晚日期判断完整性。各国逐年覆盖另见`各国逐年覆盖.csv`。

## 4. 日期与日界线

**结论：日度日期标签已确认，具体日界线未确认。** CSV日期不带时分秒、UTC偏移或时区。论文将其描述为日度时间标签，没有明确UTC、当地时间、CET/CEST或夏令时23/25小时处理。已核查[官方计算notebook](https://zenodo.org/records/16934373)：它读取已经按日汇总的输入，并通过不带时区的`pd.date_range`生成日期，仍不能证明上游如何切日。检查了UTC、timezone、tz_localize、tz_convert关键词，计数见`官方代码核查摘录.md`。

因此不能直接把Timestamp写成“UTC当日00:00—24:00”，也不能按各国当地自然日自行解释。进一步需要发布者确认日度汇总时区、区间起止端点、跨境双方对齐及夏令时规则。原始日期保持不变，任何后续时区对齐只在派生文件记录假设。

## 5. 修订版本与历史发布可恢复性

已保存[官方版本API](https://zenodo.org/api/records/15987717/versions)完整响应`zenodo_versions.json`，共2条版本记录：

| 版本 | 固定DOI/记录 | 访问情况 | 能证明什么 |
| --- | --- | --- | --- |
| v1 | https://zenodo.org/records/15871502 | restricted；公开API未列可下载文件 | 能证明早期仓储版本存在，当前未取得其文件，不能比对修订 |
| v2 | https://zenodo.org/records/15987717 | open；与本地文件一致 | 可复现本次固定快照；核查时API标记is_last=true |

本文件应登记为“**核查时最新仓储发布v2的回溯快照**”。没有证据保证它是永不再修订的最终版，也不能声称“完全没有历史版本”。现有仓储版本不是2015—2024每天当时发布的数据档案。

CSV只有日期、数值和FLAG，没有首次发布时间、修订时间、信息龄期或as-of版本列。论文称近实时、约1天延迟，这是产品说明，无法逐条证明当时可得。官方代码还含`bfill`，提示事后补值可能使用后续数据；本次仅查读文本，未执行，也不能据此断言具体哪些目标受影响。**目前无法从已取得资料恢复完整逐日历史发布版本。** 后续若用于预测，应报告修订快照回溯评价，并单独说明发布滞后假设。[代码来源](https://zenodo.org/records/16934373)

## 6. 使用许可

数据记录官方API中`metadata.license.id = cc-by-4.0`，证据见本目录元数据原文与[官方API](https://zenodo.org/api/records/15987717)。数据登记为[Creative Commons Attribution 4.0 International（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)：可复制、再分发、改编，包括商业用途；须适当署名、提供许可链接并注明修改，不暗示发布者背书，不施加额外限制。

数据论文网页Rights and permissions列出的文章许可为CC BY-NC-ND 4.0，适用对象与Zenodo数据许可不同，不能以文章许可覆盖数据记录。上游ENTSO-E资料若另行获取，应再核查其适用条款。

建议数据署名：Zhang, Shujie. (2025). ECON-PowerCI_2015_2024 (v2) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.15987717. CC BY 4.0。后续派生文件应追加具体处理规则与处理日期。

## 7. 原始变量表与交付索引

完整逐字段表见`原始变量表.md`与`原始变量表.csv`。只包含5个原始字段，不把未来构造的变量写成原始字段。CSV不含本地发电结构、负荷、双边交换量或逐条发布时间。

- `国家日期覆盖.csv`：35国总量、首末有值日期与空值情况。
- `有值连续日期段.csv`、`无目标值日期段.csv`：精确日期区间。
- `各国逐年覆盖.csv`、`FLAG分布.csv`、`各国FLAG分布.csv`：年度覆盖与标记明细。
- `空目标值记录索引.csv`：原始行号与原字段，用于定位14,609条空值，不是清洗后的研究样本。
- `重复键记录.csv`、`非法记录.csv`：核查结果，未发现时保留表头。
- `audit_manifest.json`：机器可读审计结果及文件校验。
- 官方元数据JSON、版本JSON、notebook及核查摘录：本次取证资料。
- `reproduce_audit.py`：只读原CSV并重建审计表的脚本，不包含清洗和预测。

## 8. 尚待确认事项

日界线与夏令时规则、逐日发布时间和修订轨迹、v1文件差异、论文有效记录数差1条的原因、上游填补对目标FLAG的传播规则。上述问题均没有用推测填成“已确认”。

## 9. 原文件复核

审计完成后再次计算原文件SHA-256与MD5，须与本记录一致；同时核对文件长度和修改时间。本次验证结果见`audit_manifest.json`中的`raw_preservation_verified`。
'''
(OUT/'数据审计记录.md').write_text(report, encoding='utf-8')
variable_md = '# 原始变量表\n\n对应原件：`核查资料/econ.csv`；固定数据版本v2；审计日期2026-11-05。5列原始字段的名称、顺序和原值均未修改。\n\n'
variable_md += md_table(list(variables[0]), [[v[k] for k in variables[0]] for v in variables])
variable_md += '\n\n原始记录单位：一个国家或地区×一个日度日期标签。联合键为ISO+Timestamp，本文件内唯一。日界线未确认；所有后续变量或筛选结果另存。\n'
(OUT/'原始变量表.md').write_text(variable_md, encoding='utf-8')
after = SRC.read_bytes()
assert after == raw
assert SRC.stat().st_mtime_ns == stat_before.st_mtime_ns
assert SRC.stat().st_size == stat_before.st_size
manifest['raw_preservation_verified'] = True
manifest['output_files'] = sorted(p.name for p in OUT.iterdir() if p.is_file())
(OUT/'audit_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k:manifest[k] for k in ['rows','countries','valid_targets','blank_targets','flag_cross','raw_preservation_verified','notebook_timezone_keyword_counts']},ensure_ascii=False,indent=2))
print('MKD value intervals:', [(str(a),str(b)) for a,b in intervals(x[0] for x in groups['MKD'] if x[1] is not None)])
print('Outputs:',len(list(OUT.iterdir())))
