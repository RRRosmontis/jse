
from pathlib import Path
import json
import zipfile
import pandas as pd
from build_data_readiness import HERE, ROOT, SOURCE_URLS, PSR, sha, write_json, write_csv

BASE=HERE/'data_readiness/20261109'
DATA=BASE/'prepared_v1'
DOC=BASE/'交付材料'

def md_table(frame):
    def safe(x):
        if pd.isna(x):return ''
        return str(x).replace('|','/').replace('\n',' ')
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+''.join('| '+' | '.join(safe(v) for v in row)+' |\n' for row in frame.itertuples(index=False,name=None))

def variable_rows():
    rows=[]
    def add(name,role,unit,source,rule,missing,status,code):
        rows.append(dict(变量=name,用途=role,单位=unit,来源=source,构造与时间口径=rule,
                         缺失处理=missing,状态=status,程序字段=code))
    add('消费侧日均碳强度','预测目标','kg CO2/MWh','ECON v2',
        'D、D+1、D+2分别作为h1/h2/h3目标。原日期标签保持不变。',
        '缺标签不插补、不评分。','三国2019—2023有值；日界线待确认','targets.reference_ci')
    add('历史本国碳强度','本地输入','kg CO2/MWh','ECON v2',
        '截止日c=D-2；c、c-1、c-5、c-7、c-14的历史值。',
        '保留NaN，不从未来回填。','已生成','local_lag{0,1,5,7,14}')
    add('历史碳强度均值和波动','本地输入','kg CO2/MWh','ECON v2',
        '截至c的7/28日滚动均值及样本标准差，须满窗口。',
        '任一日缺失则该窗口保留NaN。','已生成','local_{mean,std}{7,28}')
    add('日历','已知输入','类别/无量纲','日期计算',
        '第一预测日D的星期、月份、年周期sin/cos。当前矩阵三步长共用D日历。',
        '合法日期不缺；节假日未纳入。','已生成','dow,month,annual_sin,annual_cos')
    add('本国历史实际总负荷','本地输入','MWh/日','ENTSO-E A65/A16',
        '原始MW按时长积分，UTC完整24小时才形成日能量。使用c及c-1/5/7/14。',
        '不足全天保留NaN，不放大成全天，不由发电平衡替代。','已下载并派生','energy_load_lag{0,1,5,7,14}')
    add('负荷均值和波动','本地输入','MWh/日','ENTSO-E A65/A16',
        '截至c的7/28日滚动均值和样本标准差，满窗口。',
        '缺窗口保留NaN。','已生成','energy_load_{mean,std}{7,28}')
    for p,cn in PSR.items():
        add(cn+'发电量（'+p+'）','本地输入','MWh/日','ENTSO-E A75/A16 '+p,
            '只取发电侧PSR；原始净MW积分，完整24小时成日。输入为c及c-5。',
            '未报告不填0；训练期全空列不进入模型，其他缺失留NaN。',
            '逐国逐年覆盖见年度覆盖表；不假定各国都有该类型',f'energy_gen_{p}_lag{{0,5}}')
    add('邻国历史消费侧强度','跨境输入','kg CO2/MWh','ECON v2',
        '固定候选邻国的c、c-1、c-5、c-7强度。',
        '保留NaN；不使用邻国目标日实际强度。','已生成','neighbor_{ISO}_lag{0,1,5,7}')
    add('分方向历史流入电量','跨境输入','MWh/日','ENTSO-E A11/A16',
        '18个配置方向，c与c-5；原始MW积分。不是全国进口总量。',
        '不足全天、无匹配均留NaN。反向不能代替本方向缺失。','已生成','flow_{ISO}_lag{0,5}')
    add('流入加权邻国强度','跨境派生输入','kg CO2/MWh','历史流量 × 邻国强度',
        'sum(flow_j*CI_j)/sum(flow_j)，同一c日；所有配置边和CI齐全且分母>0。',
        '条件不满足留NaN；不将部分边权重称作全国碳强度。','沿用首轮定义；已查无负流量小时','import_weighted_neighbor_ci')
    add('本地及跨境输入缺失比例','可靠性输入','0—1','输入是否可见',
        '只由截止时点内的特征空值计算；发电类型集合仅由训练期确定。',
        '全20类型缺失比例仅审计，不进模型；缺失率不是故障概率。','已生成','q_local_missing,q_cross_missing,q_load_missing,q_energy_gen_missing_training_types')
    add('完整小时数和可见源数','可靠性输入','小时/个','解析覆盖',
        '截止日完整负荷小时数、截止日有值的配置流向数。',
        '观测数量0只代表无完整记录，不代表物理量0。','已生成','q_load_complete_hours,q_flow_sources_observed')
    add('最近非空负荷的信息龄期','可靠性输入','日','历史非空日期',
        'D减去不晚于c的最近完整负荷日期。只前传日期，不填数值。',
        '没有历史完整日期则NaN。','已生成；不是数据真实发布滞后','q_load_age_days')
    add('人工跨境延迟龄期','压力情景输入','日','实验情景配置',
        '首轮正常2日，额外延迟7日时为9日；是已知模拟条件。',
        '不冒充从历史API重建的发布时间。','首轮已实现','q_cross_feed_age_days')
    add('目标FLAG','训练敏感性/事后分层','N/F','ECON v2',
        'N原有，F填补状态；目标日标记不作为预测输入。',
        'N也须检查Value非空；不将F称作任意异常。','本轮三国训练F=0，不能据此检验降权','target_FLAG_after_observation')
    add('任务量、到达、截止、容量','决策情景参数','MWh/日/日期','研究者设定',
        '首轮每日1MWh任务，3日完成，每日容量1.5MWh。',
        '不来自ENTSO-E，不声称企业实测；各模型同一任务。','沿用，后续做参数敏感性','arrival_mwh,deadline_days,capacity_mwh')
    return pd.DataFrame(rows)

def main():
    DOC.mkdir(parents=True,exist_ok=True)
    checks=json.loads((DATA/'verification.json').read_text(encoding='utf-8'))
    cov=pd.read_csv(DATA/'coverage_by_country_year_variable.csv')
    feature_sets=json.loads((DATA/'feature_sets.json').read_text(encoding='utf-8'))
    variables=variable_rows()
    write_csv(DOC/'01_变量总表.csv',variables)
    sources=[]
    descriptions={
        'ECON':'固定v2 DOI；原件SHA256已核验；许可见已保存Zenodo元数据CC BY 4.0。',
        'ECON_PAPER':'消费侧平均CO2核算量和FLAG含义；没有证实日度时区或逐条历史可得性。',
        'LOAD':'实际总负荷包括网络损耗、扣除储能吸收；H+1为公布要求，历史值可能修订。',
        'GENERATION':'分能源净发电MW，可包含估算及后续结算修订；不等同一次发布值。',
        'FLOW':'物理流为时段平均净MW；方向、直流测量端和损耗须记录。',
        'PSR':'能源代码名称的依据；B10发电侧与抽水消费侧不能混合。',
        'EIC':'10Y1001A1001A83F是Germany；10Y1001A1001A82H是DE-LU，不能混用。',
        'NA':'未收到、未配置及原报告0含义不同；XML空档不能直接推定物理0。',
        'TIME':'请求起止须考虑时区与夏令时，不能按全年固定24个当地小时。'}
    for k,u in SOURCE_URLS.items():sources.append(dict(证据编号=k,依据=descriptions[k],官方链接=u,核查状态='本次浏览核查；ECON许可复核既有官方元数据'))
    source_frame=pd.DataFrame(sources)
    write_csv(DOC/'02_来源与证据.csv',source_frame)
    write_json(DOC/'02_来源与证据.json',sources)
    issues=pd.DataFrame([
        ['Q01','碳强度日界线','未确认','不能称UTC标签严格匹配','向数据发布者确认切日时区、区间端点及DST；已有UTC/CET两套输入供敏感性','正式时区一致结论'],
        ['Q02','历史首次可得性','未确认','不能称真实在线回放','统一采用最终版本历史值及D-2假设；再检验D-3/D-7。若要在线回放须另取历史版本档案','实时部署结论'],
        ['Q03','未报告发电类型','含义未确认','不能补0或据此算全国占比','分类型保留NaN；训练全空列排除并记录。若要全国完整占比，需核实装机与供数范围','完整能源占比与标签重建'],
        ['Q04','跨境网络边界','固定部分边界','不能称全国完整进口','18个配置流入方向保留；新增邻国按事先机制和覆盖确定，不能看2024效果选择','全国进口权重解释'],
        ['Q05','最终国家和2024输入','尚未开展','目前只有三国开发输入包','先确定方法和国家，再下载其2024输入；2024模型比较保持未运行','最终独立测试'],
        ['Q06','目标FLAG样本不足','已知限制','三国所选训练期F=0，无法检验F降权','主线研究输入可靠性；若保留FLAG子问题需另定足够F样本与样本量对照','FLAG降权有效性结论'],
        ['Q07','ENTSO-E原始文件再分发许可','未逐项复核','当前交付不附大批原始XML','论文标明平台和原始所有者；公开原始数据前核对具体数据项及所有者授权','公开分发原始XML'],
    ],columns=['编号','事项','状态','影响','建议处理','暂不能支持的结论'])
    write_csv(DOC/'03_待确认事项.csv',issues)
    countries={'FRA':'法国','DEU':'德国','BEL':'比利时'}
    inventory=[]
    rawmanifest=json.loads((DATA/'source_manifest.json').read_text(encoding='utf-8'))
    for country,name in countries.items():
        g=cov[cov.country==country]
        load=g[g.variable=='load_mwh']
        active=[p for p in PSR if any(x.startswith(f'energy_gen_{p}_') for x in feature_sets[country]['L1_local_energy'])]
        inventory.append(dict(国家=name,代码=country,开发年份='2019—2023',负荷完整日数=int(load.complete_days.sum()),
            负荷总日数=int(load.days.sum()),负荷覆盖率=float(load.complete_days.sum()/load.days.sum()),
            训练期可用能源类型数=len(active),类型=','.join(active),模型输入状态='已生成，尚未训练新增变量模型'))
    inv=pd.DataFrame(inventory)
    write_csv(DOC/'04_三国数据准备汇总.csv',inv)
    gaps=cov[cov.missing_days>0].copy()
    gaps['处理规则']='保留NaN；不默认物理零；训练全空特征排除并记录'
    gaps['单位说明']='缺失日仅为国家×变量×日，不可跨变量相加当作独立样本数'
    write_csv(DOC/'05_逐国逐年变量缺口.csv',gaps)
    daily=pd.read_csv(DATA/'daily_local_inputs.csv',parse_dates=['date'])
    feature_panel=pd.read_csv(DATA/'features_clean.csv')
    runs=[]
    for country,g in daily.groupby('country',sort=False):
        g=g.sort_values('date').set_index('date')
        for v in [n for n in g if n=='load_mwh' or n.startswith('gen_')]:
            valid=g[v].notna()
            first,last=(g.index[valid].min(),g.index[valid].max()) if valid.any() else (pd.NaT,pd.NaT)
            missing=g.loc[~valid].index
            if not len(missing):continue
            segments=pd.Series(missing).groupby(pd.Series(missing).diff().dt.days.ne(1).cumsum())
            for _,s in segments:
                a,b=s.min(),s.max()
                shape='全期未观察到' if not valid.any() else ('首个报告前' if b<first else ('末次报告后' if a>last else '首末报告之间'))
                runs.append(dict(country=country,variable=v,gap_start=str(a.date()),gap_end=str(b.date()),
                    variable_days=len(s),shape=shape,physical_meaning='未知；不按形态推定物理零',rule='保留NaN'))
    write_csv(DOC/'10_缺口日期与形态.csv',runs)
    write_csv(DOC/'11_法国负荷缺日明细.csv',daily[(daily.country=='FRA')&daily.load_mwh.isna()][['country','date','load_mwh']])
    effects=[]
    for country,g in feature_panel.groupby('country',sort=False):
        active=feature_sets[country]['L1_local_energy']
        load_cols=[n for n in active if n.startswith('energy_load_')]
        gen_cols=[n for n in active if n.startswith('energy_gen_')]
        for split,section in g.groupby('split',sort=False):
            effects.append(dict(country=country,split=split,input_rows=len(section),
                rows_with_missing_load_features=int(section[load_cols].isna().any(axis=1).sum()),
                rows_with_missing_active_generation_features=int(section[gen_cols].isna().any(axis=1).sum()),
                treatment='保留共同起日；模型缺失分支；本表不统计目标缺失'))
    write_csv(DOC/'12_缺失影响输入行数.csv',effects)
    cov_cn=cov[['country','year','variable','complete_days','missing_days','days','coverage']].rename(columns={
        'country':'国家代码','year':'年份','variable':'变量','complete_days':'完整日数','missing_days':'缺失日数','days':'总日数','coverage':'完整率'})
    write_csv(DOC/'06_年度覆盖.csv',cov_cn)
    sample=pd.read_csv(DATA/'sample_alignment.csv')
    show=['country','first_target_date','issue_time_utc','cutoff_date','local_lag0','energy_load_lag0','q_load_age_days']
    write_csv(DOC/'07_日期对齐抽查.csv',sample[show])
    source_counts=pd.Series([x.get('kind','unknown') for x in rawmanifest]).value_counts().to_dict()
    report=f'''# 先读我：变量与数据口径准备结果

本项对应“补齐正式实验所需的变量和数据口径”。工作于2026年11月9日启动，2026年11月10日完成本次交付，补齐法国、德国、比利时2019—2023年的开发输入。目录日期为启动批次日期。该包完成变量准备，不代表正式论文实验或创新效果已经验证。

## 已完成

1. 下载43份新的官方响应：15份年度实际负荷、法国/比利时4份年度发电、德国24份月度发电。首次37份成功、6份网络错误，6份重试均成功；两次清单保留。
2. 复用42份2019—2021年本地发电原件和90份跨境流响应。90份流包括既有无匹配响应，仍保留未知。德国使用国家EIC，不替换成德国—卢森堡竞价区。
3. 制作{len(variables)}项变量说明及逐特征清单，分别写明预测目标、本地输入、跨境输入、可靠性输入、事后FLAG和决策参数。
4. 导出{checks['daily_country_rows']:,}条三国日度记录、{checks['input_matrix_rows']:,}条输入行、{checks['target_rows']:,}条三步长目标记录。输入与目标另表保存，按国家和第一预测日关联。最终日期不晚于2023-12-31。
5. 小时完整才积分成日量，缺值不填0，原报告0保留。形成UTC日与Europe/Paris当地日两套本地和跨境派生表。当地日按23/24/25小时处理，数据起始边界没有前一日小时的当地日保持缺失。
6. 模型特征分组已保存：历史与日历、本地能源增强、仅邻国强度、仅物理流、全部跨境、跨境加输入质量。只剔除训练期全空的新变量列，名单可追溯。

## 各国准备情况

{md_table(inv.drop(columns=['类型']))}

各PSR的覆盖差异见06_年度覆盖.csv。能源类型数只代表训练时观测到的类型，不证明国家全部发电类型已齐全。当前使用分类型发电量表达结构信息，尚不计算未经证实的全国发电占比。法国负荷25个不完整日保持缺失，日期见11_法国负荷缺日明细.csv；并非整年文件下载失败。各类缺口起止及形态见10_缺口日期与形态.csv，输入受影响行数见12_缺失影响输入行数.csv。

## 你先打开什么

- 阅读本文件，了解已完成和未确认内容。
- 打开01_变量总表.csv或配套Excel，逐项看“用途、单位、构造与时间口径、缺失处理”。
- 打开07_日期对齐抽查.csv，练习解释第一预测日D、发报时间D-1日18:00 UTC、输入截止日D-2。
- 03_待确认事项.csv列出了尚未取得证据的边界，无需手工改原始数据。

## 数据文件怎样使用

prepared_v1/daily_local_inputs.csv：三国UTC日度历史碳强度、事后FLAG、负荷和20种能源的发电量。FLAG与同日参考值仅供审计，不可把整个表当成未经选择的预测输入。

prepared_v1/features_clean.csv：正常观测条件下可送入下一轮模型的候选历史输入，带country、first_target_date、issue_time_utc、cutoff_date、split。每个国家具体输入列由feature_sets.json指定，禁止把所有数值列直接整表喂给模型。

prepared_v1/targets.csv：h=1/2/3的对应日期与消费侧强度，不包含2024目标。h=1预测D，h=2预测D+1，h=3预测D+2。目标是官方参考核算值。

prepared_v1/hourly_local_mw.csv：本地小时中间表，单位MW。daily表是MWh，不能把两个单位混写。完整日定义和日界线敏感性规则见08_数据处理与可得性规则.md。

prepared_v1/daily_incoming_flow_utc_mwh.csv与daily_incoming_flow_cet_mwh.csv：18个固定流入方向的UTC/当地日积分结果。UTC重新计算结果已逐值核对首轮工程的既有日流量。

## 当前可以进入哪一步

可以进入“相同模型、共同日期下的输入消融实验”，比较本地能源增强后，邻国强度和物理流是否仍有新增价值。本项没有重新训练模型，也没有改写首轮实验结果。随机缺失、连续中断与延迟特征必须在每次情景中从源序列重新构造，本包正常输入矩阵不能直接改个缺失率名称就当压力实验。

正式结论仍受日界线、历史首次可得性和网络范围约束。暂以“最终版本历史数据、保守滞后假设下的回溯研究”表述。最终国家扩展和2024输入下载在方法固定后继续，不因为本包完成便声称28国正式数据均齐备。

## 保全和复核

全部原件SHA256在处理前后匹配；原始econ.csv和既有XML未覆盖；没有把未知值补0；没有运行2024预测或评分。来源清单记录{checks['source_files']}个原始/派生输入文件条目，分组为{source_counts}。重复数值的同一时段仅计一次，冲突值停止处理并要求核实，不相加。另以独立实现直接从原始XML积分核对9个负荷日，并逐列核对所有新增本地滞后特征，结果一致；验证文件为independent_verification.json。

source_manifest.json和verification.json保存上述证据。新增数值数据均在本机Python处理，没有调用大模型API。
'''
    (DOC/'00_先读我_完成情况与使用顺序.md').write_text(report,encoding='utf-8')
    rules='''# 数据处理与可得性规则 v1

适用范围：三国2019—2023开发数据；最终2024方案尚未冻结。来源链接和证据含义见02_来源与证据.csv。以下分别是已核实定义、已执行规则和研究假设，不能混为历史事实。

## 1. 固定来源和键

- 消费侧碳强度：ECON-PowerCI v2，DOI 10.5281/zenodo.15987717；官方原件SHA256为6f62a712f0eddcffc587a63c5a28ffd27b26e73f9c51da4de7a3696efe600923。国家三字母代码和原日期标签是键。
- 负荷：ENTSO-E A65、processType=A16，outBiddingZone_Domain为所选国家EIC；不是A01日前预测负荷。
- 发电：A75/A16、in_Domain为国家EIC，只用inBiddingZone_Domain指示的发电侧序列。outBiddingZone消费侧单独记日志，不混入发电、不取其负数当发电。
- 物理流：A11/A16，源国out_Domain、目标国in_Domain；反方向为另一输入。保留现有18个方向，不把该候选子网称为完整全国进口。
- Germany国家码10Y1001A1001A83F；DE-LU竞价区10Y1001A1001A82H不互换。法国10YFR-RTE------C；比利时10YBE----------2。实际响应EIC逐系列断言。
- 原始响应只读；响应生成时间、查询起止和SHA256可追溯，但createdDateTime是此次响应时间，不是2019—2023逐时首次发布时间。

## 2. A01/A03解析、单位和缺失

- A01按明确位置解码；A03只在声明Period内按变点常量展开，不跨Period补值。
- 单位必须是MAW（MW）；支持15/30/60分钟。按覆盖分钟计算完整小时平均MW，小时不足60分钟不产生完整小时值。
- 在请求的UTC半开区间[start,end)内取值，避免API返回的边界扩展造成重复。相等重复值合并一次；不同值冲突停止，不用“最后一个”猜修订。
- 日能量MWh为小时平均MW乘1小时的和。UTC必须24个完整小时；当地日按Europe/Paris实际23/24/25小时。所有列按各自覆盖独立判断。
- 真实报告的0保留；任何未报告、未匹配、部分小时或部分日均留NaN。既不前后填充数值，也不用部分小时乘24，不拿反向流填本方向。
- 20种PSR是字典，不代表各国均应报告20类。训练期全空特征不进入模型，名单保留；这不是认定该类型物理发电为0。其余缺失交由LightGBM缺失分支。
- 不对未知总量求完整发电占比，不用缺能源的“已观测总和”冒充全国总发电；B10只用发电侧，抽水消费不混入。

## 3. 预测时点和目标

令D为第一预测目标日，假设发报于D-1日18:00 UTC，最近输入日期c=D-2。h1/h2/h3目标为D/D+1/D+2。每个滞后lag k取c-k，不是D-k。lag0因此已滞后D两日。

例如D=2023-01-01，发报2022-12-31 18:00 UTC，最近输入日2022-12-30；h3目标2023-01-03。滚动均值窗口截至c且只向过去延伸。已知日历可以使用D，未来实际负荷、发电、交换及邻国真实强度不作输入。

ENTSO-E的H+1是规范要求，历史返回值可能已修订；ECON论文的1日时滞也不能证明每条最终历史记录当时可见。因此D-2是本研究假设，需D-3、D-7敏感性。不能用晚于发报的最终修订FLAG假称在线特征。

ECON日度时区尚未获得发布者证实，默认对齐UTC日期仅作开发假设。本次同时生成当地日数值，供整体重建输入后的日界线敏感性；不能把UTC流量和当地日负荷拼成同一个敏感性组。敏感性也不能替代发布者的时区证实。

## 4. 数据划分与不泄漏

- 训练第一目标日：2019-02-01—2021-12-27。
- 验证第一目标日：2022-01-01—2022-12-27。
- 开发第一目标日：2023-01-01—2023-12-29。
- 边界保证上一段最晚h3标签日不晚于下一段最早输入截止日。每段国家、模型、步长共享起日，缺目标不填。
- 只按训练期“是否全空”剔除新增特征，没有按验证/开发误差选变量。缺失分母中的发电类型集合仅由训练期观测决定。2024既不训练也不评分。
- 特征、标签分表；特征清单明确排除target_FLAG、reference_ci、target_date及元数据。训练时只选feature_sets.json对应的列。
- 数值变换若后续需要拟合均值、标准差或填补器，只在训练期拟合。本次未拟合填补器，未训练新增模型。

## 5. 可靠性信息

q_*只由截至c的输入观测构造。负荷age是D减去最近完整历史负荷日期，不等同历史真实发布延迟。日期前传只为计算age，不填补负荷数值。

全20类发电缺失比例仅留作审计，模型使用训练观测到的固定类型集合分母，避免把从未存在/从未供数的类型全部称作故障。即便如此，缺失率仍只描述输入缺失，不是物理故障概率。

目标FLAG=N/F用于事后分层及具备样本时的训练敏感性，不作为预测日已知质量。人工随机缺失/连续中断/延迟与真实FLAG分开记录。

## 6. 下一轮实验接入

六组特征L0、L1、N、P、X、XQ只定义输入差异，模型家族、参数预算、目标和评价日期须一致。N是本地增强后只加邻国强度，P只加流量，X再加两者与历史加权强度。XQ检验质量特征增量；可靠性融合还须对比固定融合与相同增广。

压力情景要先作用于历史源序列，再重算所有滞后、滚动、加权和质量特征。不能在已生成矩阵上独立遮盖每行而破坏时间结构，也不能只改q_*却保留原完整值。

任务参数是模拟设定。负荷是电网实际总负荷，不是实验中每日到达的1MWh企业任务；二者不可混淆。预测比较不自动证明决策收益，仍须在同一任务与约束下独立评价。
'''
    (DOC/'08_数据处理与可得性规则.md').write_text(rules,encoding='utf-8')
    reproduction='''# 在VS Code中重建数据包

在“研究实施/创新实验工程”文件夹打开终端。原始数据路径沿用当前工作区，不能只复制本文件夹后声称原始数据已包含。

```powershell
& '.\\.venv\\Scripts\\python.exe' -X utf8 -m unittest test_data_readiness -v
& '.\\.venv\\Scripts\\python.exe' -X utf8 build_data_readiness.py --output 'data_readiness/20261109/prepared_自己的新批次'
```

新目录名必须未存在，防止覆盖旧数据包。脚本不调用网络，不需要大模型API；需要43份补充XML、42份既有本地发电XML、90份物理流响应、econ.csv及首轮v3清单/日流量原件都在原路径。

本次已执行的结果位于prepared_v1，无需再次下载即可检查或做下一轮输入对照。下载任务及两次结果清单位于上一级，密钥没有打入交付物。

文件角色：prepare_local_input_tasks.py生成有限下载计划；build_data_readiness.py生成日量及输入矩阵；test_data_readiness.py验证缺小时、原报告0、DST、冲突和历史可得性边界；make_readiness_deliverables.py生成交付说明。环境版本沿用requirements-lock.txt。
'''
    (DOC/'09_VSCode重建说明.md').write_text(reproduction,encoding='utf-8')
    # Compact, typed intermediates for a reader-facing Excel reference, not for training.
    sheets=[dict(name='变量表',headers=list(variables.columns),rows=variables.where(variables.notna(),None).values.tolist()),
            dict(name='年度覆盖',headers=list(cov_cn.columns),rows=cov_cn.where(cov_cn.notna(),None).values.tolist()),
            dict(name='待确认',headers=list(issues.columns),rows=issues.values.tolist()),
            dict(name='来源依据',headers=list(source_frame.columns),rows=source_frame.values.tolist())]
    write_json(BASE/'workbook_data.json',dict(sheets=sheets))
    write_json(DOC/'交付核验.json',dict(**checks,variable_families=len(variables),
        new_downloads=43,first_download_success=37,retry_success=6,
        original_local_generation_files=42,original_flow_responses=90,
        documentation_generated=True,scope='three-country development data readiness, not full28 formal completion'))
    print(report[:1900])

if __name__=='__main__':main()
