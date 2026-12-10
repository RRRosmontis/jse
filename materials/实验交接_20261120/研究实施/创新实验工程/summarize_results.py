from run_experiments import *
import zipfile,platform

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);args=ap.parse_args();p=Path(args.run).resolve()
 assert (p/'verification.json').exists() and (p/'reliability_gate/verification.json').exists()
 pred=pd.read_csv(p/'reliability_gate/predictions_2023_with_gate.csv',parse_dates=['origin_date','target_date','cutoff_date'])
 metrics=pd.read_csv(p/'reliability_gate/forecast_metrics.csv')
 macro=metrics[metrics.horizon==1].groupby(['scenario','model']).agg(MAE=('MAE','mean'),RMSE=('RMSE','mean')).reset_index()
 macro.to_csv(p/'macro_h1_summary.csv',index=False,encoding='utf-8-sig')
 decisions=pd.concat([pd.read_csv(p/'decision_metrics.csv'),pd.read_csv(p/'reliability_gate/decision_metrics.csv')],ignore_index=True).drop_duplicates(['country','scenario','stress_seed','model'])
 references=[]
 for country in COUNTRIES:
  truth=pred[(pred.country==country)&(pred.model=='latest')&(pred.scenario=='clean')&(pred.horizon==1)].sort_values('origin_date').reference.to_numpy()
  T=len(truth);J=T-2;slots=[(j,d) for j in range(J) for d in range(j,j+3)]
  eq=np.zeros((J,len(slots)));ub=np.zeros((T,len(slots)))
  for k,(j,d) in enumerate(slots):eq[j,k]=1;ub[d,k]=1
  cost=[truth[d] for j,d in slots];sol=linprog(cost,A_eq=eq,b_eq=np.ones(J),A_ub=ub,b_ub=np.full(T,1.5),bounds=(0,None),method='highs')
  assert sol.success
  assert np.max(np.abs(eq@sol.x-1))<1e-7 and np.max(ub@sol.x)<=1.5+1e-7
  ideal=float(sol.fun);selected=decisions.country==country
  decisions.loc[selected,'global_perfect_information_kg']=ideal
  decisions.loc[selected,'vs_global_perfect_information_kg']=decisions.loc[selected,'emissions_kg']-ideal
  assert (decisions.loc[selected,'vs_global_perfect_information_kg']>=-1e-6).all()
  references.append(dict(country=country,jobs=J,total_energy_mwh=J,global_oracle_emissions_kg=ideal,all_constraints_pass=True,note='Offline ideal knows future arrivals and intensities; gap is not entirely attributable to forecast error.'))
 csvout(p/'global_reference_checks.csv',references);decisions.to_csv(p/'all_decision_metrics.csv',index=False,encoding='utf-8-sig')
 # Independent-environment saved-model reload and clean prediction spot check.
 df=pd.read_csv(ROOT/'核查资料/econ.csv');df['date']=pd.to_datetime(df.Timestamp,format='%Y/%m/%d');df=df[df.date<'2024-01-01']
 y=df.pivot(index='date',columns='ISO',values='Value').asfreq('D');flow=pd.read_csv(p/'daily_incoming_flow_mwh.csv',index_col=0,parse_dates=True)
 max_diff=0.
 for c in COUNTRIES:
  dates=pd.date_range('2023-01-01','2023-01-05');f=features(y,flow,c,dates,'clean',0)
  for h in [1,2,3]:
   for model in MODELS:
    loaded=lgb.Booster(model_str=(p/'models'/f'{c}_h{h}_{model}.txt').read_text(encoding='utf-8'))
    values=loaded.predict(f[columns(f,model)],num_threads=2)
    reference=pred[(pred.country==c)&(pred.horizon==h)&(pred.model==model)&(pred.scenario=='clean')].sort_values('origin_date').prediction.to_numpy()[:5]
    max_diff=max(max_diff,float(np.max(np.abs(values-reference))))
 assert max_diff<1e-9
 dump(p/'independent_environment_checks.json',dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,lightgbm=lgb.__version__,reload_models_checked=54,max_prediction_difference=max_diff,platform=platform.platform(),holdout2024_scored=False))
 names=['latest','weekly','A_local','B_cross','D_cross_quality','E_reliability_gate','F_static_blend']
 table=macro[macro.model.isin(names)].pivot(index='scenario',columns='model',values='MAE')
 lines=['# 新研究路线：首轮开发实验结果','',
  '日期：2026年11月7日。已经停止继续复现CFCG；本轮从已完成的数据审计和简单基准接续，实际完成日度预测、可靠性压力测试、可靠性融合和三日滚动用能安排。结论属于开发阶段，未开启2024最终保留测试。','',
  '## 已完成的实验','',
  '- 法国、德国、比利时，2019—2021训练、2022验证、2023开发。三国沿用原流程候选，尚不是按全面数据条件确定的最终国家集合。边界留出标签可得性隔离：训练/验证最后预测起日均为12月27日，三日最远标签为12月29日。',
  '- 读取官方ECON-PowerCI v2参考目标；实际使用18个入境方向的2019—2023物理流（90份响应），其中2022—2023的36份为本轮新取得。2019的无数据响应保留NaN，没有直接填零。',
  '- 54个LightGBM模型：3国×3步长×6种训练方案。最多400轮，在2022验证集早停；没有用2023拟合权重或调参。每国、步长、条件和模型共享363个开发预测起日。',
  '- 自然可用输入条件、30%人工随机缺失、每28日中断7日、延迟7日；后三类各3个固定种子。压力只作用于跨境输入，本地输入保持原观测，因此C与A的本地质量特征恒定，不能将C作为已充分检验的本地可靠性创新。',
  '- 可靠性融合E：按缺失程度和龄期在本地A与跨境B之间选权重；固定融合F为对照。E/F在看到首轮2023开发表现后追加，所有权重仅用2022选择；这是明确记录的开发迭代，不能称作全部实验前预注册。',
  '- 每日到达1MWh可延期任务，3日内完成，每日容量1.5MWh；逐日重算，仅执行当天。每国共361MWh，各模型/压力条件用同一批任务。压力决策先用种子11；预测评价保留3种子。','',
  '## 一天预测MAE','',
  '单位kg CO₂/MWh。对三国等权、同一条件内对种子等权；不是百分比准确率。简单基准因本轮共同预测起日为363天，与旧365天记录不可直接混用。','',
  '| 条件 | 最近可用值 | 本地A | 跨境B | 质量特征D | 可靠性融合E | 固定融合F |','|---|---:|---:|---:|---:|---:|---:|']
 for s,r in table.iterrows():lines.append('| '+s+' | '+' | '.join(f'{r[m]:.4f}' for m in ['latest','A_local','B_cross','D_cross_quality','E_reliability_gate','F_static_blend'])+' |')
 lines += ['', '本轮跨境B与质量特征D没有普遍超过本地A；可靠性融合E也没有在所有条件优于固定融合F。不能据此宣称核心创新已成立。延迟条件下E相对F的MAE差约−0.1242，种子11的14日块抽样95%区间约[−0.3158,0.0688]，跨0，平均改善的统计证据不足。E相对B的差约−0.7484，区间约[−1.5819,0.0769]也跨0。','',
  '延迟7日是确定性情景，种子11/22/33产生相同输入，不是3次独立重复；保留统一输出结构，但不得把它们当作三倍独立样本。随机缺失和中断相位才随种子变化。','',
  '### 正常输入条件逐国结果','',
  '| 国家 | 最近可用值 | 本地A | 跨境B | 可靠性融合E |','|---|---:|---:|---:|---:|']
 for c in COUNTRIES:
  g=metrics[(metrics.country==c)&(metrics.horizon==1)&(metrics.scenario=='clean')].set_index('model')
  lines.append('| '+c+' | '+' | '.join(f'{g.loc[m,"MAE"]:.4f}' for m in ['latest','A_local','B_cross','E_reliability_gate'])+' |')
 lines += ['', '法国本地模型未超过最近可用值基准；德国、比利时在本轮超过该基准。F降权敏感性在这三国所选训练期遇到F样本数为0，因而与不降权相同，不能用于证明质量策略有效。','',
  '## 决策结果：正常输入条件','',
  '以下为相对到达即执行的模拟核算排放下降百分比。负值表示更差；情景不是企业实测，不代表系统边际减排。','',
  '| 国家 | 本地A | 跨境B | 质量特征D | 可靠性融合E | 固定融合F |','|---|---:|---:|---:|---:|---:|']
 for c in COUNTRIES:
  g=decisions[(decisions.country==c)&(decisions.scenario=='clean')].set_index('model')
  lines.append('| '+c+' | '+' | '.join(f'{g.loc[m,"vs_fixed_percent"]:.3f}%' for m in ['A_local','B_cross','D_cross_quality','E_reliability_gate','F_static_blend'])+' |')
 lines += ['', '完整条件、逐日执行量和约束检查均已保存。除滚动真实未来参照外，另求解同任务的全局完全信息下界，核对所有策略排放均不低于该下界。全局参照多知道未来到达与强度，差距不能全部归因于预测误差。','',
  '## 下一步由这些结果决定的工作','',
  '1. 先扩展覆盖充分且互联关系明确的国家和开发年份，保留当前三国失败结果；不根据2024成绩选国。单一2023年不足以支持稳定改善。',
  '2. 增加本地发电、负荷以及跨境信息的消融对照，判断当前增益有限来自输入信息不足还是可靠性机制。现有本地A仅历史强度与日历，不是完整能源信息模型。',
  '3. 重点验证信息延迟条件下的机制和边界，同时保留固定融合对照；不能把退回本地模型的作用全称为质量自适应贡献。',
  '4. FLAG训练策略需要含足够F记录的预先确定样本及样本量匹配对照；人工输入缺失不能冒充真实F记录。',
  '5. 核实日界线和历史可得性假设，固定最终方法、国家与规则后再运行2024。当前标签为修订后的日度参考值，不能称真实在线回放。','',
  '## 文件入口','',
  '- protocol.json：本轮数据边界、特征、参数、压力和决策设定。',
  '- predictions_2023.csv、reliability_gate/predictions_2023_with_gate.csv：逐条预测、参考值、信息截止日与事后FLAG。',
  '- forecast_metrics.csv、paired_block_intervals.csv：逐国逐步长误差及14日时间块2000次配对区间；融合结果在reliability_gate下。',
  '- all_decision_metrics.csv：所有决策比较及全局参照差；decision_daily_allocations.csv保存逐日用电和约束，融合决策在reliability_gate下。',
  '- source_manifest.json、flow_coverage.csv：原文件身份、流向覆盖；原件未覆盖。',
  '- models/、training_records.json、console.log：模型、实际早停轮数、训练FLAG数量及日志。',
  '- verification.json、independent_environment_checks.json：原件保全、共同日期、模型重载、2024封存和约束检查。',
  '失败/停止记录：development_v1因LightGBM原生保存接口不支持当前中文路径而停止，改用Python写模型字符串；development_v2在加强划分边界隔离后停止。仅development_v3与其reliability_gate子目录为本次交付结果，旧目录不混入分析。']
 (p/'首轮新研究实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (HERE/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True,encoding='utf-8'),encoding='utf-8')
 target=HERE.parent/'创新实验工程_首轮开发结果.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for f in HERE.rglob('*'):
   if not f.is_file():continue
   rel=f.relative_to(HERE)
   if any(x in ['.venv','runtime_packages','__pycache__'] for x in rel.parts):continue
   if rel.parts[0]=='runs' and (len(rel.parts)<2 or rel.parts[1]!=p.name):continue
   z.write(f,'innovation_project/'+rel.as_posix())
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 print('Report:',p/'首轮新研究实验报告.md');print('Package:',target,'bytes',target.stat().st_size)

if __name__=='__main__':main()
