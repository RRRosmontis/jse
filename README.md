# jse

本地实验代码与论文附录归档。附录以 `Full Version_20261208_c421f4e` 为唯一版本依据，不混入旧本地稿。

| 目录 | 内容 |
| --- | --- |
| [appendix/full-version](appendix/full-version/) | 完整 TeX 快照及配图，保留原结构与编译入口；[附录 A–I](appendix/full-version/sections_new/appendix.tex) |
| [materials/实验交接_20261120/研究实施](materials/实验交接_20261120/研究实施/) | 数据准备、窗口构造、模型适配、训练和核验脚本 |
| [materials/next_experiments](materials/next_experiments/) | 补充实验、评分脚本及保存的结果（包括 P12 的 `e12/order_fix` 复算） |
| [materials/cdr_fusion](materials/cdr_fusion/) | 压力回放、CDR 诊断、仿真与测试 |
| [materials](materials/) | 原冻结评价、补全敏感性、外部压力及机制诊断的归档汇总 |

## 附录与实验索引

- A–C：风险推导、22 场景和风险诊断见 [CDR 代码](materials/cdr_fusion/) 与 [压力评价结果](materials/final_2024_external_pressure/) 。历史 Bentkus 数值为开发诊断。
- D：归一化与分层见 [E7](materials/next_experiments/e7/) 和 [Holm 校正 E2](materials/next_experiments/e2/)。
- E–F：窗口、预处理与模型适配见 [主实验工程](materials/实验交接_20261120/研究实施/rq1_deep_models/)；置换与容量匹配见 [E10](materials/next_experiments/e10/) 和 [E2a](materials/next_experiments/e2a/)。
- G–H：见 [补全与冻结评分](materials/final_2024_completed_sensitivity/)，[跨年归因 E4](materials/next_experiments/e4/)，[代理标签 E12](materials/next_experiments/e12/order_fix/)，[跨地区 ARX E14](materials/next_experiments/e14/)；I 为文献比较。

## 归档范围

[SOURCES.json](SOURCES.json) 记录每个收录文件在原项目下的位置。第一方 Python 副本去掉三引号说明与装饰分隔线，保留有用的 `#` 注释。结果文件和 TeX 快照按原样保留。

本仓库不是完全自包含的重跑环境：不打包原始输入、逐样本预测归档、模型权重或第三方模型代码；主实验工程的上游版本清单和现有获取脚本随源码保存。部分脚本依赖原目录下未随仓库分发的输入，部分正式训练、置换和压力运行的执行记录仍在原运行环境。未核实本仓库可从零重现全部论文结果；保留各实验原有协议及已知边界，不把探查性结果等同于正文主评价。
