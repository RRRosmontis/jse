# jse

实验代码与论文结果按实验分组。附录以完整稿快照 `c421f4e` 为准，不混入旧稿。

- [src/](src/)：源码、测试和运行配置。第二层采用 `实验编号-实验名称`，如 [E12 标签敏感性](src/e12-label-sensitivity/)；无编号的主实验采用描述性名称，如 [RQ1 深度预测](src/rq1-deep-forecasting/) 和 [CDR 风险诊断](src/cdr-risk-diagnostics/)。
- [results/](results/)：保存的评分和结果，采用与源码一致的实验目录名，如 [E12 结果](results/e12-label-sensitivity/)。只有结果或只有源码的实验只出现在相应目录中。
- [完整稿与附录 A–I](results/paper-appendix/full-version/)：保留原 TeX 结构、配图及编译入口；[附录正文](results/paper-appendix/full-version/sections_new/appendix.tex)。

## 附录与实验索引

| 附录 | 主要实验与结果 |
| --- | --- |
| A–C 风险诊断与压力评价 | [CDR 源码](src/cdr-risk-diagnostics/) · [CDR 结果](results/cdr-risk-diagnostics/) · [22 场景外部压力评价](results/external-pressure-2024/) |
| D 归一化、国别分解与分层 | [E7 尺度与状态分层](results/e7-scale-and-state-strata/) · [E2 Holm 校正](results/e2-holm-correction/) |
| E–F 建模与训练设置 | [RQ1 模型训练与配置](src/rq1-deep-forecasting/) · [E10 置换诊断](results/e10-permutation/) · [E2a 容量匹配](results/e2a-capacity-matched-control/) |
| G–H 补全、跨年及稳健性 | [冻结结果](results/frozen-2024/) · [次级结果](results/secondary-2024/) · [补全结果](results/data-completion-2024/) · [E4 跨年归因代码](src/e4-cross-year-attribution/) · [E12 标签复算](results/e12-label-sensitivity/order_fix/) · [E14 外部 ARX](results/e14-external-arx/) |
| I 文献比较 | [完整稿附录](results/paper-appendix/full-version/sections_new/appendix.tex) |

## 运行归档脚本

[运行入口](run_experiment.py) 会把文件复制到独立的临时工作区，并按 [LAYOUT.json](LAYOUT.json) 恢复脚本预期的原目录关系，不改写仓库中的归档结果。例如：

```sh
python run_experiment.py src/cdr-risk-diagnostics/test_cdr_core.py
```

如需补充输入，先运行 `python run_experiment.py` 创建独立工作区，按原相对路径补齐文件，再用 `python run_experiment.py --workspace /path/to/workspace src/experiment/script.py` 运行。原始输入、逐样本预测归档、模型权重及第三方模型代码不在本仓库中；新布局不改变既有运行依赖。[SOURCES.json](SOURCES.json) 记录各文件来源。
