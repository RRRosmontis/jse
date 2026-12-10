# jse

## 目录结构

- [src/](src/)：按实验存放源代码、配置和测试。
- [results/](results/)：按实验存放指标、统计表和补充结果。

文件树（以 E12 为例）：

```text
jse/
├── src/
│   ├── …
│   └── e12-label-sensitivity/
│       ├── e12_label_sensitivity.py
│       └── order_fix/
│           └── recompute.py
├── results/
│   ├── …
│   └── e12-label-sensitivity/
│       ├── label_sensitivity.csv
│       ├── proxy_correlation.csv
│       └── order_fix/
│           ├── by_country.csv
│           ├── label_sensitivity.csv
│           └── proxy_correlation.csv
├── LAYOUT.json
├── SOURCES.json
├── run_experiment.py
└── README.md
```

两边使用一致的实验目录名，例如 [E12 源码](src/e12-label-sensitivity/) 和 [E12 结果](results/e12-label-sensitivity/)。
