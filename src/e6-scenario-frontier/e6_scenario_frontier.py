#!/usr/bin/env python3

from __future__ import annotations
import argparse, io, json, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

COUNTRIES = ["FRA", "DEU", "BEL"]
METHODS = {"local_alpha0": "完全本地回退",
           "fixed_R_02": "固定残差",
           "pressure_fixed_alpha": "压力固定权重",
           "mono_full": "动态调权"}
LEVELS = [
    ("自然", [("natural", 0)]),
    ("随机缺失", [("random10", 1), ("random30", 2), ("random50", 3)]),
    ("连续中断", [("block1", 5), ("block3", 6), ("block7", 7)]),
    ("额外延迟", [("delay1", 9), ("delay3", 10), ("delay7", 11)]),
]
LEVEL_INDEX = {name: x for _, group in LEVELS for name, x in group}
LEVEL_LABEL = {"natural": "自然", "random10": "10%", "random30": "30%", "random50": "50%",
               "block1": "1日", "block3": "3日", "block7": "7日",
               "delay1": "1日", "delay3": "3日", "delay7": "7日"}


def scenario_base(name: str) -> str:
    if name == "natural":
        return "natural"
    for prefix in ("random10", "random30", "random50", "block1", "block3", "block7",
                   "delay1", "delay3", "delay7"):
        if name == prefix or name.startswith(prefix + "_p"):
            return prefix
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.root
    econ = pd.read_csv(root / "实验交接_20261120/核查资料/econ.csv")
    econ["target_date"] = pd.to_datetime(econ["Timestamp"], format="%Y/%m/%d", errors="raise")
    labels = econ[econ.ISO.isin(COUNTRIES)][["ISO", "target_date", "Value"]].rename(
        columns={"ISO": "country", "Value": "y"})
    labels = labels[(labels.target_date >= "2024-01-01") & (labels.target_date <= "2024-12-31")]
    rows = []
    tar_path = root / "next_experiments/inputs/remote_pressure_method_predictions_20261125.tar.gz"
    with tarfile.open(tar_path, "r:gz") as archive:
        members = [m for m in archive.getmembers() if m.isfile()
                   and len(Path(m.name).parts) == 4 and Path(m.name).parts[0] == "tasks"
                   and Path(m.name).parts[2] == "method_predictions" and m.name.endswith(".csv")]
        for member in members:
            frame = pd.read_csv(io.BytesIO(archive.extractfile(member).read()),
                                parse_dates=["target_date"])
            frame = frame.merge(labels, on=["country", "target_date"], how="left", validate="many_to_one")
            if frame.y.isna().any():
                raise ValueError(member.name)
            for column, label in METHODS.items():
                frame["abs_error"] = (frame[f"pred__{column}"] - frame.y).abs()
                grouped = frame.groupby(["backbone", "training_mode", "country", "scenario", "seed"],
                                        as_index=False).abs_error.mean()
                grouped["method"] = label
                rows.append(grouped)
    errors = pd.concat(rows, ignore_index=True)
    errors["level"] = errors.scenario.map(scenario_base)
    errors["x"] = errors.level.map(LEVEL_INDEX)
    errors["mae"] = errors.abs_error
    summary = errors.groupby(["backbone", "training_mode", "country", "method", "level", "x"],
                             as_index=False).agg(mae=("mae", "mean"), mae_min=("mae", "min"),
                                                 mae_max=("mae", "max"), n=("mae", "size"))
    summary.to_csv(args.output / "scenario_frontier.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for candidate in ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"]:
        if Path(candidate).exists():
            font_manager.fontManager.addfont(candidate)
    plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 7.2
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.5), sharex=True)
    colors = {"完全本地回退": "#4D4D4D", "固定残差": "#1F77B4",
              "压力固定权重": "#2CA02C", "动态调权": "#D62728"}
    for row, backbone in enumerate(["msgnet", "timexer"]):
        for col, country in enumerate(COUNTRIES):
            ax = axes[row, col]
            block = summary[(summary.backbone == backbone) & (summary.country == country) &
                            (summary.training_mode == "natural")]
            for method, color in colors.items():
                part = block[block.method == method].sort_values("x")
                ax.plot(part.x, part.mae, color=color, lw=1.3, label=method)
                ax.fill_between(part.x, part.mae_min, part.mae_max, color=color, alpha=0.12, lw=0)
            for boundary in (3.8, 7.8):
                ax.axvline(boundary, color="#BBBBBB", lw=0.6, ls=(0, (2, 2)))
            ax.set_title(f"{'MSGNet' if backbone == 'msgnet' else 'TimeXer'}–{country}", fontsize=8)
            ax.grid(True, color="#EEEEEE", lw=0.5)
            ax.set_xticks([0, 1, 2, 3, 5, 6, 7, 9, 10, 11])
            ax.set_xticklabels(["自然", "10", "30", "50", "1", "3", "7", "1", "3", "7"],
                               fontsize=6.0)
            if col == 0:
                ax.set_ylabel("MAE (kg CO$_2$/MWh)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(args.output / "scenario_frontier.pdf", bbox_inches="tight")
    fig.savefig(args.output / "scenario_frontier.png", dpi=220, bbox_inches="tight")
    payload = {"status": "complete", "rows": int(len(summary)),
               "scenarios": int(errors.scenario.nunique()),
               "backbones": sorted(errors.backbone.unique().tolist()),
               "methods": list(METHODS.values()),
               "note": "Bands are min-max over training seeds and perturbation seeds at each severity level."}
    (args.output / "result_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
