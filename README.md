# POMAE 开源发布包

配套论文：*Physics-operator-guided multimodal autoencoder for interpretable early warning of lithium-ion battery thermal runaway*（稿件在投）。

本目录只收录**汇总层面的可复现材料**：逐折指标、基线对照、ECM 拟合误差汇总，以及生成这些数字的统计与绘图脚本。原始电池记录、模型权重与逐窗口时序文件未包含在本包内，获取方式见文末。

## 目录

```
开源发布/
├── README.md
├── MANIFEST.csv          每个文件的字节数与 sha256 前 16 位
├── data/
│   ├── ablation_summary.csv              组件消融的主表（四折合并，含误报率、召回率、F1）
│   ├── ablation_all_folds.csv            逐折逐配置的中间结果
│   ├── baseline_vs_full_audit.csv        完整模型与各基线的逐项对照
│   ├── evaluation_protocol_by_fold.csv   每折的试验划分与评估元数据
│   ├── ecm_fit_metrics_fault.csv         故障窗口的二阶 RC 拟合误差
│   └── ecm_fit_metrics_test_normal.csv   正常测试窗口的拟合误差
└── code/
    ├── audit_window_scores.py            复核已保存的逐窗口分数与阈值判定
    ├── check_baseline_precision.py       基线方法的精度检查
    ├── fold_dropout_sensitivity.py       留一折敏感性分析
    ├── physics_false_positive_probe.py   物理判据对误报的影响探针
    ├── operating_point_probe.py          0.1% 误报率工作点的召回与提前量
    ├── plot_recall60_curves.py           召回匹配与低误报区间的成图脚本
    ├── figure_style.py                   成图样式（Arial 10 pt、RdBu_r 场、细黑边框）
    ├── build_latent_projection_rows.py   潜空间投影的行数据构造
    ├── export_window_embeddings.py       逐窗口嵌入导出
    └── analyse_channel_contribution.py   通道贡献分解
```

## 处理约定

- 所有脚本已去除 `#` 注释，代码逻辑与源文件一致（去注释后逐一通过 `compile()` 校验）。
- 未包含任何模型权重（`*.pth`、`*.joblib`）与原始采集文件。
- 文件名按功能重命名，便于独立阅读；原始路径见 `MANIFEST.csv` 的 `treatment` 列所对应的构建记录。

## 环境

Python 3.10，依赖 `numpy`、`pandas`、`scikit-learn`、`matplotlib`、`openpyxl`。脚本按功能独立运行，`figure_style.py` 需与绘图脚本置于同一目录。

## 复现顺序

1. `data/evaluation_protocol_by_fold.csv` 给出每折的划分；
2. `audit_window_scores.py` 复核逐窗口判定（需要作者提供的逐窗口分数文件）；
3. `operating_point_probe.py` 生成 0.1% 工作点的召回与提前量；
4. `fold_dropout_sensitivity.py` 与 `physics_false_positive_probe.py` 复核结论的稳健性；
5. `plot_recall60_curves.py` 复现图 4j–4l 的曲线。

## 未包含材料

原始充放电、膨胀力与 DEIS 记录，逐窗口时序文件，以及模型权重，因体积与数据协议限制未随本包发布，可按通讯作者要求提供。外部热滥用试验的 CT 与超声数据由合作单位采集，受第三方协议约束。

## 许可与引用

代码以 MIT 许可发布。使用本包数据或代码时请引用上述论文。
