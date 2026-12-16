# POMAE open release

Supporting material for the manuscript *Physics-guided multimodal autoencoder for early warning of lithium-ion battery thermal runaway*.

This package contains aggregate-level, reproducible material only: per-fold metrics, baseline comparisons, ECM fit summaries, and the analysis and plotting scripts that generate them. Raw battery records, model weights and per-window time series are not included; see below for access.

## Layout

```
.
├── README.md
├── LICENSE
├── MANIFEST.csv                     size and truncated sha256 of every file
├── Source_Data.xlsx                 aggregate source data workbook (six data sheets + README)
├── data/
│   ├── ablation_summary.csv         component ablation, four folds pooled
│   ├── ablation_all_folds.csv       per-fold, per-configuration results
│   ├── baseline_vs_full_audit.csv   full model against each baseline
│   ├── evaluation_protocol_by_fold.csv  fold assignment and evaluation metadata
│   ├── ecm_fit_metrics_fault.csv    second-order RC fit error, fault windows
│   └── ecm_fit_metrics_test_normal.csv  fit error, normal test windows
└── code/
    ├── audit_window_scores.py           re-check stored window scores and threshold decisions
    ├── check_baseline_precision.py      precision check for the baseline methods
    ├── fold_dropout_sensitivity.py      leave-one-fold-out sensitivity
    ├── physics_false_positive_probe.py  effect of the physical criterion on false alarms
    ├── operating_point_probe.py         recall and lead time at the 0.1% false-alarm operating point
    ├── plot_recall60_curves.py          recall-matched and low-false-alarm figures
    ├── figure_style.py                  plotting style (Arial 10 pt, RdBu_r fields, thin black frames)
    ├── build_latent_projection_rows.py  rows for the latent-space projections
    ├── export_window_embeddings.py      per-window embeddings export
    └── analyse_channel_contribution.py  channel contribution decomposition
```

## Source Data

`Source_Data.xlsx` bundles the six aggregate CSV files in `data/` into one workbook with a README sheet. It is the aggregate source-data workbook for the released metrics and figure panels. Raw records, per-window time series and model weights are not included; see below.

## Conventions

- All scripts have had `#` comments removed; the logic is unchanged and every file still compiles.
- No model weights (`*.pth`, `*.joblib`) and no raw acquisition files are included.
- Files are renamed by function for readability; the `treatment` column of `MANIFEST.csv` records how each file was produced.

## Environment

Python 3.10 with `numpy`, `pandas`, `scikit-learn`, `matplotlib` and `openpyxl`. Each script runs standalone; `figure_style.py` must sit in the same directory as the plotting script.

## Reproduction order

1. `data/evaluation_protocol_by_fold.csv` gives the fold assignment.
2. `audit_window_scores.py` re-checks the window decisions (requires the per-window score files, available on request).
3. `operating_point_probe.py` reproduces the recall and lead time at the 0.1% operating point.
4. `fold_dropout_sensitivity.py` and `physics_false_positive_probe.py` re-check the robustness of the conclusions.
5. `plot_recall60_curves.py` reproduces the curves in Fig. 4j–4l.

## Not included

Raw charge–discharge, expansion-force and DEIS records, per-window time series, and model weights are not released because of size and data-agreement constraints; they are available from the corresponding author on reasonable request, subject to the data-sharing agreements of the participating institutions. CT and ultrasonic transmission data of the external thermal-abuse tests were acquired by a collaborating institution and are subject to a cooperation agreement.

## License and citation

Code is released under the MIT License. Aggregate data are provided for research use; raw records remain subject to the data-sharing agreements described above. Please cite the manuscript above when using this package.
