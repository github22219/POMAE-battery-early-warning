# POMAE open release

Supporting code and aggregate data for the manuscript *Physics-guided multimodal autoencoder for early warning of lithium-ion battery thermal runaway*.

This package contains the POMAE model code (`main.py`, `mcae/`), the ablation and baseline runner (`run_ablation.py`), the aggregate analysis and plotting scripts (`code/`), and the released aggregate data (`data/`, `Source_Data.xlsx`). Raw battery records, per-window time series, and model weights are not included; see "Data and code availability".

## Layout

```
.
├── README.md
├── LICENSE
├── MANIFEST.csv                     size and truncated sha256 of every file
├── requirements.txt
├── main.py                          POMAE training, threshold calibration, evaluation, and inference
├── run_ablation.py                  component-ablation and baseline experiments
├── mcae/                            model, training, evaluation, physics, and analysis modules
├── Source_Data.xlsx                 aggregate source-data workbook (six data sheets + README)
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

## Model code and reproduction

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Entry points:

```bash
python main.py --help
python run_ablation.py --help
```

`main.py` trains POMAE, calibrates the normal-domain threshold, evaluates the model, and can run evaluation/inference from a saved checkpoint with `--saved_model_path`. `run_ablation.py` runs the component-ablation and baseline experiments. The aggregate analysis scripts are in `code/`.

The manuscript's main evaluation was run with a saved checkpoint (training skipped) and used:

- `normal_split_mode=temporal`
- `tau_normal_val_quantile=0.9999`
- `tau_safety_multiplier=1.0`
- `tau_train_sigma=3.0`
- `score_baseline_key=p95`
- `score_mode=level`
- `min_consecutive_exceedance=5`
- `seq_len=16`, `stride=4`

Some CLI defaults differ from these values; pass the manuscript values explicitly. Raw data and model weights are not included in this release.

## Source Data

`Source_Data.xlsx` bundles the six aggregate CSV files in `data/` into one workbook with a README sheet. It is the aggregate source-data workbook for the released metrics and figure panels. Raw records, per-window time series and model weights are not included; see below.

## Conventions

- The analysis scripts in `code/` have had `#` comments removed; the model code in `main.py`, `run_ablation.py` and `mcae/` retains its author comments.
- No model weights (`*.pth`, `*.joblib`) and no raw acquisition files are included.
- Files are renamed by function for readability; the `treatment` column of `MANIFEST.csv` records how each file was produced.

## Environment

Python 3.10+ with `torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `joblib`, `tqdm` and `openpyxl`; install with `python -m pip install -r requirements.txt`. PyTorch may use CUDA when available. The aggregate analysis scripts run standalone; `figure_style.py` must sit in the same directory as the plotting script.

## Aggregate analysis reproduction

1. `data/evaluation_protocol_by_fold.csv` gives the fold assignment.
2. `audit_window_scores.py` re-checks the window decisions (requires the per-window score files, available on request).
3. `operating_point_probe.py` reproduces the recall and lead time at the 0.1% operating point.
4. `fold_dropout_sensitivity.py` and `physics_false_positive_probe.py` re-check the robustness of the conclusions.
5. `plot_recall60_curves.py` reproduces the curves in Fig. 4j–4l.

## Data and code availability

Aggregate data are public in `data/` and `Source_Data.xlsx`. Raw charge–discharge, expansion-force and DEIS records, per-window time series, and model weights are controlled by the College of Systems Engineering, National University of Defense Technology; they are available from the corresponding author upon reasonable request and are subject to institutional data-sharing agreements. CT and ultrasonic transmission data of the external thermal-abuse tests were acquired under a cooperation agreement and are controlled under the same conditions.

## License and citation

Code is released under the MIT License. Aggregate data are provided for research use; raw records remain subject to the data-sharing agreements described above. Please cite the manuscript above when using this package.
