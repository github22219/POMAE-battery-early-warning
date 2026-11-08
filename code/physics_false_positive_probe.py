"""Read-only checkpoint and calibration inspection; no training or test tuning."""
import csv
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
thresholds = {(r['method'], r['fold']): float(r['threshold']) for r in csv.DictReader((ROOT / 'reevaluated_p9999_onset15520/calibrated_thresholds_by_fold.csv').open(encoding='utf-8-sig'))}
rows = []
for fold in ['fold_1', 'fold_2', 'fold_3', 'fold_4']:
    for method in ['full_model', 'no_physics']:
        checkpoint = torch.load(ROOT / fold / method / 'model_mcae.pth', map_location='cpu', weights_only=False)
        data = np.load(ROOT / fold / method / 'analysis_scores.npz', allow_pickle=True)
        train = data['train_normal_scores']
        val = data['val_normal_scores']
        train_tau = max(float(train.mean() + 3 * train.std(ddof=1)), float(np.quantile(train, .999)))
        val_tau = float(np.quantile(val, .9999))
        history = checkpoint.get('history', {})
        row = dict(fold=fold, method=method, checkpoint_keys=list(checkpoint),
                   ablation=checkpoint.get('ablation_config'), model_config=checkpoint.get('model_config'),
                   threshold_config=checkpoint.get('threshold_config'), train_state=checkpoint.get('train_state'),
                   baseline=checkpoint.get('recon_baseline'), history_keys=list(history),
                   history_first_last={k: [v[0], v[-1]] for k,v in history.items() if isinstance(v,list) and v},
                   saved_tau=checkpoint.get('tau'), plot_tau=thresholds[method,fold],
                   train_tau=train_tau, val_tau=val_tau,
                   train_quantiles=np.quantile(train,[.5,.95,.99,.999,.9999,1]),
                   val_quantiles=np.quantile(val,[.5,.95,.99,.999,.9999,1]))
        if fold == 'fold_3':
            row['npz_keys'] = list(data)
        rows.append(row)
        print(fold, method, 'train_floor', train_tau, 'val_p9999', val_tau, 'tau', thresholds[method,fold])
        print('ablation', row['ablation'], 'train_state', row['train_state'])
        print('baseline', row['baseline'])
        print('loss_first_last', {k:v for k,v in row['history_first_last'].items() if k in ['recon','val_recon','physics','beta','alpha','val_physics','loss','L_physics_raw']})

def encode(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
    return str(value)
(Path(__file__).parent / 'physics_cause_probe.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=encode), encoding='utf-8')
