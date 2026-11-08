"""Read-only replay of saved scores; no training or result modification."""
import ast
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parents[2]
tree = ast.parse((SOURCE / 'mcae/evaluation.py').read_text(encoding='utf-8-sig'))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_consecutive_exceedance_mask')
namespace = {'np': np}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'evaluation.py', 'exec'), namespace)
mask = namespace['_consecutive_exceedance_mask']
table = {r['method']: r for r in csv.DictReader((ROOT / 'reevaluated_p9999_onset15520/core_metrics_operating_point.csv').open(encoding='utf-8-sig'))}
thresholds = {(r['method'], r['fold']): float(r['threshold']) for r in csv.DictReader((ROOT / 'reevaluated_p9999_onset15520/calibrated_thresholds_by_fold.csv').open(encoding='utf-8-sig'))}
rows = []
for method in ['full_model', 'no_physics', 'no_force']:
    totals = dict(normal_windows=0, normal_fp=0, pre_onset_windows=0, pre_onset_fp=0, fault_windows=0, fault_tp=0)
    pauc, fixed_recall = [], []
    for fold in sorted(ROOT.glob('fold_*')):
        if not fold.is_dir():
            continue
        with np.load(fold / method / 'analysis_scores.npz', allow_pickle=True) as data:
            tau = thresholds[method, fold.name]
            sn, sf = [], []
            for partition in ['test_normal', 'test_fault']:
                offsets = data[partition + '_offsets']
                for i, name in enumerate(data[partition + '_names']):
                    start, end = map(int, offsets[i:i+2])
                    scores = data[partition + '_scores'][start:end]
                    times = data[partition + '_times'][start:end]
                    pred = mask(scores, tau, min_consecutive=5)
                    is_pre = ('10次正常循环后接3C充电20C放电-0kg预紧力-1度线性加热终止温度400' in str(name)) & (times < 15520)
                    is_normal = np.ones(scores.size, dtype=bool) if partition == 'test_normal' else is_pre
                    sn.extend(scores[is_normal])
                    sf.extend(scores[~is_normal])
                    if partition == 'test_normal':
                        totals['normal_windows'] += scores.size
                        totals['normal_fp'] += int(pred.sum())
                    else:
                        totals['pre_onset_windows'] += int(is_pre.sum())
                        totals['pre_onset_fp'] += int(pred[is_pre].sum())
                        totals['fault_windows'] += int((~is_pre).sum())
                        totals['fault_tp'] += int(pred[~is_pre].sum())
                    if pred[is_normal].any():
                        rows.append(dict(method=method, fold=fold.name, file=str(name), partition=partition, threshold=tau, normal_windows=int(is_normal.sum()), fp=int(pred[is_normal].sum())))
            sn, sf = np.asarray(sn), np.asarray(sf)
            labels = np.r_[np.zeros(sn.size), np.ones(sf.size)]
            pauc.append(roc_auc_score(labels, np.r_[sn, sf], max_fpr=.005))
            fixed_tau = np.quantile(sn, .999, method='higher')
            fixed_recall.append(100 * np.mean(sf > fixed_tau))
    fp = totals['normal_fp'] + totals['pre_onset_fp']
    normal_n = totals['normal_windows'] + totals['pre_onset_windows']
    fpr = 100 * fp / normal_n
    rec = 100 * totals['fault_tp'] / totals['fault_windows']
    expected = table[method]
    assert fp == int(expected['fp_windows']), (method, 'FP mismatch', fp)
    assert normal_n - fp == int(expected['tn_windows']), (method, 'TN mismatch')
    assert np.isclose(rec, float(expected['rec'])), (method, 'recall mismatch')
    assert np.isclose(np.mean(pauc), float(expected['pauc_fpr_0_5pct'])), (method, 'pAUC mismatch')
    assert np.isclose(np.mean(fixed_recall), float(expected['recall_at_fpr_0_1pct'])), (method, 'fixed recall mismatch')
    print(method, totals, 'FPR_pct=', fpr, 'raw_test_normal_FPR_pct=', 100 * totals['normal_fp']/totals['normal_windows'], 'fixed_FPR_recall_pct=', np.mean(fixed_recall), 'pAUC=', np.mean(pauc))
with (Path(__file__).parent / 'false_positive_sources.csv').open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('PASS: saved-score replay matches the reevaluated CSV for all three models.')
for manifest in sorted(ROOT.glob('fold_*/split_manifest.json')):
    split = json.loads(manifest.read_text(encoding='utf-8-sig'))
    overlap = set(split['train_normal']) & set(split['val_normal'])
    with np.load(manifest.parent / 'full_model/analysis_scores.npz') as data:
        score_overlap = set(data['train_normal_names']) & set(data['val_normal_names'])
    print(manifest.parent.name, 'train/validation overlapping files:', len(overlap), 'saved score names overlap:', len(score_overlap))
