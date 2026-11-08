"""Sensitivity calculation with fold_3 excluded, using frozen saved thresholds."""
import ast
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
tree = ast.parse((ROOT.parents[2] / 'mcae/evaluation.py').read_text(encoding='utf-8-sig'))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_consecutive_exceedance_mask')
ns = {'np': np}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'evaluation.py', 'exec'), ns)
mask = ns['_consecutive_exceedance_mask']
evaluated = ROOT / 'reevaluated_p9999_onset15520'
table = list(csv.DictReader((evaluated / 'core_metrics_operating_point.csv').open(encoding='utf-8-sig')))
thresholds = {(r['method'], r['fold']): float(r['threshold']) for r in csv.DictReader((evaluated / 'calibrated_thresholds_by_fold.csv').open(encoding='utf-8-sig'))}
rows = []
for original in table:
    method = original['method']
    folds = []
    for fold_name in ['fold_1', 'fold_2', 'fold_3', 'fold_4']:
        fp = normal_n = pure_fp = pure_n = 0
        with np.load(ROOT / fold_name / method / 'analysis_scores.npz', allow_pickle=True) as data:
            for partition in ['test_normal', 'test_fault']:
                offsets = data[partition + '_offsets']
                for i, name in enumerate(data[partition + '_names']):
                    a, b = map(int, offsets[i:i+2])
                    scores = data[partition + '_scores'][a:b]
                    times = data[partition + '_times'][a:b]
                    normal = np.ones(scores.size, dtype=bool) if partition == 'test_normal' else ('10次正常循环后接3C充电20C放电-0kg预紧力-1度线性加热终止温度400' in str(name)) & (times < 15520)
                    pred = mask(scores[normal], thresholds[method, fold_name], min_consecutive=5)
                    fp += int(pred.sum())
                    normal_n += int(normal.sum())
                    if partition == 'test_normal':
                        pure_fp += int(pred.sum())
                        pure_n += scores.size
        folds.append((fold_name, fp, normal_n, pure_fp, pure_n))
    print('FOLD_COUNTS', method, folds, 'expected_fp', original['fp_windows'])
    assert sum(f[1] for f in folds) == int(original['fp_windows']), method
    assert sum(f[2] for f in folds) == int(original['fp_windows']) + int(original['tn_windows']), method
    remaining = [f for f in folds if f[0] != 'fold_3']
    fp, normal_n, pure_fp, pure_n = [sum(f[i] for f in remaining) for i in range(1, 5)]
    row = dict(method=method, label=original['label'], all_fold_fpr_pct=float(original['fpr']), remaining_fp=fp, remaining_normal_windows=normal_n, pooled_fpr_pct=100 * fp / normal_n, mean_fold_fpr_pct=np.mean([100*f[1]/f[2] for f in remaining]), independent_normal_fp=pure_fp, independent_normal_windows=pure_n, independent_normal_fpr_pct=100 * pure_fp / pure_n)
    rows.append(row)
    print(row)
with (Path(__file__).parent / 'fpr_without_fold3.csv').open('w', encoding='utf-8-sig', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('PASS: all-fold FP and normal-window totals reproduce the existing CSV for all 10 methods.')
