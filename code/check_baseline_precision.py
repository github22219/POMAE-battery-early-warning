import runpy
import numpy as np
from pathlib import Path
ns = runpy.run_path(str(Path(__file__).with_name('fpr_without_fold3.py')))
for fold in ['fold_1', 'fold_2', 'fold_3', 'fold_4']:
    data = np.load(ns['ROOT'] / fold / 'tranad/analysis_scores.npz', allow_pickle=True)
    total = 0
    for partition in ['test_normal', 'test_fault']:
        offsets = data[partition + '_offsets']
        for i, name in enumerate(data[partition + '_names']):
            a, b = map(int, offsets[i:i+2])
            scores = data[partition + '_scores'][a:b].astype(np.float64)
            times = data[partition + '_times'][a:b]
            normal = np.ones(scores.size, dtype=bool) if partition == 'test_normal' else ('10次正常循环后接3C充电20C放电-0kg预紧力-1度线性加热终止温度400' in str(name)) & (times < 15520)
            total += int(ns['mask'](scores[normal], ns['thresholds']['tranad', fold], min_consecutive=5).sum())
    print('SPLIT_BEFORE_MASK', fold, total)
