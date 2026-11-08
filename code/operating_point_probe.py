"""Descriptive ROC comparison and checks; thresholds here are NOT deployment calibration."""
import ast
import csv
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
tree = ast.parse((ROOT.parents[2] / 'mcae/evaluation.py').read_text(encoding='utf-8-sig'))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_consecutive_exceedance_mask')
ns={'np':np}
exec(compile(ast.Module(body=[node],type_ignores=[]),'evaluation.py','exec'),ns)
mask=ns['_consecutive_exceedance_mask']
results = []
persistent = []
for fold in ['fold_1','fold_2','fold_3','fold_4']:
    full = torch.load(ROOT / fold / 'full_model/model_mcae.pth', map_location='cpu', weights_only=False)
    nop = torch.load(ROOT / fold / 'no_physics/model_mcae.pth', map_location='cpu', weights_only=False)
    a,b = full['stats'], nop['stats']
    print('NORMALIZATION_EQUAL', fold, all(np.array_equal(a[k],b[k]) for k in a))
    print('MODEL_CONFIG_EQUAL', fold, full['model_config'] == nop['model_config'])
    for method in ['full_model','no_physics']:
        data = np.load(ROOT / fold / method / 'analysis_scores.npz', allow_pickle=True)
        normal = [data['test_normal_scores']]
        normal_files = [data['test_normal_scores'][int(a):int(b)] for a,b in zip(data['test_normal_offsets'][:-1], data['test_normal_offsets'][1:])]
        fault = []
        for i,name in enumerate(data['test_fault_names']):
            start,end = map(int,data['test_fault_offsets'][i:i+2])
            scores = data['test_fault_scores'][start:end]
            times = data['test_fault_times'][start:end]
            pre = (times < 15520) if '10次正常循环后接3C充电20C放电-0kg预紧力-1度线性加热终止温度400' in str(name) else np.zeros(len(scores),dtype=bool)
            normal.append(scores[pre]); fault.append(scores[~pre])
            if pre.any(): normal_files.append(scores[pre])
            if pre.any():
                print('PRE_ONSET_QUANTILES', fold, method, np.quantile(scores[pre],[.5,.9,.95,.99,1]))
        sn,sf = np.concatenate(normal),np.concatenate(fault)
        for target in [.4,.5,.6]:
            tau = np.nextafter(np.sort(sf)[len(sf)-int(np.ceil(target*len(sf)))], -np.inf)
            results.append(dict(fold=fold,method=method,target_recall=target,threshold=tau,
                                fp=int((sn>tau).sum()),tn=int((sn<=tau).sum()),tp=int((sf>tau).sum()),fn=int((sf<=tau).sum())))
            candidates=np.r_[np.nextafter(sf.min(),-np.inf),np.unique(sf)]
            low,high=0,len(candidates)-1
            required=int(np.ceil(target*len(sf)))
            while low<high:
                mid=(low+high+1)//2
                tp=sum(int(mask(s,candidates[mid],min_consecutive=5).sum()) for s in fault)
                if tp>=required: low=mid
                else: high=mid-1
            ptau=candidates[low]
            tp=sum(int(mask(s,ptau,min_consecutive=5).sum()) for s in fault)
            fp=sum(int(mask(s,ptau,min_consecutive=5).sum()) for s in normal_files)
            persistent.append(dict(fold=fold,method=method,target_recall=target,threshold=ptau,fp=fp,tn=len(sn)-fp,tp=tp,fn=len(sf)-tp))
with (Path(__file__).parent / 'physics_matched_recall_raw_roc.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
for target in [.4,.5,.6]:
    for method in ['full_model','no_physics']:
        selected=[r for r in results if r['method']==method and r['target_recall']==target]
        fp=sum(r['fp'] for r in selected); n=sum(r['fp']+r['tn'] for r in selected)
        print('MATCHED_RAW_RECALL',target,method,'FP',fp,'FPR%',100*fp/n)
        selected=[r for r in persistent if r['method']==method and r['target_recall']==target]
        fp=sum(r['fp'] for r in selected); n=sum(r['fp']+r['tn'] for r in selected)
        tp=sum(r['tp'] for r in selected); nf=sum(r['tp']+r['fn'] for r in selected)
        print('MATCHED_PERSISTENT_RECALL',target,method,'FP',fp,'FPR%',100*fp/n,'actual_recall%',100*tp/nf)
with (Path(__file__).parent / 'physics_matched_recall_persistent.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(persistent[0]));writer.writeheader();writer.writerows(persistent)
