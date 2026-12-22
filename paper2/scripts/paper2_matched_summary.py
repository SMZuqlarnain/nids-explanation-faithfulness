"""Summarize matched CSE infiltration contrasts and group-bootstrap interactions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paper2_interaction import interaction
from paper2_train_seeds import ROOT
from paper2_evidence import interval
ds='CSE-CIC-IDS2018'
base=ROOT/'paper2/results'
processed=ROOT/'paper1/results/processed'/ds
rng=np.random.default_rng(123)
rows=[]
for seed in (42,43,44):
 splits={}
 for split in ('test_random','test_leakage_controlled'):
  folder=base/f'matched_cse_{seed}_{split}'/ds/'mlp'
  f=pd.read_csv(folder/'conditional_replacement.csv')
  m=pd.read_csv(folder/'explanation_metrics.csv')
  probs=m[m.condition=='clean'].groupby('sample_id').probability.mean()
  groups=pd.read_parquet(processed/split/'group_id_test.parquet').iloc[:,0].to_numpy()
  modelroot=ROOT/('paper1/results/trained_models' if seed==42 else f'paper2/results/study_training/seed_{seed}/models')
  threshold=json.loads((modelroot/ds/'clean_metrics.json').read_text())['models']['mlp']['calibrated_threshold']
  wide=f.groupby(['sample_id','method','mode','selection']).absolute_change.mean().unstack(['mode','selection'])
  frame=pd.DataFrame({'marginal':wide[('marginal','top')]-wide[('marginal','random')],
    'conditional':wide[('conditional','top')]-wide[('conditional','random')]})
  frame['delta']=frame.conditional-frame.marginal
  ids=frame.index.get_level_values('sample_id')
  frame['group']=groups[[int(i.split(':')[1]) for i in ids]]
  frame['detected']=probs.reindex(ids).to_numpy()>=threshold
  splits[split]=frame.reset_index()
 for method in ('shap','lime'):
  a=splits['test_random'].query('method == @method')
  b=splits['test_leakage_controlled'].query('method == @method')
  rows.append(dict(seed=seed,method=method,n_random=len(a),n_controlled=len(b),
   detected_random=int(a.detected.sum()),detected_controlled=int(b.detected.sum()),
   marginal_random=a.marginal.mean(),conditional_random=a.conditional.mean(),
   marginal_controlled=b.marginal.mean(),conditional_controlled=b.conditional.mean(),
   **interaction(a,b,rng,2000)))
out=base/'floor_audit_v1'/'matched_cse_interactions.csv'
pd.DataFrame(rows).to_csv(out,index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
for part in ('train','val','test_random','test_leakage_controlled'):
 file=processed/(f'attack_category_{part}.parquet' if part in ('train','val') else f'{part}/attack_category_test.parquet')
 print(part,'literal Label rows:',int((pd.read_parquet(file).iloc[:,0].astype(str).str.strip()=='Label').sum()))
