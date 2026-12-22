"""Exploratory clean-flow analysis stratified by frozen-threshold prediction status."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paper2_train_seeds import ROOT, TRAINING, DATASETS
from paper2_evidence import interval

R=ROOT/'paper2'/'results'
P=ROOT/'paper1'/'results'/'processed'
out=R/'floor_audit_v1'
out.mkdir(exist_ok=True)
rng=np.random.default_rng(123)
rows=[]
for seed in (42,43,44):
 for split,part in [('random','test_random'),('controlled','test_leakage_controlled')]:
  for ds in DATASETS:
   groups=pd.read_parquet(P/ds/part/'group_id_test.parquet')['group_id'].to_numpy()
   for model in ('mlp','rf','xgb'):
    folder=R/f'study_v1_seed_{seed}_{split}'/ds/model
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    root=Path(meta['model_root']) if meta.get('model_root') else ROOT/'paper1'/'results'/'trained_models'
    threshold=json.loads((root/ds/'clean_metrics.json').read_text())['models'][model]['calibrated_threshold']
    m=pd.read_csv(folder/'explanation_metrics.csv',usecols=['sample_id','condition','label','probability'])
    m=m[m.condition=='clean'].groupby('sample_id').agg(label=('label','first'),probability=('probability','mean'))
    m['status']=np.select([(m.label==1)&(m.probability>=threshold),(m.label==1)&(m.probability<threshold),(m.label==0)&(m.probability>=threshold)],['detected_attack','missed_attack','false_positive'],default='true_negative')
    m['group']=groups[m.index.str.split(':').str[1].astype(int)]
    for unit,name in [('feature','conditional_replacement.csv'),('group','conditional_grouped_replacement.csv')]:
     f=pd.read_csv(folder/name,usecols=['sample_id','condition','method','mode','selection','absolute_change'])
     f=f[f.condition=='clean'].groupby(['sample_id','method','mode','selection']).absolute_change.mean().unstack(['mode','selection'])
     for method,g in f.groupby(level='method'):
      g=g.droplevel('method')
      g=g.loc[g.index.isin(m.index)].copy()
      g[('status','')]=m.status.reindex(g.index)
      g[('probability','')]=m.probability.reindex(g.index)
      g[('group','')]=m.group.reindex(g.index)
      for status,h in g.groupby(('status','')):
       for mode in ('marginal','conditional'):
        for control in ('random','bottom'):
         delta=h[(mode,'top')]-h[(mode,control)]
         stats=interval(delta,rng,2000,h[('group','')])
         rows.append(dict(seed=seed,split=split,dataset=ds,model=model,unit=unit,method=method,status=status,mode=mode,control=control,mean_probability=h[('probability','')].mean(),top_change=h[(mode,'top')].mean(),control_change=h[(mode,control)].mean(),**stats))
pd.DataFrame(rows).to_csv(out/'status_contrasts.csv',index=False)
print('Wrote',len(rows),'stratified contrasts')

