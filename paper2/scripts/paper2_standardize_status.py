"""Exploratory status standardization of saved attack contrasts."""
import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
d=pd.read_csv(root/'floor_audit_v1/status_contrasts.csv')
d=d[(d.control=='random') & d.status.isin(['detected_attack','missed_attack'])]
p=d.pivot(index=['seed','dataset','model','unit','method','split','status'],columns='mode',values='mean').reset_index()
p['delta']=p['conditional']-p['marginal']
n=d[d['mode']=='marginal'][['seed','dataset','model','unit','method','split','status','n']]
p=p.merge(n)
rows=[]
for keys,g in p.groupby(['seed','dataset','model','unit','method']):
 a=g[g.split=='random'].set_index('status')
 b=g[g.split=='controlled'].set_index('status')
 statuses=['detected_attack','missed_attack']
 if not all(t in a.index and t in b.index for t in statuses):continue
 a,b=a.loc[statuses],b.loc[statuses]
 wa=a.n/a.n.sum()
 wb=b.n/b.n.sum()
 random=(wa*a.delta).sum()
 controlled=(wb*b.delta).sum()
 standardized=(wa*b.delta).sum()
 rows.append(dict(zip(['seed','dataset','model','unit','method'],keys),random_delta=random,controlled_delta=controlled,interaction=controlled-random,standardized_interaction=standardized-random,random_detected_n=a.n.iloc[0],random_missed_n=a.n.iloc[1],controlled_detected_n=b.n.iloc[0],controlled_missed_n=b.n.iloc[1]))
pd.DataFrame(rows).to_csv(root/'floor_audit_v1'/'exploratory_standardization.csv',index=False)
print('Wrote',len(rows),'standardized comparisons')
