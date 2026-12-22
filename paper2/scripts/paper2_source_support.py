"""Count attack category support by local source file without modifying data."""
from pathlib import Path
import pandas as pd
from paper2_train_seeds import ROOT
rows=[]
for ds in ('CICIDS2017','CSE-CIC-IDS2018'):
 for path in sorted((ROOT/'data'/'raw'/ds).glob('*.csv')):
  header=pd.read_csv(path,nrows=0,encoding='latin1').columns
  col=next(c for c in header if c.strip().lower()=='label')
  counts={}
  for chunk in pd.read_csv(path,usecols=[col],chunksize=250000,encoding='latin1',low_memory=False):
   for label,n in chunk[col].astype(str).str.strip().value_counts().items():
    counts[label]=counts.get(label,0)+int(n)
  rows.extend(dict(dataset=ds,source=path.name,category=k,rows=v) for k,v in counts.items())
out=ROOT/'paper2/results/floor_audit_v1/source_category_support.csv'
pd.DataFrame(rows).to_csv(out,index=False)
print('Wrote',out)
