import sys,os; sys.path.insert(0,'.')
import numpy as np,pandas as pd
from tables import mark
from compare import load
r=load('run_B/unscaled_rows.csv','run_B/scaled_rows.csv')
def tal(a,b,sg):
    m=[mark(a.loc[s],b.loc[s]).strip() for s in b.index]; o='<' if sg=='>' else '>'
    return f"{m.count(sg)}/{m.count('')}/{m.count(o)}"
print('better/same/worse months. cols: recomposed vs delivered | gate_scaled vs recomposed | scaled vs gate_scaled')
for t in ['lr_sb_best','lr_ns_best','lr_os_best']:
  R=r[r.target==t]; P=lambda a,c:R[R.arm==a].pivot(index='step',columns='origin',values=c)
  for sc in ['apc','crps','mcb']:
    for l in ['any','p50','p80','p95']:
      c=f'{sc}_{l}'; sg='>' if sc=='apc' else '<'; W={a:P(a,c) for a in ['model','recomposed','gate_scaled','scaled']}
      print(t[3:5],c,tal(W['recomposed'],W['model'],sg),'|',tal(W['gate_scaled'],W['recomposed'],sg),'|',tal(W['scaled'],W['gate_scaled'],sg))
  g,h=P('gate','mcb_any'),P('gate_after_scaling','mcb_any'); f=P('gate','mcb_floor_any')
  print(t[3:5],'exact gate mcb raw/scaled/noise m1,6,18,36',*[np.array2string(np.nanmedian(x.loc[[1,6,18,36]],axis=1),precision=3) for x in (g,h,f)],'scaled better',tal(h,g,'<'))
