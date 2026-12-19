# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
import sys
R=sys.argv[1]; sys.path.insert(0,R)
import numpy as np, cells
data=cells.load(sys.argv[2])
for name,d in data.items():
    fit=d[d.month<=cells.FIT[1]]; chk=d[d.month>=cells.CHECK[0]]
    w=1/fit.n_block.to_numpy(); w=w*len(fit)/w.sum()
    print(f"== {name}")
    for lab,k in (("10 largest",(fit.group==0).to_numpy()),("x>5",(fit.x>5).to_numpy()),("x>6.5",(fit.x>6.5).to_numpy())):
        ww=w[k]; ess=ww.sum()**2/(ww**2).sum() if k.sum() else 0
        print(f"   fit {lab:10s}: cell-months {k.sum():5d}; weight sum under death-cell denominator {ww.sum():8.1f}; Kish effective n {ess:7.1f}; median n_block {np.median(fit.n_block[k]) if k.sum() else 0:.0f}")
    c0=chk[chk.group==0]
    print(f"   read 10 largest: {len(c0)} cell-months; of them x>6.5: {(c0.x>6.5).sum()}, x>max fit x ({fit.x.max():.2f}): {(c0.x>fit.x.max()).sum()}; share of recorded deaths in x>6.5: {c0.y[c0.x>6.5].sum()/c0.y.sum():.2f}; top-5 cell-months' share of recorded deaths {np.sort(c0.y)[-5:].sum()/c0.y.sum():.2f}; largest {c0.y.max():.0f}")
    c1=chk[chk.group==1]; print(f"   read next 90: top-1 share {c1.y.max()/c1.y.sum():.2f} top-5 share {np.sort(c1.y)[-5:].sum()/c1.y.sum():.2f} largest {c1.y.max():.0f}")
    # windows: how different is a random 32x32 window from a tile? distribution of n_block over tile-months
    tm=fit.groupby(["month","block"]).size()
    print(f"   tile-months with deaths: {len(tm)}; share with 1 death cell {np.mean(tm==1):.2f}; share of death cells that sit alone {np.mean(fit.n_block==1):.3f}")
