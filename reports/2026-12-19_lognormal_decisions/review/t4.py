# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
import sys, json
R=sys.argv[1]; sys.path.insert(0,R)
import numpy as np
import cells, lognormal_np as ln
from scipy import optimize
data=cells.load(sys.argv[2])
LIMIT={k:1000*v for k,v in cells.LARGEST_TRAINING.items()}
for name,d in data.items():
    fit=d[d.month<=cells.FIT[1]]; chk=d[d.month>=cells.CHECK[0]]
    f0=fit[fit.group==3]; c0=chk[chk.group==3]
    y=f0.y.to_numpy(); yc=c0.y.to_numpy()
    yu,cnt=np.unique(y,return_counts=True)
    print(f"== {name}: none-recent cell-months fit {len(y)} (x==0: {(f0.x==0).all()}), read {len(yc)}; share y==1 fit {np.mean(y==1):.3f} read {np.mean(yc==1):.3f}; share y<=3 fit {np.mean(y<=3):.3f}; mean fit {y.mean():.2f} read {yc.mean():.2f}; max fit {y.max():.0f} read {yc.max():.0f}")
    def prof(s, body="T"):
        f=lambda m: -(cnt*(ln.log_interval_T if body=="T" else ln.log_interval_P)(yu,m,s)).sum()
        r=optimize.minimize_scalar(f,bounds=(-40*s-5,10),method="bounded",options=dict(xatol=1e-7))
        return r.fun,r.x
    best=optimize.minimize_scalar(lambda ls: prof(np.exp(ls))[0],bounds=(np.log(0.5),np.log(60)),method="bounded",options=dict(xatol=1e-6))
    sb=np.exp(best.x); fb,mb=prof(sb)
    print(f"   Body T MLE on these cells alone: m {mb:.2f} s {sb:.2f} nll/cm {fb/len(y):.4f}")
    nmonth=106
    for s in (2.0,3.0,sb,4.17 if name=="non-state" else sb,5.0,6.2,8.0,9.5,14.45,30.0):
        fv,m=prof(s)
        mean,_=ln.mean_and_sf("T",[m],[s])
        pd_=np.exp(ln.log_sf_T(LIMIT[name],m,s))
        print(f"     s {s:6.2f}: best m {m:9.2f}  nats above MLE {fv-fb:8.2f}  mean {mean[0]:10.3g} (ratio to read-months recorded mean {mean[0]/yc.mean():6.2f})  per-draw stop {pd_:.1e}  per-forecast from this group {pd_*len(yc)/nmonth*576:.1e}")
    # Body P for comparison
    bestP=optimize.minimize_scalar(lambda ls: prof(np.exp(ls),"P")[0],bounds=(np.log(0.3),np.log(20)),method="bounded")
    sP=np.exp(bestP.x); fP,mP=prof(sP,"P"); print(f"   Body P MLE: m {mP:.2f} s {sP:.2f} nll/cm {fP/len(y):.4f}; P(y=1) {np.exp(ln.log_interval_P(np.array([1.0]),mP,sP))[0]:.3f}")
