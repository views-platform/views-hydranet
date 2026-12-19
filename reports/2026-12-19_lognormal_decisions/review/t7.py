# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
import sys, json
R=sys.argv[1]; sys.path.insert(0,R)
import numpy as np, cells, lognormal_np as ln
from d1_outputs_on_recorded_data import to_ms, KNOTS
from scipy import stats, optimize
NUM=json.load(open(R+"/results/d1_flexible_numbers.json"))
data=cells.load(sys.argv[2]); rng=np.random.default_rng(1)
def drawT(m,s,size=None):
    u=rng.uniform(size=size if size is not None else np.shape(m)); return np.floor(np.exp(m+s*stats.norm.isf(u*stats.norm.sf(-m/s))))
print("A. where the recorded group total falls in the fitted model's own distribution of totals (Body T reference, read months, 4000 replicates)")
for name,d in data.items():
    c=d[d.month>=cells.CHECK[0]]
    for gi in (0,1,3):
        k=(c.group==gi).to_numpy(); m,s=to_ms("reference",np.array(NUM[name]["reference"]),c.x.to_numpy()[k])
        tot=np.array([drawT(m,s).sum() for _ in range(4000)]); rec=c.y[k].sum()
        mean,_=ln.mean_and_sf("T",m,s)
        print(f"   {name:11s} {cells.GROUPS[gi]:11s}: recorded {rec:9.0f}; model mean {mean.sum():10.0f}; model median total {np.median(tot):10.0f}; 5%-95% {np.quantile(tot,.05):9.0f}-{np.quantile(tot,.95):10.0f}; P(model total <= recorded) {np.mean(tot<=rec):.3f}")
print("B. one-sided, cells with no recent deaths (fit months): lognormal Body T versus its power-law limit P(y=k)=k^-a-(k+1)^-a")
d=data["one-sided"]; f=d[(d.month<=cells.FIT[1])&(d.group==3)]; yu,cnt=np.unique(f.y.to_numpy(),return_counts=True)
pl=optimize.minimize_scalar(lambda a: -(cnt*np.log(yu**-a-(yu+1)**-a)).sum(),bounds=(0.05,5),method="bounded")
print(f"   power law: a {pl.x:.3f} nll {pl.fun:.2f} (mean is infinite when a<=1)")
for s in (4.4,14.45,30.0,100.0):
    r=optimize.minimize_scalar(lambda m: -(cnt*ln.log_interval_T(yu,m,s)).sum(),bounds=(-60*s-5,5),method="bounded",options=dict(xatol=1e-8)); print(f"   lognormal s {s:6.2f}: best m {r.x:9.1f} nll {r.fun:.2f}  alpha=-m/s^2 {-r.x/s**2:.3f}")
print("C. one cell fed its own draws for 36 months (state-based reference curve; history = 12 months at exp(x0)-1; 20,000 paths)")
p=np.array(NUM["state-based"]["reference"]); LIM=3.58e7
def curve_ms(x, extrap):
    m=np.interp(x,KNOTS,p[:7]); ls=np.interp(x,KNOTS,p[7:])
    if extrap:
        hi=x>KNOTS[-1]; m=np.where(hi,p[6]+(p[6]-p[5])/2*(x-8.5),m); ls=np.where(hi,p[13]+(p[13]-p[12])/2*(x-8.5),ls)
    return m,np.exp(ls)
for x0 in (5.0,6.5,7.5):
    for extrap in (False,True):
        n=20000; hist=np.full((n,12),np.expm1(x0)); stop=np.zeros(n,bool); tot=np.zeros(n)
        for t in range(36):
            x=np.log1p(hist.mean(1)); m,s=curve_ms(x,extrap); z=drawT(m,s); stop|=z>LIM; tot+=z; hist=np.column_stack([hist[:,1:],z])
        m0,s0=curve_ms(np.array([x0]),extrap); mean0,_=ln.mean_and_sf("T",m0,s0)
        xe=np.log1p(hist.mean(1))
        print(f"   x0 {x0}: {'line continued above the last knot' if extrap else 'flat above the last knot (as fitted)  '}: median x after 36 months {np.median(xe):.2f}, 90th pct {np.quantile(xe,.9):.2f}; median 36-month total / (36 x month-1 expected) {np.median(tot)/(36*mean0[0]):.2f}; mean {tot.mean()/(36*mean0[0]):.3g}; paths with a draw above the limit {stop.mean():.4f} (static: {1-(1-np.exp(ln.log_sf_T(LIM,m0,s0))[0])**36:.1e})")
