# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
import sys, json, time
R=sys.argv[1]; sys.path.insert(0,R)
import numpy as np
import cells, lognormal_np as ln
from d1_outputs_on_recorded_data import to_ms, nll, compress, KNOTS, STARTS
from scipy import optimize
CACHE=sys.argv[2]
NUM=json.load(open(R+"/results/d1_flexible_numbers.json"))
data=cells.load(CACHE)
inv_sp=lambda v: v+np.log(-np.expm1(-v))
def conv(kind_from, p, kind_to):
    m,s = to_ms(kind_from, np.array(p), KNOTS)
    tau = m + s*ln.lam(m/s)
    if kind_to=="tau_s": return np.concatenate([inv_sp(tau), inv_sp(s)])
    if kind_to=="tau_c": return np.concatenate([inv_sp(tau), inv_sp(s**-2)])
    if kind_to=="reference": return np.concatenate([m, np.log(s)])
for name in ("non-state","state-based","one-sided"):
    d=data[name]; fit=d[d.month<=cells.FIT[1]]; chk=d[d.month>=cells.CHECK[0]]
    xf,yf,wf=compress(fit); n=len(fit)
    print(f"== {name}: n fit {n}, x max fit {fit.x.max():.2f}, x max read {chk.x.max():.2f}; fit cell-months with x>6.5: {(fit.x>6.5).sum()}, x>5: {(fit.x>5).sum()}; read x>6.5: {(chk.x>6.5).sum()}")
    base={k: nll(np.array(NUM[name][k]),k,xf,yf,wf)/n for k in ("reference","tau_s","tau_c")}
    print("   nll/cm at stored (2-decimal) numbers:", {k: round(v,5) for k,v in base.items()})
    for src in ("reference","tau_s","tau_c"):
        for dst in ("reference","tau_s","tau_c"):
            if src==dst: continue
            p0=conv(src,NUM[name][src],dst)
            v0=nll(p0,dst,xf,yf,wf)/n
            print(f"   {src:9s} knots expressed as {dst:9s}: nll/cm {v0:.5f}  (stored {dst} fit: {base[dst]:.5f}; diff total nats {(v0-base[dst])*n:+.1f})")
if len(sys.argv)>3:
    name="non-state"; d=data[name]; fit=d[d.month<=cells.FIT[1]]; xf,yf,wf=compress(fit); n=len(fit)
    for dst,src in (("tau_s","reference"),("reference","tau_c")):
        p0=conv(src,NUM[name][src],dst); t=time.time()
        r=optimize.minimize(nll,p0,args=(dst,xf,yf,wf),method="L-BFGS-B",options=dict(maxiter=600,maxfun=60000))
        print(f"   refit {dst} from {src} knots: nll/cm {r.fun/n:.5f} nit {r.nit} nfev {r.nfev} success {r.success} msg {r.message} ({time.time()-t:.0f}s)")
        print("     numbers", np.round(r.x,2).tolist())
        m,s=to_ms(dst,r.x,np.array([0.0])); print("     at x=0: m",m,"s",s)
