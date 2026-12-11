import numpy as np, torch
from scipy import stats, special
np.set_printoptions(precision=4)
def p0(mu, th): return np.exp(-th*np.log1p(mu/th))
def ppos(mu, th): return -np.expm1(-th*np.log1p(mu/th))
print("== A. mu -> 0 at fixed theta (theta=1 and theta=0.05)")
for th in [1.0, 0.05]:
    for mu in [1, 0.1, 1e-2, 1e-4, 1e-6]:
        pp = ppos(mu, th); E = mu/pp
        approx = 1 + mu*(1+1/th)/2
        # P(Y=1|Y>0)
        p1 = stats.nbinom.pmf(1, th, th/(th+mu))/pp
        print(f"theta={th:<5} mu={mu:<7g} 1-P0={pp:.3e} E[Y|Y>0]={E:.5f} (1+mu(1+1/th)/2={approx:.5f}) P(Y=1|Y>0)={p1:.4f}")
print("== B. theta -> 0 at fixed mu")
for mu in [0.01, 0.1, 1.0]:
    for th in [1, 1e-2, 1e-4, 3.6e-6, 1e-8]:
        pp = ppos(mu, th); E = mu/pp
        approx = mu/(th*np.log1p(mu/th))
        print(f"mu={mu:<5} theta={th:<8g} 1-P0={pp:.3e} E[Y|Y>0]={E:10.3f} approx mu/(th*log(1+mu/th))={approx:10.3f}")
print("== C. float32 naive vs stable 1-P0")
for mu, th in [(1e-4,1.0),(1e-8,1.0),(0.1,1e-6),(1e-3,1e-8)]:
    m=torch.tensor(mu,dtype=torch.float32); t=torch.tensor(th,dtype=torch.float32)
    naive = 1 - (t/(t+m))**t
    stable = -torch.expm1(-t*torch.log1p(m/t))
    print(f"mu={mu:g} th={th:g} naive32={naive.item():.3e} stable32={stable.item():.3e} exact64={ppos(mu,th):.3e}")
print("== D. ZTNB with small theta = tempered power law y^(theta-1) p^y; local log-log slope")
for mu, th in [(5.0,0.05),(50.0,0.05),(50.0,0.5)]:
    p = mu/(mu+th)  # success prob for 'failures' param in scipy: nbinom(n=th, p=th/(th+mu))
    ys = np.array([2,5,20,100,500,2000])
    pmf = stats.nbinom.pmf(ys, th, th/(th+mu))
    sl = np.diff(np.log(pmf))/np.diff(np.log(ys))
    print(f"mu={mu} th={th}: cutoff scale 1/-log(p)={1/-np.log(p):.0f}; local slopes {sl}")
xi=0.8
ys=np.array([2,5,20,100,500,2000]); sig=1.0
S=lambda y:(1+xi*y/sig)**(-1/xi)
pmf=S(ys-1)-S(ys)
print("discrete GPD xi=0.8 local slopes", np.diff(np.log(pmf))/np.diff(np.log(ys)), "asymptote", -(1+1/xi))
print("== E. Shifted NB: Y=1+NB(m-1,theta): mean m, as m->1 point mass at 1, no normaliser")
for m in [1.001, 1.1, 3.0]:
    for th in [1e-4, 1.0]:
        mm=m-1; print(f"m={m} th={th}: P(Y=1)={stats.nbinom.pmf(0, th, th/(th+mm)):.4f}, mean={1+mm}")
print("== F. torch gammainc grad wrt shape a")
a=torch.tensor(2.0,requires_grad=True); x=torch.tensor(1.5)
try:
    torch.special.gammainc(a,x).backward(); print("grad a", a.grad)
except Exception as e: print("ERR", type(e).__name__, str(e)[:120])
print("log_ndtr available:", hasattr(torch.special,'log_ndtr'))
