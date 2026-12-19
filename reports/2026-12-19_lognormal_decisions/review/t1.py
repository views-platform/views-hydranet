# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np, mpmath as mp
import lognormal_np as ln
mp.mp.dps = 60
def S(x, m, s):
    return mp.mpf(1) if x <= 0 else mp.erfc((mp.log(x) - m) / (s * mp.sqrt(2))) / 2
pairs = [(5.03,1.41),(0.0,2.0),(-7.55,3.14),(-11.54,4.17),(-74.81,9.5),(-210.47,14.45),(0.13,2.04),(-0.25,2.03),(0.0,5.21),(2.0,0.3),(-30.0,1.0)]
print("log_interval checks: max abs err over y in (1,2,3,10,100,1000,35767,1e6)")
for m,s in pairs:
    eT=eP=0
    for y in (1,2,3,10,100,1000,35767,10**6):
        tT = mp.log((S(y,m,s)-S(y+1,m,s))/S(1,m,s)); tP = mp.log(S(y-1,m,s)-S(y,m,s))
        with np.errstate(all="ignore"):
            eT=max(eT,abs(float(ln.log_interval_T(np.array([float(y)]),m,s)[0])-float(tT)))
            eP=max(eP,abs(float(ln.log_interval_P(np.array([float(y)]),m,s)[0])-float(tP)))
    print(f"  m {m:8.2f} s {s:5.2f}: T {eT:.2e}  P {eP:.2e}")
print("mean_and_sf vs exact (sum to 2e5 + mp integral tail)")
for m,s in pairs:
    # exact: sum_{k=1..N} S(k) + sum_{k>N} S(k) ; use Euler-Maclaurin: int_N^inf S + ... approximate by int_{N+1/2}^inf S
    N=3000
    head = mp.fsum(S(k,m,s) for k in range(1,N+1))
    def ES(a):  # int_a^inf S(x) dx = E[(Z-a)+]
        return mp.exp(m+s*s/mp.mpf(2))*mp.ncdf((m+s*s-mp.log(a))/s) - a*S(a,m,s)
    tot = head + ES(N+mp.mpf(1)/2)
    mT = tot/S(1,m,s); mP = 1+tot
    with np.errstate(all="ignore"):
        gT,sfT = ln.mean_and_sf("T",[m],[s]); gP,sfP = ln.mean_and_sf("P",[m],[s])
    print(f"  m {m:8.2f} s {s:5.2f}: T code {gT[0]:.6g} exact {float(mT):.6g} rel {float(gT[0]/mT-1):+.2e} | P code {gP[0]:.6g} exact {float(mP):.6g} rel {float(gP[0]/mP-1):+.2e} | sfT1000 {sfT[1000][0]:.4g} vs {float(S(1000,m,s)/S(1,m,s)):.4g} | sfP1000 {sfP[1000][0]:.4g} vs {float(S(999,m,s)):.4g}")
# a_from_ratio
a = np.concatenate([-np.logspace(np.log10(2000),-3,400), np.linspace(0,40,400)])
r = a + ln.lam(a)
a2 = ln.a_from_ratio(r)
r2 = a2 + ln.lam(a2)
print("a_from_ratio: max rel err in r", np.max(np.abs(r2/r-1)), " max abs err in a", np.max(np.abs(a2-a)), "max rel a", np.nanmax(np.abs((a2-a)/np.where(a==0,1,a))))
print("r range", r.min(), r.max(), "monotone:", np.all(np.diff(r[np.argsort(a)])>0))
for rr in (0.05,0.3,0.58,8.0):
    aa=ln.a_from_ratio(np.array([rr]))[0]; la=ln.lam(aa); print(f" r {rr}: a {aa:.4f} factor {1/(1-la*(aa+la)):.1f}")
# outside the claimed range
for av in (-1e4,-1e5,-1e6):
    rr = av+ln.lam(np.array([av]))[0]; print(" a",av,"r computed",rr,"exact ~",-1/av, "back", ln.a_from_ratio(np.array([-1/av]))[0])
