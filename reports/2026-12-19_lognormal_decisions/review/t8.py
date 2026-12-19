# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
import sys; sys.path.insert(0,sys.argv[1])
import numpy as np, lognormal_np as ln
from scipy import stats
one=np.array([1.0])
print("Body T, m>0: P(y=1) at m=0.01,s=0.3:", np.exp(ln.log_interval_T(one,0.01,0.3))[0], "; m=0.01,s=1:", np.exp(ln.log_interval_T(one,0.01,1.0))[0])
print("Body P, m>0: P(y=1) at m=0.01,s=5:", np.exp(ln.log_interval_P(one,0.01,5.0))[0])
rng=np.random.default_rng(0)
for m,s in ((-11.54,4.17),(5.03,1.41),(0.0,2.0)):
    u=rng.uniform(size=2_000_000); z=np.exp(m+s*stats.norm.isf(u*stats.norm.sf(-m/s))); w=np.floor(z)
    print(f"sampler T m {m} s {s}: min z {z.min():.4f}; share whole==1 {np.mean(w==1):.4f} vs pmf {np.exp(ln.log_interval_T(one,m,s))[0]:.4f}; share >=100 {np.mean(w>=100):.5f} vs {ln.mean_and_sf('T',[m],[s])[1][100][0]:.5f}")
    zp=np.exp(m+s*stats.norm.ppf(u)); wp=np.ceil(zp); print(f"   sampler P: share whole==1 {np.mean(wp==1):.4f} vs pmf {np.exp(ln.log_interval_P(one,m,s))[0]:.4f}; share >=100 {np.mean(wp>=100):.5f} vs {ln.mean_and_sf('P',[m],[s])[1][100][0]:.5f}")
