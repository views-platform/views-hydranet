# ruff: noqa  (reviewer script, kept as run; see ../DECISIONS.md, section 8)
"""Small version of d1_descent with the FLEXIBLE state-based reference fit as truth (quiet cells: m=-7.55, s=3.13)."""
import sys, json, time
R=sys.argv[1]; sys.path.insert(0,R)
import numpy as np, torch
import d1_descent as D
import cells, lognormal_np as ln
from d1_outputs_on_recorded_data import to_ms
L=D.L
# gradient check of a_from_ratio_t
r=torch.tensor([0.02,0.05,0.3,0.58,2.0,8.0],requires_grad=True)
a=D.a_from_ratio_t(r); a.sum().backward()
eps=1e-6
fd=(ln.a_from_ratio(r.detach().numpy()+eps)-ln.a_from_ratio(r.detach().numpy()-eps))/(2*eps)
print("implicit grad",r.grad.numpy(),"\nfinite diff ",fd, "\nvalue vs numpy", (a.detach().numpy()-ln.a_from_ratio(r.detach().numpy())))
# logpmf agreement
m=torch.tensor([5.03,-7.55,-74.81,0.0]); s=torch.tensor([1.41,3.14,9.5,2.0])
for yv in (1.,3.,1000.):
    print("logpmf torch-numpy y",yv,(L.stable_logpmf_A(m,s,torch.full_like(m,yv)).numpy()-ln.log_interval_T(np.full(4,yv),m.numpy(),s.numpy())))
if len(sys.argv)<4: sys.exit()
NUM=json.load(open(R+"/results/d1_flexible_numbers.json"))["state-based"]["reference"]
d=cells.load(sys.argv[2])["state-based"]; d=d[d.month<=cells.FIT[1]]
xn=d.x.to_numpy(); x=torch.tensor(xn); group=d.group.to_numpy(int)
mt,st=to_ms("reference",np.array(NUM),xn)
g=torch.Generator().manual_seed(20261219)
y=torch.floor(L.stable_sample_A(torch.tensor(mt),torch.tensor(st),1,generator=g)[:,0])
xg=np.unique(np.round(xn,2)); idx=np.searchsorted(xg,np.round(xn,2))
mg_t,sg_t=to_ms("reference",np.array(NUM),xg)
tm,tsf=ln.mean_and_sf("T",mg_t,sg_t,ts=(1000,))
print("truth at x=0: m",mg_t[0],"s",sg_t[0],"tau/s",(mg_t[0]+sg_t[0]*ln.lam(mg_t[0]/sg_t[0]))/sg_t[0]," sample/true by group",[round(float(y[group==gi].sum())/tm[idx[group==gi]].sum(),2) for gi in range(4)], "share y==1",float((y==1).double().mean()))
LIMIT=3.58e7
for choice in ("m_s","tau_s"):
    for seed in (0,1):
        net=D.Net(choice,seed); opt=torch.optim.Adam(net.parameters(),lr=1e-3); gb=torch.Generator().manual_seed(1000+seed); t=time.time()
        for step in range(1,10001):
            b=torch.randint(0,len(y),(1024,),generator=gb)
            m,s=net(x[b]); loss=-L.stable_logpmf_A(m,s,y[b]).mean(); opt.zero_grad(); loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None): print("NONFINITE",choice,seed,step); break
            opt.step()
            if step in (500,2000,5000,10000):
                with torch.no_grad():
                    mg,sg=net(torch.tensor(xg)); full=-L.stable_logpmf_A(*net(x),y).mean().item()
                em,esf=ln.mean_and_sf("T",mg.numpy(),sg.numpy(),ts=(1000,))
                lev=[em[idx[group==gi]].sum()/tm[idx[group==gi]].sum() for gi in range(4)]
                stop=np.exp(ln.log_sf_T(LIMIT,mg.numpy(),sg.numpy()))[idx].sum(); stop_t=np.exp(ln.log_sf_T(LIMIT,mg_t,sg_t))[idx].sum()
                print(f"{choice:6s} seed {seed} step {step:6d} loss {full:.4f} level/true [10 largest, next 90, other active, none recent] {np.round(lev,2).tolist()}  x=0: m {mg[0].item():.2f} s {sg[0].item():.2f}  sum per-draw stop / truth's {stop/stop_t:.2e} ({time.time()-t:.0f}s)",flush=True)
