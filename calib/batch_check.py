"""Batched matrix products on a card against the CPU, with batches around and over 65,536 matrices. A required check before any solve or
statistics on a card, for every new PyTorch build: 2.14.1 for ROCm returned wrong products over that size, silently.

  batch_check.py [xpu | cuda]       (cuda is the ROCm build's name too)  ends with an error if any matrix is wrong"""
import sys, torch
D = sys.argv[1] if len(sys.argv) > 1 else "cuda"; torch.manual_seed(1); bad=0
def eq(name,f,*t):
    global bad
    a=f(*t).double(); b=f(*(x.to(D) for x in t)).cpu().double(); e=(a-b).abs(); s=a.abs().max().item(); at=(e.flatten(1).amax(1)>1e-3*s if t[0].dtype!=torch.float64 else e.flatten(1).amax(1)>1e-9*s); n=int(at.sum()); bad+=n>0
    print(f"{name:58s} worst {e.max().item()/s:.1e} of the largest; wrong matrices {n}"+(f", first {int(at.nonzero()[0])}" if n else ""),flush=True)
for dt in (torch.float64,torch.float32):
    for n in (65535,65536,65537,131072,200001):
        for k,m in ((1,16),(16,16),(4,32)):
            a,b=torch.randn(n,k,m,dtype=dt),torch.randn(n,m,k,dtype=dt); eq(f"bmm {dt} {n} x ({k},{m},{k})",torch.bmm,a,b)
        a,x=torch.randn(n,8,16,dtype=dt),torch.randn(16,8,dtype=dt); eq(f"matmul, one side shared {dt} {n}",torch.matmul,a,x)
        a,b=torch.randn(n,1,32,dtype=dt),torch.randn(n,32,32,dtype=dt); eq(f"einsum nij,njk {dt} {n}",lambda p,q:torch.einsum("nij,njk->nik",p,q),a,b)
        a=torch.randn(n,64,dtype=dt); b=torch.randn(64,64,dtype=dt); eq(f"plain product, {n} rows {dt}",torch.matmul,a,b)
print("cases with a wrong matrix:", bad); sys.exit(bad > 0)
