import sys, json, time
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import *
PI=np.pi; t=time.time(); out={}
cases = {
 "R-stock": dict(Mx=M, U_rp=KP[0]*PI, kpy=KP[2], B=PI, Iy=0.0),
 "R-stock_strict": dict(Mx=M, U_rp=1.0, kpy=KP[2], B=PI, Iy="strict"),
 "R-noyaw": dict(Mx=M, U_rp=KP[0]*PI, kpy=0.0, B=PI, Iy=0.0),
 "R-bound_B6": dict(Mx=M, U_rp=KP[0]*6, kpy=KP[2], B=6.0, Iy=0.0),
 "R-bound_B10": dict(Mx=M, U_rp=KP[0]*10, kpy=KP[2], B=10.0, Iy=0.0),
}
for name, kw in cases.items():
    res = [verify_margin(eff=eff_vec(l), **kw) for l in (0, 1)]
    out[name] = res; print(name, [round(x,4) for x in res], round(time.time()-t), flush=True)
json.dump(out, open("/private/tmp/claude-501/s/325235656535/scratchpad/labels/verify.json","w"), indent=1)
