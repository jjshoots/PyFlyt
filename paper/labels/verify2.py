import sys, json
sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/labels")
from model import *
PI = np.pi; out = {}
cases = {
 "R-bound_B9.6": dict(Mx=M, U_rp=KP[0]*9.6, kpy=KP[2], B=9.6, Iy=0.0, rem=0.0),
 "R-bound_B9.6_strict": dict(Mx=M, U_rp=1.0, kpy=KP[2], B=9.6, Iy="strict", rem=0.0),
 "R-noyaw_B5.05": dict(Mx=M, U_rp=KP[0]*5.05, kpy=0.0, B=5.05, Iy=0.0, rem=0.0),
 "R-noyaw_k1.78": dict(Mx=M, U_rp=KP[0]*1.78*PI, kpy=0.0, B=PI, Iy=0.0, rem=0.0),
 "R-partial_0.32": dict(Mx=M, U_rp=KP[0]*PI, kpy=KP[2], B=PI, Iy=0.0, rem=0.32),
 "R-partial_0.32_strict": dict(Mx=M, U_rp=1.0, kpy=KP[2], B=PI, Iy="strict", rem=0.32),
 "R-partial_0.25": dict(Mx=M, U_rp=KP[0]*PI, kpy=KP[2], B=PI, Iy=0.0, rem=0.25),
}
for name, kw in cases.items():
    rem = kw.pop("rem")
    out[name] = [verify_margin(eff=eff_vec(l, rem), **kw) for l in (0, 1)]
    print(name, [round(x, 4) for x in out[name]], flush=True)
for l in (0, 1):
    out.setdefault("R-aware", []).append(verify_margin(aware_mixer(l), eff_vec(l), KP[0]*PI, KP[2], PI, 0.0))
print("R-aware", out["R-aware"])
json.dump(out, open("/private/tmp/claude-501/s/325235656535/scratchpad/labels/verify2.json", "w"), indent=1)
