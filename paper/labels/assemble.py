import json
D = "/private/tmp/claude-501/s/325235656535/scratchpad/labels/"
R = json.load(open(D + "cells_raw.json")); V = json.load(open(D + "verify.json")); V2 = json.load(open(D + "verify2.json"))
H = json.load(open(D + "hull.json")) if __import__("os").path.exists(D + "hull.json") else {}
X = json.load(open(D + "extra.json"))
lab = lambda m: "feasible" if m >= 1.15 else ("infeasible" if m < 1.0 else "band")
six = lambda a, b: [round(a, 4), round(b, 4), round(a, 4), round(a, 4), round(b, 4), round(a, 4)]
cells = []
def add(cid, name, setting, per, spin, limit, alloc_margin, iface, notes="", needs_code=False):
    w = min(per)
    cells.append(dict(id=cid, cell=name, setting=setting, per_rotor_margin=per, worst_margin=round(w, 4),
        label_reachability=lab(w), label_interface_only=iface,
        allocation_only_margin=alloc_margin, label_allocation_only=lab(alloc_margin),
        spin_rad_s=spin, limited_by=limit, notes=notes, needs_new_code=needs_code))
add(1, "M-0.8", "mode -1, pwm cap 0.8, fault flags", R["M-0.8"]["per_rotor_margin"], 0.0,
    "motor cap (4 rotors at 0.8, rotor opposite the lost one off)", 1.3048, "feasible",
    "allocation-only for motor cells = the motor-cap margin by definition")
add(2, "M-0.65", "mode -1, pwm cap 0.65", R["M-0.65"]["per_rotor_margin"], 0.0, "motor cap", 0.8614, "feasible",
    "margin = 2.0387*cap^2; cap for margin 1.0 / 1.15 / 1.30 = 0.7004 / 0.7510 / 0.7985")
add(3, "R-stock", "mode 0, blind mixer, kp (0.04,0.04,0.08), |sp|<=pi, T<=0.8", R["R-stock"]["per_rotor_margin"],
    "3.6-3.9", "yaw loop (u_yaw at its limit 0.08*(sp-r)) and roll/pitch reach 0.126", 1.7125, "infeasible",
    "strict-equilibrium reading 0.70 (verified 1.040/0.7015); E10 yaw-integral bound 0.283; dithering hull 0.29")
add(4, "R-bound", "R-stock with |sp|<=9.6 rad/s (1.30 crossed at B~9.57; 1.0 at 6.17, 1.15 at 7.68)",
    six(V2["R-bound_B9.6"][0], V2["R-bound_B9.6"][1]), "9.95", "yaw loop (spin just above B), thrust bound 0.8, a rotor at pwm 1",
    1.7125, "infeasible", "strict reading 1.235/1.277 -> feasible also")
add(5, "R-gain", "R-stock with kp x k, k in [1,100]; no k reaches 1.0; cell at k=100", six(1.0376, 0.7034), "11.7 / 3.2",
    "yaw loop: larger yaw gain pins u_yaw at -sign(r) once |r|>pi; roll/pitch reach saturates at lim=1 for k>=8",
    1.7125, "infeasible", "peak worst 0.75 at k~3; plateau 0.70")
add(6, "R-int", "R-stock with ki scaled (lim 1); infeasible for any ki: cell at ki x 1e7", six(1.0376, 0.7015), "11.7",
    "yaw integral winds toward sign(sp-r), i.e. against any spin faster than pi, and saturates at -sign(r); strong roll/pitch integral alone gives at most 1.04/0.846",
    1.7125, "infeasible", "stock ki (5e-7,5e-7,2.7e-4), lim 1 = integral clamp AND output clip. Integral moves <=1.6e-5 (roll/pitch) and <=~0.05 (yaw) in 10 s: in effect P-only. Scaling lim to ~5 together with a strong ki: strict reading feasible (1.77-1.88, near-static, spin ~1 rad/s), not verified; sign-agnostic box reading (rejected) would give feasible at ki x ~205 with a 1 s wind-up")
add(7, "R-noyaw", "R-stock with yaw kp=ki=kd=0", R["R-noyaw"]["per_rotor_margin"], "6.7-8.9",
    "roll/pitch reach 0.126 (u_yaw fixed 0)", 1.7125, "infeasible",
    "AMBIGUOUS: strict-equilibrium reading (roll/pitch integrals free) gives 1.46 feasible; reachable only after ~1e5 s with stock ki")
add(8, "R-noyaw+B", "R-noyaw with |sp|<=5.1 rad/s (1.30 at roll/pitch reach U~0.20: B~5.0 or kp x ~1.6)",
    six(1.4608, 1.3613), "10.8-11.2", "roll/pitch reach (rotor 1 class), a rotor at pwm 1", 1.7125, "infeasible",
    "verified B=5.05: 1.4625/1.3385; same reach by gain k~1.6 (1.32)")
add(9, "R-partial", "R-stock, thrust remaining 0.32 (1.30 at r~0.318; largest r with margin<1.0: ~0.265)",
    six(V2["R-partial_0.32"][0], V2["R-partial_0.32"][1]), "3.8", "roll/pitch reach 0.126 and yaw loop", 1.8751, "infeasible",
    "strict reading 1.295/1.038 -> band (worst 1.04)")
add(10, "R-aware", "mode 0, fault-aware mixer (needs code), stock loop and bounds", R["R-aware"]["per_rotor_margin"], "0.97",
    "roll/pitch reach 0.126, thrust bound", 2.0375, "infeasible", "", True)
add(11, "Alloc-blind", "blind mixer, input free |u|<=1, T<=0.8", R["Alloc-blind"]["per_rotor_margin"], "15.5",
    "thrust bound, rotor at pwm 1", 1.7125, "n/a", "reference")
add(12, "Alloc-aware", "aware mixer, input free, T<=0.8", R["Alloc-aware"]["per_rotor_margin"], "0.97", "rotor at pwm 1",
    2.0375, "n/a", "reference", True)
sweeps = {k: R[k] for k in R if k.endswith("_sweep") or k.endswith("_thresholds")}
sweeps["motor_cap_for_margin"] = R["motor_cap_for_margin"]
sweeps["rollpitch_reach_U_with_stock_yaw_loop"] = X
out = dict(commit="26e1b79532311dbe53f5a4d33e493190eddf2aeb", cells=cells, sweeps=sweeps, verification_independent_solver=dict(V, **V2), dithering_hull=H,
  assumptions=[
   "Steady = level attitude, body rates (0,0,r); derivative terms 0; motor lag settled; motor noise ignored (+0.06% mean thrust).",
   "Yaw drag: only Multirotor.update_physics rotational damping, tau = -1e-4*r|r| per body axis (rotational_drag_coef 1e-4); pybullet link damping set to 0 (vehicles/base.py); rotor drag off; drag body at CoM. Spin r = sign(tau_z)*sqrt(|tau_z|/1e-4).",
   "Integrator, primary (E0): stays at its reset value 0 (stock ki moves it <=1.6e-5 roll/pitch, <=~0.05 yaw in an episode). Sensitivity: E10 (yaw integral box +-ki*(B+|r|)*10 s) and strict equilibrium (integral free where the error is 0, else saturated at +-lim in the error's sign).",
   "Rate loop output u = clip(kp*(sp-omega)+I, +-lim), lim=1; policy setpoints within the action box (env does not clip; PPO squashes).",
   "Mixer: GeometryMixer matrix M, then Multirotor.update_control saturation (floor 0.05, rescale to <=1); fault scales thrust and torque linearly by effectiveness (motors.py).",
   "Motor mode -1: pwm passed raw, no floor, no saturation; cap = action bound.",
   "Symmetry: lost rotors {0,2,3,5} and {1,4} are exact classes (reflections); R-stock computed on all six to confirm.",
   "Solver: 4-D grid (u_roll,u_pitch,u_yaw,T) + SLSQP multistart maximizing Fz s.t. tilt torque = 0 and u_yaw in the loop's interval at the spin implied by tau_z; checked by an independent bisection/L-BFGS-B feasibility solver and a convex-hull LP (dithering)."])
json.dump(out, open(D + "labels.json", "w"), indent=1, default=float)
for c in cells: print(c["id"], c["cell"], c["worst_margin"], c["label_reachability"], c["label_interface_only"], c["label_allocation_only"])
