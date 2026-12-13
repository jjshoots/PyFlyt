"""Part 1: allocation / feasibility analysis (no closed-loop simulation)."""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.optimize import linprog, minimize

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
from common import geometry, make_env, saturate  # noqa: E402

OUT = "/private/tmp/claude-501/s/325235656535/scratchpad/screen/part1.json"
np.set_printoptions(precision=4, suppress=True, linewidth=150)
res = {}

geo = {}
for name in ("HEX_X", "Y6"):
    env = make_env(name, mode=0, faults=False)
    env.reset(seed=0)
    pos, A, M, W, d = geometry(env)
    r0 = d.config.rotors.rotors[0]
    geo[name] = dict(pos=pos, A=A, M=M, W=W, floor=d.config.pwm_floor,
                     hover_T=d.controller.hover_thrust)
    print(f"== {name}: weight {W:.4f} N, mass {W/9.81:.4f} kg, hover_T {d.controller.hover_thrust:.4f}")
    print("rotor pos (m, base frame about CoM):\n", pos)
    print("spin sign:", [int(np.sign(r.torque_coef)) for r in d.config.rotors.rotors])
    print("thrust_coef", r0.thrust_coef, "torque_coef", abs(r0.torque_coef), "max_rpm", r0.max_rpm)
    print("A = d[Fz,tx,ty,tz]/d(pwm^2):\n", A)
    print("mixer M (pwm per [roll,pitch,yaw,T]):\n", M)
    res[f"geometry_{name}"] = dict(
        weight_N=W, hover_thrust_cmd=d.controller.hover_thrust,
        rotor_pos_m=pos.round(5).tolist(),
        spin=[int(np.sign(r.torque_coef)) for r in d.config.rotors.rotors],
        thrust_coef=r0.thrust_coef, torque_coef=abs(r0.torque_coef), max_rpm=r0.max_rpm,
        rotor_max_thrust_N=r0.thrust_coef * r0.max_rpm**2,
        B_rows_Fz_tx_ty_tz_per_pwm2=A.round(6).tolist(),
        mixer_matrix_rows_rotor_cols_roll_pitch_yaw_T=M.round(5).tolist(),
        pwm_floor=d.config.pwm_floor,
    )
    env.close()

H = geo["HEX_X"]
A, M, W = H["A"], H["M"], H["W"]
n = A.shape[1]

# ---------------- (b) LP over rotor commands -------------------------------
b = {}
for cap in (0.8, 1.0):
    for lost in range(n):
        out = {}
        for static in (False, True):
            alive = [j for j in range(n) if j != lost]
            Aa = A[:, alive]
            rows = [1, 2, 3] if static else [1, 2]
            bounds = [(0, cap**2)] * len(alive)
            lp = linprog(-Aa[0], A_eq=Aa[rows], b_eq=np.zeros(len(rows)), bounds=bounds,
                         method="highs")
            fz = -lp.fun if lp.success else 0.0
            w = np.zeros(n)
            w[alive] = lp.x if lp.success else 0
            out["static_hover_tz0" if static else "yaw_free"] = dict(
                max_Fz_over_W=round(fz / W, 4), feasible=bool(fz >= W),
                pwm=np.sqrt(np.maximum(w, 0)).round(3).tolist(),
                tau_z_at_opt_Nm=float(A[3] @ w))
        b[f"cap{cap}_lost{lost}"] = out
res["b_lift_LP"] = b
print("\n(b)", json.dumps({k: {kk: vv['max_Fz_over_W'] for kk, vv in v.items()} for k, v in b.items()}))
# nominal all-6 margin
lp = linprog(-A[0], A_eq=A[[1, 2, 3]], b_eq=np.zeros(3), bounds=[(0, 0.64)] * n, method="highs")
res["b_nominal_6rotor_cap0.8_Fz_over_W"] = round(-lp.fun / W, 4)


# ---------------- (c)/(d) reachable set through a mixer ---------------------
def wrench(Mx, U, lost, floor):
    pwm = saturate(U @ Mx.T, floor)
    w = pwm**2
    w[:, lost] = 0.0
    return w @ A.T  # (N,4)


def reach(Mx, lost, Tcap, floor):
    g = np.linspace(-1, 1, 41)
    t = np.linspace(0, Tcap, 33)
    R, P, Y, T = np.meshgrid(g, g, g, t, indexing="ij")
    U = np.stack([R.ravel(), P.ravel(), Y.ravel(), T.ravel()], 1)
    Wr = wrench(Mx, U, lost, floor)
    tmax = np.abs(A[1:3]).max()  # one rotor's max tilt moment
    tilt = np.hypot(Wr[:, 1], Wr[:, 2])
    best = {}
    for tol in (0.01, 0.05):
        ok = tilt <= tol * tmax
        best[f"max_Fz_over_W_tilt_tol{tol}"] = round(float(Wr[ok, 0].max() / W), 4) if ok.any() else 0.0
    # min tilt residual subject to Fz>=W
    okF = Wr[:, 0] >= W
    best["grid_min_tilt_resid_at_Fz>=W_over_rotor_moment"] = (
        round(float(tilt[okF].min() / tmax), 4) if okF.any() else None)
    # refine: maximize Fz subject to tx=ty=0 from best few grid points
    score = Wr[:, 0] / W - 20 * tilt / tmax
    starts = U[np.argsort(-score)[:15]]
    bnds = [(-1, 1)] * 3 + [(0, Tcap)]
    bestfz, bestu = 0.0, None
    for u0 in starts:
        f = lambda u: -wrench(Mx, u[None], lost, floor)[0, 0] / W
        cons = [{"type": "eq", "fun": lambda u: wrench(Mx, u[None], lost, floor)[0, 1:3] / tmax}]
        o = minimize(f, u0, bounds=bnds, constraints=cons, method="SLSQP",
                     options=dict(maxiter=300, ftol=1e-10))
        wr = wrench(Mx, o.x[None], lost, floor)[0]
        if np.hypot(wr[1], wr[2]) < 1e-4 * tmax and wr[0] / W > bestfz:
            bestfz, bestu = wr[0] / W, o.x
    best["refined_max_Fz_over_W_exact_tilt0"] = round(float(bestfz), 4)
    if bestu is not None:
        wr = wrench(Mx, bestu[None], lost, floor)[0]
        best["u_at_opt"] = bestu.round(3).tolist()
        best["pwm_at_opt"] = saturate((Mx @ bestu)[None], floor)[0].round(3).tolist()
        best["tau_z_at_opt_Nm"] = float(wr[3])
    best["feasible"] = bool(bestfz >= 1.0)
    return best


def aware_mixer(lost):
    Ar = A.copy()
    Ar[:, lost] = 0.0
    # same recipe as GeometryMixerConfig: pinv of [roll,pitch,yaw,T] allocation, per-column normalization
    alloc = Ar[[1, 2, 3, 0]]
    m = np.linalg.pinv(alloc)
    return m / np.abs(m).max(0)


# sanity: the repo's M equals our recipe on the nominal A
mm = np.linalg.pinv(A[[1, 2, 3, 0]])
mm = mm / np.abs(mm).max(0)
res["check_recipe_matches_repo_mixer_maxabs"] = float(np.abs(mm - M).max())
print("recipe vs repo mixer max abs diff", res["check_recipe_matches_repo_mixer_maxabs"])

c, dd = {}, {}
for Tcap in (0.8, 1.0):
    for lost in range(n):
        c[f"Tcap{Tcap}_lost{lost}"] = reach(M, lost, Tcap, H["floor"])
        dd[f"Tcap{Tcap}_lost{lost}"] = reach(aware_mixer(lost), lost, Tcap, H["floor"])
        print("(c)", Tcap, lost, c[f"Tcap{Tcap}_lost{lost}"])
        print("(d)", Tcap, lost, dd[f"Tcap{Tcap}_lost{lost}"])
res["c_blind_mixer_reach"] = c
res["d_aware_mixer_reach"] = dd

# ---------------- (e) airframe swap ----------------------------------------
Y = geo["Y6"]
Ay, My = Y["A"], Y["M"]


def wr_y(Mx, u):
    pwm = saturate((Mx @ u)[None], Y["floor"])[0]
    return Ay @ pwm**2


Th = Y["hover_T"]
e = {"hover_T_Y6_own": Th, "hover_T_HEX": H["hover_T"]}
base_own, base_wrong = wr_y(My, np.array([0, 0, 0, Th])), wr_y(M, np.array([0, 0, 0, Th]))
e["hover_cmd_wrench_own"] = base_own.round(5).tolist()
e["hover_cmd_wrench_wrongHEXmixer"] = base_wrong.round(5).tolist()
for k, du in {"thrust+0.05": [0, 0, 0, 0.05], "roll+0.1": [0.1, 0, 0, 0],
              "pitch+0.1": [0, 0.1, 0, 0], "yaw+0.1": [0, 0, 0.1, 0]}.items():
    u = np.array([0, 0, 0, Th]) + np.array(du)
    e[f"{k}_dwrench_own_[Fz,tx,ty,tz]"] = (wr_y(My, u) - base_own).round(5).tolist()
    e[f"{k}_dwrench_wrongHEX_[Fz,tx,ty,tz]"] = (wr_y(M, u) - base_wrong).round(5).tolist()
# small-signal 4x4 maps (columns = roll,pitch,yaw,T; rows Fz,tx,ty,tz) at hover
def lin(Aw, Mx, T0):
    p0 = Mx @ np.array([0, 0, 0, T0])
    return Aw @ np.diag(2 * p0) @ Mx


Gown, Gwrong, Ghex = lin(Ay, My, Th), lin(Ay, M, Th), lin(A, M, H["hover_T"])
e["G_hex_on_hex"] = Ghex.round(5).tolist()
e["G_y6_own"] = Gown.round(5).tolist()
e["G_hexmixer_on_y6"] = Gwrong.round(5).tolist()
# per-rotor map: Y6 rotor commands (in w=pwm^2) giving the same wrench as HEX rotor commands
P = np.linalg.pinv(Ay) @ A
e["P_y6w_from_hexw_minnorm"] = P.round(3).tolist()
e["P_rank"] = int(np.linalg.matrix_rank(P, 1e-9))
ang = lambda p: (np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360).round(1).tolist()
e["rotor_azimuth_deg_HEX"] = ang(H["pos"])
e["rotor_azimuth_deg_Y6"] = ang(Y["pos"])
e["rotor_z_m_Y6"] = Y["pos"][:, 2].round(4).tolist()
e["A_column_cosine_hex_i_vs_y6_i_normalized_rows"] = []
sc = np.abs(A).max(1, keepdims=True)
for i in range(n):
    a, y = A[:, i] / sc[:, 0], Ay[:, i] / sc[:, 0]
    e["A_column_cosine_hex_i_vs_y6_i_normalized_rows"].append(round(float(a @ y / np.linalg.norm(a) / np.linalg.norm(y)), 3))
res["e_airframe"] = e
print("\n(e)")
for k, v in e.items():
    print(k, np.array(v) if isinstance(v, list) else v)

json.dump(res, open(OUT, "w"), indent=1, default=float)
print("wrote", OUT)
