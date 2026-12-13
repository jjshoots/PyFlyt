"""Steady-state reachability model of the HEX_X rotor-loss task (see LABELS_REPORT.md).

Steady state: level attitude, body rates (p, q, r) = (0, 0, r_spin), all PID derivative
terms zero, motor lag settled, noise ignored. Rate loop (PyFlyt _pid_impl.PID):
    u_i = clip(kp_i * (sp_i - omega_i) + I_i, -lim_i, lim_i),   |I_i| <= Imax_i
Mixer + saturation: pwm = saturate(M @ [u_roll, u_pitch, u_yaw, T]) (Multirotor.update_control)
Rotor j: thrust = eff_j * 0.5 N * pwm_j^2, reaction torque = eff_j * spin_j * 0.01256 Nm * pwm_j^2
Yaw balance: tau_z(rotors) = c * r|r|, c = rotational_drag_coef = 1e-4 (the only yaw damping:
    pybullet link damping is set to 0 in vehicles/base.py, rotor drag is off, the drag body
    sits at the CoM).
Given u, the spin r is fixed by tau_z; the loop must be able to output u_yaw at that r:
    u_yaw in [clip(kpy*(-B - r) - Iy), clip(kpy*(B - r) + Iy)].
Roll/pitch: omega = 0, so u_rp in [-U, U], U = min(lim, kp*B + Imax).
"""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import linprog, minimize

G = json.load(open("/private/tmp/claude-501/s/325235656535/scratchpad/labels/geo.json"))
A = np.array(G["A"])  # rows Fz, tx, ty, tz per unit pwm^2
M = np.array(G["M"])  # rotor x [roll, pitch, yaw, T]
W = G["W"]
FLOOR = G["floor"]
CD = G["rot_drag"]
KP = np.array(G["kp"])
KI = np.array(G["ki"])
LIM = np.array(G["lim"])
TMAX_ROTOR_MOMENT = float(np.abs(A[1:3]).max())
N = 6
YL = 1.0


def saturate(pwm: np.ndarray) -> np.ndarray:
    """Vectorized copy of Multirotor.update_control's saturation (rows = samples)."""
    pwm = np.atleast_2d(pwm).copy()
    high = pwm.max(1, keepdims=True)
    low = pwm.min(1, keepdims=True)
    neq = (high != low)[:, 0]
    pmax = np.minimum(high, 1.0)
    pmin = np.maximum(low, FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        add = (pmin - low) / (pmax - low) * (pmax - pwm)
        sub = (high - pmax) / (high - pmin) * (pwm - pmin)
    pwm[neq] += (add - sub)[neq]
    return np.clip(pwm, FLOOR, 1.0)


def aware_mixer(lost: int, eff_lost: float = 0.0) -> np.ndarray:
    """GeometryMixerConfig recipe re-solved with the lost rotor's column scaled by eff."""
    Ar = A.copy()
    Ar[:, lost] *= eff_lost
    m = np.linalg.pinv(Ar[[1, 2, 3, 0]])
    return m / np.abs(m).max(0)


def wrench(U: np.ndarray, Mx: np.ndarray, eff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """U (k,4) mixer inputs -> (k,4) wrench [Fz, tx, ty, tz] and (k,6) pwm."""
    pwm = saturate(U @ Mx.T)
    return (pwm**2 * eff) @ A.T, pwm


def spin_of(tz):
    return np.sign(tz) * np.sqrt(np.abs(tz) / CD)


def yaw_interval(r, kpy, B, Iy, lim=1.0):
    """Iy: float (fixed integral reach) | ("wind", kyt) reach min(lim, kyt*(B+|r|)) |
    "strict" (infinite-time equilibrium: integral free if the error can be 0, else saturated)."""
    if isinstance(Iy, str) and Iy == "strict":
        r = np.asarray(r, float)
        inside = np.abs(r) <= B
        lo = np.where(inside, -lim, np.where(r > B, -lim, lim))
        hi = np.where(inside, lim, np.where(r > B, -lim, lim))
        if kpy == 0:
            lo, hi = np.zeros_like(r), np.zeros_like(r)
        return lo, hi
    if isinstance(Iy, tuple):
        Iy = np.minimum(lim, Iy[1] * (B + np.abs(r)))
    lo = np.clip(kpy * (-B - r) - Iy, -lim, lim)
    hi = np.clip(kpy * (B - r) + Iy, -lim, lim)
    return lo, hi


def solve_rate(Mx, eff, U_rp, kpy, B, Iy, Tmax=0.8, yaw_free_u=False, ngrid=(41, 41, 61, 21), nstart=40):
    """Max Fz/W over the steady reachable set. yaw_free_u: u_yaw unconstrained in [-1,1]
    (allocation-only reference). Returns dict."""
    nr, nyw, nt = ngrid[0], ngrid[2], ngrid[3]
    g = np.linspace(-U_rp, U_rp, nr) if U_rp > 0 else np.zeros(1)
    gy = np.linspace(-YL, YL, nyw)
    gt = np.linspace(0, Tmax, nt)
    R, P, Y, T = np.meshgrid(g, g, gy, gt, indexing="ij")
    Ug = np.stack([R.ravel(), P.ravel(), Y.ravel(), T.ravel()], 1)
    Wr, _ = wrench(Ug, Mx, eff)
    r = spin_of(Wr[:, 3])
    if yaw_free_u or kpy is None:
        ok = np.ones(len(Ug), bool)
    else:
        lo, hi = yaw_interval(r, kpy, B, Iy, lim=YL)
        ok = (Ug[:, 2] >= lo - 1e-12) & (Ug[:, 2] <= hi + 1e-12)
    tilt = np.hypot(Wr[:, 1], Wr[:, 2]) / TMAX_ROTOR_MOMENT
    res = {}
    okF = ok & (Wr[:, 0] >= W)
    res["grid_min_tilt_at_Fz>=W_yawok"] = float(tilt[okF].min()) if okF.any() else None
    res["grid_points_yawok_frac"] = float(ok.mean())
    # starts: best score among yaw-ok points
    score = np.where(ok, Wr[:, 0] / W - 10 * tilt, -np.inf)
    idx = np.argsort(-score)[:nstart]
    # also starts from the low-tilt set at various Fz levels
    for lvl in (0.6, 0.8, 0.9, 1.0, 1.1, 1.2):
        m = ok & (Wr[:, 0] >= lvl * W)
        if m.any():
            j = np.where(m)[0][np.argmin(tilt[m])]
            idx = np.r_[idx, j]
    lb = np.array([-U_rp, -U_rp, -YL, 0.0])
    ub = np.array([U_rp, U_rp, YL, Tmax])

    def wr1(u):
        return wrench(u[None], Mx, eff)[0][0]

    cons = [{"type": "eq", "fun": lambda u: wr1(u)[1:3] / TMAX_ROTOR_MOMENT * 10}]
    if not (yaw_free_u or kpy is None):
        def yc(u):
            w = wr1(u)
            lo, hi = yaw_interval(spin_of(w[3]), kpy, B, Iy, lim=YL)
            return np.array([u[2] - lo, hi - u[2]])
        cons.append({"type": "ineq", "fun": yc})
    best = (0.0, None)
    for j in idx:
        u0 = Ug[j]
        try:
            o = minimize(lambda u: -wr1(u)[0] / W, u0, bounds=list(zip(lb, ub)), constraints=cons,
                         method="SLSQP", options=dict(maxiter=400, ftol=1e-12))
        except Exception:
            continue
        u = np.clip(o.x, lb, ub)
        w = wr1(u)
        if np.hypot(w[1], w[2]) / TMAX_ROTOR_MOMENT > 1e-6:
            continue
        if not (yaw_free_u or kpy is None):
            lo, hi = yaw_interval(spin_of(w[3]), kpy, B, Iy, lim=YL)
            if u[2] < lo - 1e-7 or u[2] > hi + 1e-7:
                continue
        if w[0] / W > best[0]:
            best = (w[0] / W, u)
    # grid lower bound on the margin: best grid point with tilt <= 1e-3 rotor moments
    okt = ok & (tilt <= 2e-3)
    res["grid_best_Fz_tilt<=2e-3"] = float(Wr[okt, 0].max() / W) if okt.any() else 0.0
    m, u = best
    res["margin"] = float(m)
    if u is not None:
        w, pwm = wrench(u[None], Mx, eff)
        res["u"] = u.round(4).tolist()
        res["pwm"] = pwm[0].round(4).tolist()
        res["tau_z"] = float(w[0, 3])
        res["spin_rad_s"] = float(spin_of(w[0, 3]))
        if not (yaw_free_u or kpy is None):
            lo, hi = yaw_interval(spin_of(w[0, 3]), kpy, B, Iy, lim=YL)
            res["u_yaw_interval"] = [float(lo), float(hi)]
        res["active"] = active_limits(u, pwm[0], U_rp, Tmax, res.get("u_yaw_interval"))
    return res


def active_limits(u, pwm, U_rp, Tmax, yint):
    a = []
    if U_rp > 0 and max(abs(u[0]), abs(u[1])) >= U_rp - 1e-4:
        a.append(f"roll/pitch command at its reach |u|={U_rp:.4g}")
    if u[3] >= Tmax - 1e-4:
        a.append("thrust command at its bound")
    if yint is not None and (abs(u[2] - yint[0]) < 1e-4 or abs(u[2] - yint[1]) < 1e-4):
        a.append(f"yaw command at the yaw-loop limit [{yint[0]:.3f},{yint[1]:.3f}]")
    if pwm.max() >= 1 - 1e-6:
        a.append("a rotor at pwm 1")
    if (pwm <= FLOOR + 1e-6).sum() > 0:
        a.append(f"{int((pwm <= FLOOR + 1e-6).sum())} rotor(s) at pwm floor")
    return a


def solve_motor(cap, eff):
    """LP over w = pwm^2 in [0, cap^2] (mode -1: no mixer, no floor, no saturation)."""
    Ae = A * eff
    lp = linprog(-Ae[0], A_eq=Ae[[1, 2]], b_eq=[0, 0], bounds=[(0, cap**2)] * N, method="highs")
    w = lp.x
    tz = float(Ae[3] @ w)
    # tz range over the optimal face
    rng = []
    for s in (1, -1):
        l2 = linprog(s * Ae[3], A_eq=Ae[[0, 1, 2]], b_eq=[-lp.fun, 0, 0], bounds=[(0, cap**2)] * N, method="highs")
        rng.append(float(s * l2.fun) if l2.success else None)
    return dict(margin=float(-lp.fun / W), pwm=np.sqrt(np.maximum(w, 0)).round(4).tolist(), tau_z=tz,
                spin_rad_s=float(spin_of(tz)), tau_z_range_on_optimal_face=rng,
                spin_range=[float(spin_of(x)) for x in rng if x is not None])


def eff_vec(lost, rem=0.0):
    e = np.ones(N)
    e[lost] = rem
    return e


def verify_margin(Mx, eff, U_rp, kpy, B, Iy, Tmax=0.8, yaw_free_u=False, tol=1e-7, nstart=25):
    """Independent check: bisection on a thrust target F; feasibility = min over u of
    tilt^2 + shortfall^2 + yaw-interval violation^2 (L-BFGS-B, many grid starts) < tol."""
    g = np.linspace(-U_rp, U_rp, 25) if U_rp > 0 else np.zeros(1)
    R, P, Y, T = np.meshgrid(g, g, np.linspace(-1, 1, 41), np.linspace(0, Tmax, 17), indexing="ij")
    Ug = np.stack([R.ravel(), P.ravel(), Y.ravel(), T.ravel()], 1)
    Wg, _ = wrench(Ug, Mx, eff)
    fin = np.isfinite(Wg).all(1)
    Ug, Wg = Ug[fin], Wg[fin]
    lb = [-U_rp, -U_rp, -1, 0]
    ub = [U_rp, U_rp, 1, Tmax]

    def viol(Wr, U, F):
        v = (Wr[:, 1] ** 2 + Wr[:, 2] ** 2) / TMAX_ROTOR_MOMENT**2 + np.maximum(0, F - Wr[:, 0] / W) ** 2
        if not yaw_free_u:
            lo, hi = yaw_interval(spin_of(Wr[:, 3]), kpy, B, Iy)
            v = v + np.maximum(0, lo - U[:, 2]) ** 2 + np.maximum(0, U[:, 2] - hi) ** 2
        return v

    def feas(F):
        vg = viol(Wg, Ug, F)
        best = np.inf
        for j in np.argsort(vg)[:nstart]:
            f = lambda u: float(viol(*[wrench(u[None], Mx, eff)[0], u[None]], F)[0])
            o = minimize(f, Ug[j], bounds=list(zip(lb, ub)), method="L-BFGS-B",
                         options=dict(maxiter=500, ftol=1e-16, gtol=1e-12))
            best = min(best, o.fun)
            if best < tol:
                return True
        return False

    lo_, hi_ = 0.0, 2.2
    if not feas(0.05):
        return 0.0
    for _ in range(12):
        mid = 0.5 * (lo_ + hi_)
        if feas(mid):
            lo_ = mid
        else:
            hi_ = mid
    return lo_
