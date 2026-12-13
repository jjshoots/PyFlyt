"""Task 1 / 2 / 3: hover equilibrium at thrust = weight and local stabilisability through the
cell's own interface (relaxed-hover method, Mueller and D'Andrea).

Model (continuous time, HEX_X, one rotor lost, commit 26e1b79):
  rigid body  I w' = tau(y) - w x I w - c sign(w) w^2   (I = diag(5.625e-4, 5.625e-4, 1.125e-3),
              hex_x.urdf base link; rotor links massless; c = rotational_drag_coef 1e-4)
  motors      y' = (pwm_cmd - y) / tau_m, tau_m = 0.01 s (motors.py:308, Euler at 240 Hz);
              thrust_j = eff_j 0.5 y_j^2 N, reaction torque eff_j * spin_j * 0.01256 y_j^2 Nm
  reduced attitude: g = R^T e_z (world up in body), g' = g x w; equilibrium g = e_z, w = (0,0,r)
  translation in a frame turning with the yaw at rate r (LTI): p' = v - w x p,
              v' = (f/m)(-g_x, -g_y) - w x v,  z'' = dFz/m
  body-rate interface: u = clip(kp (sp - w) - kd w' + I, +-1) (I = 0, the label assumption),
              pwm_cmd = saturate(M @ [u, T]) (Multirotor.update_control), dead rotor eff 0
  motor interface: pwm_cmd = policy command (mode -1, no floor, no saturation), in [0, cap].
State (17): gx gy wx wy wz y0..y5 px py vx vy z vz.  Inputs: motor 6 (dead one inert), rate 4.
Writes stability_raw.json.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from scipy.linalg import expm, solve_continuous_are
from scipy.optimize import minimize

sys.path.insert(0, "paper/labels2")
from model_base import CD, FLOOR, KP, LIM, A, M, W, saturate  # noqa: E402

G = json.load(open("paper/labels2/geo.json"))
KD = np.array(G["kd"])
INERTIA = np.array([5.625e-4, 5.625e-4, 1.125e-3])
MASS = W / 9.81
TAU_M = 0.01
TMAX = 0.8
NS = 17


def spin_of(tz):
    return float(np.sign(tz) * np.sqrt(abs(tz) / CD))


def wrench_y(y, eff):
    return (A * eff) @ (np.asarray(y) ** 2)


# ----------------------------------------------------------------------------- interfaces
class RateCell:
    def __init__(self, name, B, kp_scale=1.0, kpy=None, rem=0.0, lost=0):
        self.name, self.B, self.lost = name, B, lost
        self.kp = KP * kp_scale
        if kpy is not None:
            self.kp = self.kp.copy()
            self.kp[2] = kpy
        self.kd = KD.copy()
        if kpy == 0.0:
            self.kd[2] = 0.0
        self.eff = np.ones(6)
        self.eff[lost] = rem
        self.lo = np.array([-B, -B, -B, 0.0])
        self.hi = np.array([B, B, B, TMAX])
        self.kind = "rate"

    def pwm(self, a, w, wdot=np.zeros(3)):
        u = np.clip(self.kp * (a[:3] - w) - self.kd * wdot, -LIM, LIM)
        return saturate(M @ np.r_[u, a[3]])[0]


class MotorCell:
    def __init__(self, name, cap, lost=0, rem=0.0):
        self.name, self.cap, self.lost = name, cap, lost
        self.eff = np.ones(6)
        self.eff[lost] = rem
        self.lo = np.zeros(6)
        self.hi = np.full(6, cap)
        self.kind = "motor"

    def pwm(self, a, w, wdot=np.zeros(3)):
        return np.asarray(a, float)


def headroom(a, lo, hi):
    return np.minimum(a - lo, hi - a) / (hi - lo)


# ----------------------------------------------------------------------------- equilibria
def eq_rate(cell: RateCell, objective="maxmin", rng=np.random.default_rng(0)):
    """Hover equilibrium (Fz = W, tx = ty = 0, tz = c r|r|) in mixer-input coordinates
    x = (u_roll, u_pitch, u_yaw, T); sp = u/kp (+ r for yaw). Maximises the smallest
    policy-input headroom (objective 'maxmin') or finds the spin range ('rmin'/'rmax')."""
    kp, B = cell.kp, cell.B
    yaw_free = cell.kp[2] == 0.0
    U = min(1.0, kp[0] * B)

    def parts(x):
        u = np.array([x[0], x[1], 0.0 if yaw_free else x[2]])
        pwm = saturate(M @ np.r_[u, x[3]])[0]
        wr = (A * cell.eff) @ pwm**2
        r = spin_of(wr[3])
        spy = 0.0 if yaw_free else r + u[2] / kp[2]
        a = np.array([u[0] / kp[0], u[1] / kp[1], spy, x[3]])
        return wr, r, a, pwm

    def hr(x):
        wr, r, a, _ = parts(x)
        h = headroom(a, cell.lo, cell.hi)
        return h if not yaw_free else h[[0, 1, 3]]

    cons = [{"type": "eq", "fun": lambda z: (parts(z[:4])[0] - np.array([W, 0, 0, 0]))[:3] * np.array([1, 20, 20])}]
    if objective == "maxmin":
        cons.append({"type": "ineq", "fun": lambda z: hr(z[:4]) - z[4]})
        obj = lambda z: -z[4]
    else:
        cons.append({"type": "ineq", "fun": lambda z: hr(z[:4])})
        s = 1 if objective == "rmin" else -1
        obj = lambda z: s * parts(z[:4])[1]
    lb = [-U, -U, -1, 0, -1]
    ub = [U, U, 1, TMAX, 1]
    best = None
    for _ in range(60):
        z0 = np.r_[rng.uniform(lb[:4], ub[:4]), 0.0]
        z0[3] = rng.uniform(0.45, 0.8)
        try:
            o = minimize(obj, z0, bounds=list(zip(lb, ub)), constraints=cons, method="SLSQP",
                         options=dict(maxiter=500, ftol=1e-12))
        except Exception:
            continue
        z = np.clip(o.x, lb, ub)
        wr, r, a, pwm = parts(z[:4])
        if np.max(np.abs(wr[:3] - [W, 0, 0])) > 1e-7 or hr(z[:4]).min() < -1e-7:
            continue
        val = obj(z) if objective != "maxmin" else -hr(z[:4]).min()
        if best is None or val < best[0] - 1e-9:
            best = (val, z[:4].copy())
    if best is None:
        return None
    x = best[1]
    wr, r, a, pwm = parts(x)
    return dict(a=a, r=r, pwm=pwm, u=np.array([x[0], x[1], 0.0 if yaw_free else x[2]]), T=x[3])


def eq_motor(cell: MotorCell, objective="maxmin", rng=np.random.default_rng(1)):
    live = [j for j in range(6) if cell.eff[j] > 0]
    cap = cell.cap

    def full(x):
        a = np.zeros(6)
        a[live] = x[: len(live)]
        return a

    def wr(x):
        return (A * cell.eff) @ full(x) ** 2

    n = len(live)
    cons = [{"type": "eq", "fun": lambda z: (wr(z) - [W, 0, 0, 0])[:3] * np.array([1, 20, 20])}]
    if objective == "maxmin":
        cons.append({"type": "ineq", "fun": lambda z: headroom(z[:n], 0, cap) - z[n]})
        obj = lambda z: -z[n]
    elif objective == "nospin":
        # no spin needs the rotor opposite the lost one OFF (labels worked example); pin it at 0
        opp = live.index((cell.lost + 3) % 6)
        cons.append({"type": "eq", "fun": lambda z: np.array([z[opp]])})
        cons.append({"type": "ineq", "fun": lambda z: headroom(np.delete(z[:n], opp), 0, cap) - z[n]})
        obj = lambda z: -z[n]
    else:
        s = 1 if objective == "rmin" else -1
        obj = lambda z: s * spin_of(wr(z)[3])
    lb = [0] * n + [-1]
    ub = [cap] * n + [1]
    best = None
    for _ in range(40):
        z0 = np.r_[rng.uniform(0.3, cap, n), 0.0]
        o = minimize(obj, z0, bounds=list(zip(lb, ub)), constraints=cons, method="SLSQP",
                     options=dict(maxiter=500, ftol=1e-12))
        z = np.clip(o.x, lb, ub)
        w_ = wr(z)
        if np.max(np.abs(w_[:3] - [W, 0, 0])) > 1e-7:
            continue
        if objective == "nospin" and abs(w_[3]) > 1e-7:
            continue
        val = obj(z)
        if best is None or val < best[0] - 1e-9:
            best = (val, z.copy())
    if best is None:
        return None
    a = full(best[1])
    return dict(a=a, r=spin_of(wr(best[1])[3]), pwm=a.copy())


# ----------------------------------------------------------------------------- linearisation
def jac(f, x0, h=1e-6):
    x0 = np.asarray(x0, float)
    f0 = np.asarray(f(x0))
    J = np.zeros((f0.size, x0.size))
    for i in range(x0.size):
        e = np.zeros_like(x0)
        e[i] = h
        J[:, i] = (np.asarray(f(x0 + e)) - np.asarray(f(x0 - e))) / (2 * h)
    return J


def linearise(cell, eq):
    r = eq["r"]
    wbar = np.array([0.0, 0.0, r])
    ybar = eq["pwm"].copy()  # motor lag settled: throttle = commanded pwm
    a0 = eq["a"]
    # wrench sensitivity to throttles
    dW = (A * cell.eff) * (2 * ybar)  # 4 x 6
    dtau = dW[1:4]
    dFz = dW[0]
    Iinv = 1 / INERTIA
    gyro = jac(lambda w: np.cross(w, INERTIA * w), wbar)
    drag = np.diag(-2 * CD * np.abs(wbar))
    Fwy = Iinv[:, None] * dtau  # w' sensitivity to y
    Fww = Iinv[:, None] * (-gyro + drag)  # w' sensitivity to w
    Ja = jac(lambda a: cell.pwm(a, wbar), a0)
    Jw = jac(lambda w: cell.pwm(a0, w), wbar)
    Jwd = jac(lambda wd: cell.pwm(a0, wbar, wd), np.zeros(3))
    Am = np.zeros((NS, NS))
    nin = Ja.shape[1]
    Bm = np.zeros((NS, nin))
    ig, iw, iy, ip, iv, iz = slice(0, 2), slice(2, 5), slice(5, 11), slice(11, 13), slice(13, 15), 15
    # g' = g x w  ->  dg' = dg x wbar + e_z x dw
    Am[0, 1] = r  # gx' = gy*r - wy
    Am[0, 3] = -1
    Am[1, 0] = -r  # gy' = -gx*r + wx
    Am[1, 2] = 1
    Am[iw, iw] = Fww
    Am[iw, iy] = Fwy
    Am[iy, iy] = (Jwd @ Fwy - np.eye(6)) / TAU_M
    Am[iy, iw] = (Jw + Jwd @ Fww) / TAU_M
    Bm[iy, :] = Ja / TAU_M
    # translation, frame turning with yaw rate r
    Am[11, 13] = 1
    Am[11, 12] = r
    Am[12, 14] = 1
    Am[12, 11] = -r
    Am[13, 0] = -9.81
    Am[13, 14] = r
    Am[14, 1] = -9.81
    Am[14, 13] = -r
    Am[iz, 16] = 1
    Am[16, iy] = dFz / MASS
    return Am, Bm, dict(Ja=Ja, Jw=Jw)


def ctrb_rank(Am, Bm, tol=1e-9):
    """Rank of the controllable subspace by orthogonalised Krylov iteration (state scaled)."""
    n = Am.shape[0]
    Q = np.zeros((n, 0))
    V = Bm.copy()
    for _ in range(n):
        if V.size:
            V = V - Q @ (Q.T @ V)
            V = V - Q @ (Q.T @ V)
            U_, s, _ = np.linalg.svd(V, full_matrices=False)
            k = int((s > tol * max(1.0, s.max() if s.size else 1)).sum()) if s.size else 0
            if k == 0:
                break
            Q = np.hstack([Q, U_[:, :k]])
            V = Am @ U_[:, :k]
        if Q.shape[1] >= n:
            break
    return Q.shape[1]


def pbh(Am, Bm, tol=1e-5):
    """PBH test. For each distinct eigenvalue lam, the uncontrollable dimension is
    n - rank([A - lam I, B]); returns (eigenvalues, list of uncontrollable eigenvalues
    repeated by that dimension). The controllable dimension is n - len(list)."""
    lam = np.linalg.eigvals(Am)
    n = len(Am)
    scale = np.linalg.norm(np.hstack([Am, Bm]), 2)
    distinct = []
    for l in lam:
        if all(abs(l - d) > 1e-6 * max(1, abs(l)) for d in distinct):
            distinct.append(l)
    out = []
    for l in distinct:
        s = np.linalg.svd(np.hstack([Am - l * np.eye(n), Bm]), compute_uv=False)
        k = int((s[:n] < tol * scale).sum())
        out += [l] * k
    return lam, out


def analyse(cell, eq, saturated_cols=()):
    Am, Bm, J = linearise(cell, eq)
    res = {}
    for tag, cols in (("all_inputs", ()), ("saturated_inputs_removed", tuple(saturated_cols))):
        Bx = Bm.copy()
        for c in cols:
            Bx[:, c] = 0.0
        lam, unc = pbh(Am, Bx)
        unstable_unc = [complex(l) for l in unc if l.real >= -1e-6]
        rk = NS - len(unc)  # PBH-based; Kalman matrix is ill-conditioned (poles 0 to -100)
        rk_krylov = ctrb_rank(Am, Bx)
        # discrete check at the 40 Hz agent rate (ZOH)
        T = 1 / 40
        Ad = expm(Am * T)
        Mx = np.zeros((NS + Bx.shape[1], NS + Bx.shape[1]))
        Mx[:NS, :NS] = Am * T
        Mx[:NS, NS:] = Bx * T
        Bd = expm(Mx)[:NS, NS:]
        lamd, uncd = pbh(Ad, Bd)
        d_unstable = [complex(l) for l in uncd if abs(l) >= 1 - 1e-9]
        # constructive check: an LQR gain (state weights scaled by typical sizes)
        lqr_ok, cl_max = None, None
        if not unstable_unc:
            try:
                Qw = np.diag([1 / 0.05**2] * 2 + [1.0] * 3 + [1.0] * 6 + [1.0] * 6)
                Rw = np.eye(Bx.shape[1])
                P = solve_continuous_are(Am, Bx + 1e-12 * (Bx == 0) * 0, Qw, Rw)
                K = np.linalg.solve(Rw, Bx.T @ P)
                cl = np.linalg.eigvals(Am - Bx @ K)
                cl_max = float(cl.real.max())
                lqr_ok = bool(cl_max < 0)
            except Exception as e:  # noqa: BLE001
                lqr_ok = f"ARE failed: {e}"
        res[tag] = dict(removed_input_columns=list(cols), ctrb_rank=rk, ctrb_rank_krylov=rk_krylov, n=NS,
                        uncontrollable_eigs=[complex(l) for l in unc],
                        uncontrollable_unstable_or_marginal=unstable_unc,
                        stabilisable=len(unstable_unc) == 0,
                        discrete_40Hz_uncontrollable_unstable=d_unstable,
                        lqr_closed_loop_max_real=cl_max, lqr_stable=lqr_ok)
    lam = np.linalg.eigvals(Am)
    res["open_loop_eigs"] = sorted([complex(l) for l in lam], key=lambda z: -z.real)
    res["input_jacobian_rank"] = int(np.linalg.matrix_rank(J["Ja"], 1e-9))
    return res


def fmt_c(z):
    return [round(z.real, 4), round(z.imag, 4)]


def describe(cell, eq):
    a = eq["a"]
    h = headroom(a, cell.lo, cell.hi)
    names = (["sp_roll", "sp_pitch", "sp_yaw", "T"] if cell.kind == "rate"
             else [f"pwm{j}" for j in range(6)])
    inert = []
    if cell.kind == "rate" and cell.kp[2] == 0.0:
        inert.append(2)
    if cell.kind == "motor":
        inert.append(cell.lost)
    sat = [i for i in range(len(a)) if h[i] < 1e-6 and i not in inert]
    near = [i for i in range(len(a)) if h[i] < 0.10 and i not in inert]
    d = dict(inputs=names, a=np.round(a, 4).tolist(), headroom_frac=np.round(h, 4).tolist(),
             inert_inputs=[names[i] for i in inert], saturated=[names[i] for i in sat],
             within_10pct=[names[i] for i in near], spin_rad_s=round(eq["r"], 3),
             rotor_pwm=np.round(eq["pwm"], 4).tolist(), tilt_rad=0.0)
    if cell.kind == "rate":
        d["mixer_u"] = np.round(eq["u"], 4).tolist()
        d["u_clip_active"] = bool(np.any(np.abs(eq["u"]) >= 1 - 1e-9))
        live = [j for j in range(6) if j != cell.lost]
        p = eq["pwm"][live]
        d["rotor_headroom_frac"] = round(float(min((p - FLOOR).min(), (1 - p).min()) / (1 - FLOOR)), 4)
        d["rotor_at_limit"] = bool(np.any(p >= 1 - 1e-9) or np.any(p <= FLOOR + 1e-9))
    return d, sat


def label_of(an, desc):
    if not an["saturated_inputs_removed"]["stabilisable"]:
        if an["all_inputs"]["stabilisable"]:
            return "not stabilisable once the saturated input is removed"
        return "not stabilisable"
    if desc["within_10pct"] or desc.get("rotor_at_limit"):
        return "stabilisable but an input sits within 10% of its bound"
    return "stabilisable with headroom"


def run_cell(cell, extra_eqs=()):
    eq = eq_motor(cell) if cell.kind == "motor" else eq_rate(cell)
    if eq is None:
        return dict(cell=cell.name, lost=cell.lost, equilibrium=None, label="no hover equilibrium in the box")
    desc, sat = describe(cell, eq)
    an = analyse(cell, eq, sat)
    out = dict(cell=cell.name, lost=cell.lost, equilibrium=desc, analysis=an, label=label_of(an, desc))
    if cell.kind == "rate":
        rr = [eq_rate(cell, o) for o in ("rmin", "rmax")]
        out["spin_range_on_hover_family"] = [round(e["r"], 3) if e else None for e in rr]
    else:
        rr = [eq_motor(cell, o) for o in ("rmin", "rmax")]
        out["spin_range_on_hover_family"] = [round(e["r"], 3) if e else None for e in rr]
        ns = eq_motor(cell, "nospin")
        if ns is not None:
            ns["r"] = 0.0  # exact: the opposite rotor is off, two rotors per spin direction
            d2, s2 = describe(cell, ns)
            a2 = analyse(cell, ns, s2)
            out["nonspinning_equilibrium"] = dict(equilibrium=d2, analysis=a2, label=label_of(a2, d2))
    return out


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, complex):
        return fmt_c(o)
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


CELLS = {
    "M-0.8": lambda l: MotorCell("M-0.8", 0.8, l),
    "M-0.65": lambda l: MotorCell("M-0.65", 0.65, l),
    "R-stock": lambda l: RateCell("R-stock", np.pi, lost=l),
    "R-bound": lambda l: RateCell("R-bound", 9.6, lost=l),
    "R-bound-5": lambda l: RateCell("R-bound-5", 5.1, lost=l),
    "R-noyaw": lambda l: RateCell("R-noyaw", np.pi, kpy=0.0, lost=l),
    "R-noyaw+B": lambda l: RateCell("R-noyaw+B", 5.1, kpy=0.0, lost=l),
    "R-partial": lambda l: RateCell("R-partial", np.pi, rem=0.32, lost=l),
    "R-gain-k3": lambda l: RateCell("R-gain-k3", np.pi, kp_scale=3.0, lost=l),
    "R-bound-12": lambda l: RateCell("R-bound-12", 12.0, lost=l),
    "R-noyaw-B8": lambda l: RateCell("R-noyaw-B8", 8.0, kpy=0.0, lost=l),
    "R-bound-50": lambda l: RateCell("R-bound-50", 50.0, lost=l),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CELLS)
    out = {}
    for nm in names:
        out[nm] = {}
        for lost in (0, 1):  # exact symmetry classes {0,2,3,5}, {1,4}
            res = clean(run_cell(CELLS[nm](lost)))
            out[nm][f"lost{lost}"] = res
            e = res["equilibrium"]
            if e is None:
                print(nm, lost, res["label"], flush=True)
                continue
            an = res["analysis"]
            print(f"{nm:11s} lost{lost}: spin {e['spin_rad_s']:7.3f} a {e['a']} h {e['headroom_frac']} "
                  f"sat {e['saturated']} near {e['within_10pct']} | rank {an['all_inputs']['ctrb_rank']}/"
                  f"{an['saturated_inputs_removed']['ctrb_rank']} stab {an['all_inputs']['stabilisable']}/"
                  f"{an['saturated_inputs_removed']['stabilisable']} | {res['label']} | spin range "
                  f"{res['spin_range_on_hover_family']}", flush=True)
    tag = "_".join(n.replace("+", "p") for n in names) if sys.argv[1:] else "all"
    json.dump(out, open(f"paper/labels2/stability_raw_{tag}.json", "w"), indent=1)
