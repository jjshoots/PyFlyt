"""Part 2: scripted rows in the PyFlyt/Multirotor-Rotor-Fault-v0 env (headless)."""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/private/tmp/claude-501/s/325235656535/scratchpad/screen")
from common import geometry, make_env, saturate  # noqa: E402

G = 9.81
START = np.array([0.0, 0.0, 1.0])


class Ctx:
    """Per-episode handles + HEX_X geometry hard-wired for the scripted controllers."""

    def __init__(self, env, hexgeo):
        self.env = env
        self.d = env.aviary.drones[0]
        self.cl = env.aviary.client
        self.A_hex, self.M_hex, self.W_hex = hexgeo
        self.m = self.W_hex / G
        inertia = np.array(self.cl.getDynamicsInfo(self.d.Id, -1)[2])
        self.I = inertia
        self.dt = 1.0 / env.config.agent_hz
        self.ipos = np.zeros(3)

    def state(self):
        p, q = self.cl.getBasePositionAndOrientation(self.d.Id)
        v, _ = self.cl.getBaseVelocity(self.d.Id)
        R = np.array(self.cl.getMatrixFromQuaternion(q)).reshape(3, 3)
        s = self.d.state
        return np.array(p), np.array(v), R, s[0].copy(), s[1].copy()


def outer(c, p, v, kp=(3.0, 3.0, 4.0), kd=(2.5, 2.5, 3.0), ki=(0.5, 0.5, 1.0), tilt_max=0.35):
    """World-frame desired force (N) from a PID position loop."""
    e = START - p
    c.ipos = np.clip(c.ipos + e * c.dt, -1, 1)
    a = np.array(kp) * e - np.array(kd) * v + np.array(ki) * c.ipos
    lim = np.tan(tilt_max) * G
    h = np.hypot(a[0], a[1])
    if h > lim:
        a[:2] *= lim / h
    a[2] = np.clip(a[2], -0.5 * G, 0.8 * G)
    return c.m * (a + np.array([0, 0, G]))


COMP = [True]


def attitude_torque(c, R, w, F, yaw, control_yaw, ka=60.0, kw=12.0, kay=4.0, kwy=2.0):
    zb = R[:, 2]
    zd = F / np.linalg.norm(F)
    e = R.T @ np.cross(zb, zd)
    tau = np.zeros(3)
    tau[:2] = c.I[:2] * (ka * e[:2] - kw * w[:2])
    if COMP[0]:
        # spin compensation: hold the torque at its mid-step body direction, cancel gyroscopic coupling
        th = -w[2] * c.dt / 2
        cs, sn = np.cos(th), np.sin(th)
        tau[:2] = np.array([cs * tau[0] - sn * tau[1], sn * tau[0] + cs * tau[1]])
        tau += np.cross(w, c.I * w)
    if control_yaw:
        tau[2] = c.I[2] * (kay * (-np.arctan2(np.sin(yaw), np.cos(yaw))) - kwy * w[2])
    return float(F @ zb), tau


# ---------------- controllers: each returns the env action -----------------


def ctl_motor(c, flags, use_flags, cap=0.8, yaw_tau_target=None):
    """R3/R4/R6a: motor-level (mode -1) with HEX_X geometry hard-wired."""
    p, v, R, w, ang = c.state()
    F = outer(c, p, v)
    faulted = use_flags and flags.any()
    fz, tau = attitude_torque(c, R, w, F, ang[2], control_yaw=not faulted)
    A = c.A_hex.copy()
    if faulted:
        dead = np.flatnonzero(flags)
        A[:, dead] = 0.0
        if yaw_tau_target is None:
            rows, tgt = [0, 1, 2], np.array([fz, tau[0], tau[1]])
        else:
            # yaw torque target on the side the 5 rotors can reach (opposite the dead rotor's reaction torque)
            yt = -np.sign(c.A_hex[3, dead[0]]) * yaw_tau_target
            rows, tgt = [0, 1, 2, 3], np.array([fz, tau[0], tau[1], yt])
    else:
        rows, tgt = [0, 1, 2, 3], np.array([fz, *tau])
    wv = np.linalg.pinv(A[rows]) @ tgt
    wv = np.clip(wv, 0.0, cap**2)
    return np.sqrt(wv)


def ctl_rate_position(c, flags, hover_T, k_att=6.0, k_yaw=1.0):
    """R6b: simple mode-0 position hold: outer loop -> rate setpoints + thrust (tuned on HEX_X)."""
    p, v, R, w, ang = c.state()
    F = outer(c, p, v)
    zb = R[:, 2]
    zd = F / np.linalg.norm(F)
    e = R.T @ np.cross(zb, zd)
    rates = np.clip(k_att * e[:2], -np.pi, np.pi)
    r = np.clip(-k_yaw * np.arctan2(np.sin(ang[2]), np.cos(ang[2])), -np.pi, np.pi)
    fz = max(float(F @ zb), 0.0)
    T = np.clip(hover_T * np.sqrt(fz / c.W_hex), 0, 0.8)
    return np.array([rates[0], rates[1], r, T])


def ctl_rate_aware(c, flags, kp_rate, bound=np.pi, prev=[None]):
    """R5: fault-aware mode-0 controller above the BLIND mixer.

    Computes the wanted [Fz, tau_x, tau_y] (yaw free) as R3 does, finds the
    [roll, pitch, yaw, T] command u that the blind mixer + saturation + dead rotor
    turn into that wrench (least squares, with u inside what a +-pi rate setpoint
    can produce at the measured rates), then inverts the P-dominant rate loop:
    setpoint = omega + u / kp.
    """
    p, v, R, w, ang = c.state()
    F = outer(c, p, v)
    faulted = flags.any()
    fz, tau = attitude_torque(c, R, w, F, ang[2], control_yaw=not faulted)
    tgt = np.array([fz, *tau])
    dead = np.flatnonzero(flags)
    A = c.A_hex.copy()
    A[:, dead] = 0.0
    lo = np.r_[kp_rate * (-bound - w), 0.0]
    hi = np.r_[kp_rate * (bound - w), 0.8]
    lo, hi = np.minimum(lo, hi - 1e-6), np.maximum(hi, lo + 1e-6)
    wt = np.array([1.0 / c.W_hex, 30.0, 30.0, 0.0 if faulted else 30.0])

    def resid(u):
        pwm = saturate((c.M_hex @ u)[None], 0.05)[0]
        return (A @ pwm**2 - tgt) * wt

    x0 = prev[0] if prev[0] is not None else np.array([0, 0, 0, 0.57])
    x0 = np.clip(x0, lo + 1e-7, hi - 1e-7)
    sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", max_nfev=60)
    u = sol.x
    prev[0] = u
    sp = np.clip(w + u[:3] / kp_rate, -bound, bound)
    return np.array([*sp, u[3]])


# ---------------- runner ---------------------------------------------------


def run_row(name, vehicle, mode, faults, observe, policy, seeds=range(20), hexgeo=None):
    env = make_env(vehicle, mode=mode, faults=faults, observe=observe)
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        c = Ctx(env, hexgeo)
        ctl_rate_aware.__defaults__[-1][0] = None
        d0 = env.aviary.config.drones[0]
        sched = [(i, r.fault.onset) for i, r in enumerate(d0.rotors.rotors) if r.fault is not None]
        dists, yawr, term, trunc, t = [], [], False, False, 0
        while not (term or trunc):
            flags = env.fault_onsets <= env.aviary.elapsed_time  # same rule as the obs flags
            if observe:
                flags = obs[-len(env.fault_onsets):] > 0.5
            act = policy(c, flags)
            obs, rew, term, trunc, info = env.step(np.asarray(act, dtype=float))
            st = env.aviary.state(0)
            dists.append(float(np.linalg.norm(st[3] - START)))
            yawr.append(float(st[0][2]))
            t += 1
        n_last = int(2.0 * env.config.agent_hz)
        full = (t == env.config.max_steps) and not info["collision"] and not info["out_of_bounds"]
        final = float(np.mean(dists[-n_last:])) if full else float("nan")
        rows.append(dict(seed=seed, steps=t, time_s=t / env.config.agent_hz, collision=info["collision"],
                         oob=info["out_of_bounds"], no_failure=bool(full),
                         final2s_dist=final, success=bool(full and final < 0.5),
                         fault=sched, max_dist=float(np.max(dists)),
                         mean_abs_yawrate_last2s=float(np.mean(np.abs(yawr[-n_last:])))))
    env.close()
    ok = [r for r in rows if r["no_failure"]]
    summ = dict(
        row=name, env_id="PyFlyt/Multirotor-Rotor-Fault-v0", vehicle=vehicle, flight_mode=mode,
        faults=("RotorFaultSampler(): num_faults=1, onset U(1,3) s, effectiveness 0 (full loss), rotor uniform"
                if faults else "none (num_faults=0)"),
        observe_faults=observe, seeds="0..19", agent_hz=40, max_duration_s=10.0,
        success=sum(r["success"] for r in rows), no_failure=len(ok), n=len(rows),
        mean_final2s_dist=float(np.mean([r["final2s_dist"] for r in ok])) if ok else None,
        median_fail_time_s=float(np.median([r["time_s"] for r in rows if not r["no_failure"]])) if len(ok) < len(rows) else None,
        mean_abs_yawrate_last2s=float(np.mean([r["mean_abs_yawrate_last2s"] for r in rows])),
        episodes=rows)
    print(f"{name}: success {summ['success']}/20 nofail {summ['no_failure']}/20 "
          f"final2s {summ['mean_final2s_dist']} failtime {summ['median_fail_time_s']} "
          f"|r| {summ['mean_abs_yawrate_last2s']:.2f}", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = range(a.seeds)

    e = make_env("HEX_X", mode=0, faults=False)
    e.reset(seed=0)
    _, A, M, W, d = geometry(e)
    hexgeo = (A, M, W)
    hover_T = d.controller.hover_thrust
    kp_rate = np.array(d.controller.config.ang_vel.kp)
    e.close()

    defs = {
        "R1": ("HEX_X", 7, True, True, lambda c, f: np.array([0.0, 0.0, 0.0, 1.0])),
        "R2": ("HEX_X", 0, True, True, lambda c, f: np.array([0.0, 0.0, 0.0, hover_T])),
        "R3": ("HEX_X", -1, True, True, lambda c, f: ctl_motor(c, f, True)),
        "R3yaw": ("HEX_X", -1, True, True, lambda c, f: ctl_motor(c, f, True, yaw_tau_target=YT[0])),
        "R4": ("HEX_X", -1, True, False, lambda c, f: ctl_motor(c, f, False)),
        "R5": ("HEX_X", 0, True, True, lambda c, f: ctl_rate_aware(c, f, kp_rate)),
        "R5unb": ("HEX_X", 0, True, True, lambda c, f: ctl_rate_aware(c, f, kp_rate, bound=50.0)),
        "R6a_hex": ("HEX_X", -1, False, True, lambda c, f: ctl_motor(c, f, True)),
        "R6a_y6": ("Y6", -1, False, True, lambda c, f: ctl_motor(c, f, True)),
        "R6b_hex": ("HEX_X", 0, False, True, lambda c, f: ctl_rate_position(c, f, hover_T)),
        "R6b_y6": ("Y6", 0, False, True, lambda c, f: ctl_rate_position(c, f, hover_T)),
    }
    out = []
    for r in a.rows:
        t0 = time.time()
        veh, mode, faults, obs, pol = defs[r]
        s = run_row(r, veh, mode, faults, obs, pol, seeds, hexgeo)
        s["wall_s"] = time.time() - t0
        out.append(s)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=float)


YT = [0.002]
if __name__ == "__main__":
    main()
