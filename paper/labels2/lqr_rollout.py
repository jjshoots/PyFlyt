"""Constructive check (headless, DIRECT, no window): a discrete LQR gain computed from the
linearisation in stability.py, run at the 40 Hz agent rate THROUGH THE CELL'S INTERFACE
(setpoints/thrust or pwm, clipped to the cell's box), holds the hover in the simulator.
Full-state feedback from simulator truth (attitude, body rates, rotor throttles, position):
it shows the equilibrium can be held, not that PPO will find it. Rotor lost at t=0; the
vehicle starts level at the equilibrium spin. 10 s per case, 3 noise seeds.
"""

import json
import sys

import numpy as np
from scipy.linalg import expm, solve_discrete_are

sys.path.insert(0, "paper/labels2")
from stability import CELLS, NS, eq_motor, eq_rate, linearise  # noqa: E402

from PyFlyt.core import AviaryConfig  # noqa: E402
from PyFlyt.core.components.motors import RotorFaultSpec  # noqa: E402
from PyFlyt.core.vehicles.presets import HEX_X  # noqa: E402

DT = 1 / 40
Z0 = 20.0


def vehicle(cellname, lost, rem):
    rotors = list(HEX_X.rotors.rotors)
    rotors[lost] = rotors[lost].replace({"fault": RotorFaultSpec(onset=0.0, effectiveness=rem)})
    veh = HEX_X.replace({"rotors": HEX_X.rotors.replace({"rotors": tuple(rotors)}), "start_pos": (0.0, 0.0, Z0)})
    if "noyaw" in cellname:
        c = veh.controller
        veh = veh.replace({"controller": c.replace({"ang_vel": c.ang_vel.replace(
            {"kp": (0.04, 0.04, 0.0), "ki": (5e-7, 5e-7, 0.0), "kd": (1e-4, 1e-4, 0.0)})})})
    return veh


def gain(cell, eq):
    Am, Bm, _ = linearise(cell, eq)
    m = Bm.shape[1]
    Mx = np.zeros((NS + m, NS + m))
    Mx[:NS, :NS] = Am * DT
    Mx[:NS, NS:] = Bm * DT
    E = expm(Mx)
    Ad, Bd = E[:NS, :NS], E[:NS, NS:]
    Q = np.diag([1 / 0.05**2] * 2 + [1 / 2.0**2] * 3 + [1e-2] * 6 + [1 / 0.3**2] * 2 + [1 / 0.5**2] * 2 + [1 / 0.3**2, 1 / 0.5**2])
    scale = (cell.hi - cell.lo) / 2
    R = np.diag(1 / scale**2) * 4.0
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    cl = np.abs(np.linalg.eigvals(Ad - Bd @ K)).max()
    return K, float(cl)


def run(cellname, lost, seed, T=10.0):
    cell = CELLS[cellname](lost)
    eq = eq_motor(cell) if cell.kind == "motor" else eq_rate(cell)
    K, rho = gain(cell, eq)
    rem = float(cell.eff[lost])
    av = AviaryConfig(drones=[vehicle(cellname, lost, rem)], render=False).instantiate(np_random=np.random.default_rng(seed))
    d = av.drones[0]
    cl = av.client
    av.set_mode(-1 if cell.kind == "motor" else 0)
    r = eq["r"]
    cl.resetBaseVelocity(d.Id, [0, 0, 0], [0, 0, r])
    a0 = eq["a"]
    ybar = eq["pwm"]
    target = np.array([0.0, 0.0, Z0])
    nsub = 3  # 120 Hz control steps per 40 Hz agent step
    dist, tilt, spin, sat = [], [], [], 0
    crashed = False
    for k in range(int(T / DT)):
        p, q = cl.getBasePositionAndOrientation(d.Id)
        v, w_world = cl.getBaseVelocity(d.Id)
        Rm = np.array(cl.getMatrixFromQuaternion(q)).reshape(3, 3)
        gb = Rm[2, :]  # world up in body
        wb = Rm.T @ np.array(w_world)
        psi = np.arctan2(Rm[1, 0], Rm[0, 0])
        Rz = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
        e = np.array(p) - target
        prot = Rz.T @ e[:2]
        vrot = Rz.T @ np.array(v)[:2]
        x = np.r_[gb[0], gb[1], wb - [0, 0, r], d.motors.get_states() - ybar, prot, vrot, e[2], v[2]]
        a = a0 - K @ x
        ac = np.clip(a, cell.lo, cell.hi)
        sat += int(np.any(np.abs(ac - a) > 1e-9))
        av.set_setpoint(0, ac)
        for _ in range(nsub):
            av.step()
        dist.append(float(np.linalg.norm(e)))
        tilt.append(float(np.arccos(np.clip(gb[2], -1, 1))))
        spin.append(float(wb[2]))
        if p[2] < 1.0 or np.linalg.norm(e) > 10:
            crashed = True
            break
    av.disconnect()
    n2 = int(2 / DT)
    return dict(cell=cellname, lost=lost, seed=seed, rho_discrete=rho, survived_s=len(dist) * DT, crashed=crashed,
                mean_dist_last2s=float(np.mean(dist[-n2:])), max_tilt_rad=max(tilt), spin_mean_last2s=float(np.mean(spin[-n2:])),
                model_spin=r, steps_with_clipped_action=sat)


if __name__ == "__main__":
    names = sys.argv[1:] or ["M-0.8", "R-bound", "R-noyaw+B", "R-partial", "R-bound-12", "R-noyaw-B8", "R-bound-50"]
    out = []
    for nm in names:
        for lost in (0, 1):
            for seed in range(3):
                res = run(nm, lost, seed)
                out.append(res)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    json.dump(out, open("paper/labels2/lqr_rollout.json", "w"), indent=1)
