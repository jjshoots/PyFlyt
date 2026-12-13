"""Shared helpers: build env, extract geometry, B matrix, mixer, saturation."""

from __future__ import annotations

import numpy as np

from PyFlyt.core.vehicles.presets import HEX_X, Y6
from PyFlyt.env_base.utils.rotor_fault_sampler import RotorFaultSampler
from PyFlyt.gymnasium_envs.quadx_envs.multirotor_rotor_fault_env import (
    MultirotorRotorFaultEnvConfig,
)

VEH = {"HEX_X": HEX_X, "Y6": Y6}


def make_env(vehicle="HEX_X", mode=-1, faults=True, observe=True):
    sampler = RotorFaultSampler() if faults else RotorFaultSampler(num_faults=0)
    cfg = MultirotorRotorFaultEnvConfig(
        vehicle_pool=(VEH[vehicle],),
        flight_mode=mode,
        faults=sampler,
        observe_faults=observe,
        angle_representation="euler",
    )
    return cfg.instantiate(None)


def geometry(env):
    """Rotor positions (base frame, about CoM), A matrix (wrench per unit w=pwm^2)."""
    d = env.aviary.drones[0]
    cl = env.aviary.client
    base_pos, base_orn = cl.getBasePositionAndOrientation(d.Id)
    rot = np.array(cl.getMatrixFromQuaternion(base_orn)).reshape(3, 3)
    com = d.mixer.config._center_of_mass(d.drone_ctx, base_pos, base_orn)
    pos, A = [], np.zeros((4, len(d.config.rotors.rotors)))
    for i, r in enumerate(d.config.rotors.rotors):
        p = rot.T @ (np.array(cl.getLinkState(d.Id, r.link_id)[0]) - com)
        pos.append(p)
        u = np.array(r.thrust_unit)
        F = r.thrust_coef * r.max_rpm**2
        Q = r.torque_coef * r.max_rpm**2
        m = np.cross(p, u * F) + u * Q
        # rows: Fz, tau_x, tau_y, tau_z  (per unit w = pwm^2)
        A[:, i] = [u[2] * F, m[0], m[1], m[2]]
    return np.array(pos), A, d.mixer.matrix.copy(), d.weight(), d


def saturate(pwm, floor=0.05):
    """Exact copy of Multirotor.update_control's saturation, vectorized over rows."""
    pwm = np.atleast_2d(pwm).copy()
    high = pwm.max(1, keepdims=True)
    low = pwm.min(1, keepdims=True)
    neq = (high != low)[:, 0]
    pmax = np.minimum(high, 1.0)
    pmin = np.maximum(low, floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        add = (pmin - low) / (pmax - low) * (pmax - pwm)
        sub = (high - pmax) / (high - pmin) * (pwm - pmin)
    pwm[neq] += (add - sub)[neq]
    return np.clip(pwm, floor, 1.0)
