# Reachability labels, HEX_X single rotor loss (commit 26e1b79, analysis only, $0)

Margin = largest steady total thrust / weight with roll and pitch torque zero and yaw balanced by drag. Worst over the six lost rotors. F = feasible (>=1.15), I = infeasible (<1.0). Rivals: interface-only (IO), allocation-only (AO: blind mixer with free input |u|<=1, T<=0.8 gives 1.71; for motor cells AO is the cap margin, the same as reachability by definition).

| # | Cell | Setting | Per rotor (0..5) | Worst | Reach | IO | AO | Spin rad/s | Limited by |
|---|---|---|---|---|---|---|---|---|---|
| 1 | M-0.8 | cap 0.8 | all 1.305 | 1.305 | F | F | F | 0 | cap |
| 2 | M-0.65 | cap 0.65 | all 0.861 | 0.861 | I | **F** | I | 0 | cap |
| 3 | R-stock | B=pi, kp 0.04/0.04/0.08 | .40 .27 .40 .40 .27 .40 | 0.269 | I | I | **F** | 3.6-3.9 | yaw loop + roll/pitch reach 0.126 |
| 4 | R-bound | B=9.6 | all 1.315 | 1.315 | F | **I** | F | 9.9 | yaw loop, T bound |
| 5 | R-gain | k=100 (none works) | 1.04 .70 ... | 0.703 | I | I | **F** | 11.7/3.2 | yaw loop |
| 6 | R-int | ki x1e7, lim 1 (none works) | 1.04 .70 ... | 0.70 | I | I | **F** | 11.7 | yaw integral saturates against the spin |
| 7 | R-noyaw | yaw gains 0 | .92 .52 ... | 0.517 | I* | I | **F** | 6.7-8.9 | roll/pitch reach |
| 8 | R-noyaw+B | + B=5.1 | 1.46 1.36 ... | 1.361 | F | **I** | F | 10.8 | roll/pitch reach |
| 9 | R-partial | thrust remaining 0.32 | 1.65 1.32 ... | 1.322 | F | **I** | F | 3.8 | roll/pitch reach, yaw loop |
| 10 | R-aware | aware mixer (no code) | 1.52 1.46 ... | 1.463 | F | I | F | 1.0 | roll/pitch reach, T bound |
| 11 | Alloc blind / aware | input free | 1.712 / 2.038 | | | | | 15.5 / 1.0 | |

Sweeps. Motor: margin = 2.039 cap^2; 1.0 at cap 0.700, 1.15 at 0.751, 1.30 at 0.799. R-bound: B = pi/4/5/6/7/8/10/12/15/>=20 gives 0.27/0.44/0.68/0.98/1.10/1.18/1.35/1.52/1.62/1.71; 1.30 at B ~ 9.6. R-gain: rises to 0.75 at k~3, then 0.70 for k>=8; never 1.0. R-partial: 1.0 at r ~ 0.266, 1.30 at r ~ 0.318. R-noyaw: 1.30 at roll/pitch reach 0.20 (B ~ 5.0 or kp x ~1.6).

Counts over cells 1-9: 4 F, 5 I. IO disagrees on 4 (2, 4, 8, 9); AO disagrees on 4 (3, 5, 6, 7). One-change opposite pairs: M-0.8/M-0.65 (cap), R-stock/R-bound (bound), R-stock/R-partial (thrust remaining), R-noyaw/R-noyaw+B (bound). AO is never below reachability, so it can only disagree on I cells.

**Recommended grid:** 1-4, 5, 7-9, plus R-bound-5 (B=5, 0.68, I), which forms two more pairs (with R-bound via the bound, with R-noyaw+B via the yaw gain) and gives AO one more disagreement. Drop R-int: same mechanism as R-gain, and its label is the most model-dependent.

## Worked example: M-0.8, rotor 0 lost
Unknowns w_j = pwm_j^2 in [0, 0.64]. Rotor j gives 0.5 w_j N, moments (tx, ty) = 0.5 w_j (y_j, -x_j): tx row (0.0375, 0.075, 0.0375, -0.0375, -0.075, -0.0375), ty row (-0.065, 0, 0.065, 0.065, 0, -0.065). Rotor 0 removed. ty=0 gives w5 = w2 + w3. tx=0 gives 2w1 + w2 - w3 - 2w4 - w5 = 0, so w1 = w3 + w4. Fz = 0.5(w1+...+w5) = 0.5(2w5 + 2w1 - w3) <= 0.5(4 x 0.64) = 1.28 N at w3 = 0. So pwm = (-, 0.8, 0.8, 0, 0.8, 0.8): the opposite rotor is off and yaw torque is 0 (two rotors per spin direction), so there is no spin. 1.28/0.981 = 1.305. HiGHS LP (scipy linprog) gives the same.

## Assumptions that matter most
1. **Integrator.** Primary: the integral stays at 0. Stock ki (5e-7, 5e-7, 2.7e-4) moves it by at most 1.6e-5 (roll/pitch) and about 0.05 (yaw) in 10 s, so the loop is in effect P-only. At strict equilibrium (an integral free where the error is 0, saturated elsewhere), R-stock stays I (0.70), R-bound stays F (1.24), R-partial becomes band (1.04), and **R-noyaw becomes F (1.46)**.
2. **Yaw drag** is only `rotational_drag_coef` 1e-4 r|r| (PyBullet damping is set to 0; rotor drag is off). Spin rates scale with it.
3. Thrust command bound 0.8 (the env bound); the env does not clip actions, so I assume the policy stays in its action box.

## Surprises
- The screen's 0.92-0.95 for R-stock was the thrust at the least-tilted point, not a zero-tilt margin. The true margin is 0.27 (worst).
- **The main blocker is the yaw rate loop, not the roll/pitch reach.** The blind-allocation spinning hover needs a yaw command that follows the spin; the loop outputs 0.08(sp - r), which opposes any spin faster than the bound. A wider bound works; a higher gain makes it worse. A strong roll/pitch reach with the stock yaw loop gives at most 0.85.
- The motor-cell optimum does not spin.
- Dithering (convex hull, LP) changes no label (R-stock 0.29, R-noyaw 0.52).

Not computed: R-int with the limit raised to 2-5 (the solver fails; at L=5 a strict-reading check gave 1.77, unverified); stability of the spinning equilibria.
