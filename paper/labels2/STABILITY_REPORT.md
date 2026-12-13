# Stability of the hover equilibria, new cells, chance level (commit 26e1b79, analysis only, $0)

Scripts and data are in this folder. `stability.py` finds equilibria and linearises, `margins.py` computes the new cells, `lqr_rollout.py` and `hint50.py` run the headless checks, `integrator.py` covers task 4, `chance.py` (output in `chance_output.txt`) covers task 5, and `assemble.py` writes `stability.json`.

## Method
- **Equilibrium.** Thrust = weight, level, spin axis = body z (tilt 0; with Ixx = Iyy the gyroscopic term is zero there).
  - Freedom: 2-D for the motor cells (5 commands, 3 equations), 1-D for rate cells with a yaw gain, and an isolated point when the yaw gains are zero.
  - From that family I take the point that maximises the smallest policy-input headroom. Headroom = distance to the nearer bound / full range.
- **Linearisation, 17 states:** reduced attitude (g_x, g_y), body rates, 6 rotor throttles with the motor lag (tau = 0.01 s, motors.py:308, included), and position and velocity in a frame turning with the yaw (time-invariant), plus height.
  - Motor cells: the input map is the 5 live pwm commands.
  - Rate cells: setpoints and T pass through the P+D rate loop (integral 0), the blind mixer, the exact saturation and the dead rotor.
- **Test:** PBH stabilisability, the same test on the 40 Hz zero-order-hold model, and a constructive check: a discrete LQR at 40 Hz, through the cell's clipped interface, in the simulator (headless), 3 seeds x 10 s per lost-rotor class.

## Table (worst of the rotor classes {0,2,3,5} and {1,4})

| Cell | Margin | Steady | Spin at hover, rad/s | Min headroom | Stability | Aug. (any) | Aug. (headroom) |
|---|---|---|---|---|---|---|---|
| M-0.8 | 1.305 | F | 1.9 | 12.2% | stabilisable with headroom | F | F |
| M-0.65 | 0.861 | I | - | - | no hover | I | I |
| R-stock | 0.269 | I | - | - | no hover | I | I |
| R-bound | 1.315 | F | 7.3 | 16.0% | stabilisable with headroom | F | F |
| R-bound-5 (5.1) | 0.708 | I | - | - | no hover | I | I |
| R-gain | 0.70-0.75 | I | - | - | no hover | I | I |
| R-noyaw | 0.517 | I | - | - | no hover | I | I |
| R-noyaw+B | 1.361 | F | 9.3 | 7.2% (sp_roll) | within 10% | F | **I** |
| R-partial | 1.322 | F | 3.3 | 6.5% (sp_roll, sp_yaw) | within 10% | F | **I** |
| R-bound-12 (new) | 1.521 | F | 8.3 | 17.1% | with headroom | F | F |
| R-noyaw-B8 (new) | 1.461 | F | 9.3 | 18.4% | with headroom | F | F |
| R-bound-50 | 1.712 | F | 14.3 | 32.7% | with headroom | F | F |

- **Every hover equilibrium is stabilisable.** Open-loop eigenvalues all have real part 0 or below, and nothing grows exponentially. Tilt, velocity and position form a repeated chain at ±j·spin in the rotating frame; this is the triple integrator of the world frame. Height adds a double zero.
- The uncontrollable modes are only throttle combinations at -100 (2 or 3 of them), so the PBH rank is 15/17 (rate cells) or 14/17 (zero yaw gains), and 17/17 for motor cells.
- No input or rotor is at a bound at any chosen point.
- **All 42 LQR rollouts held 10 s.** Error at most 0.015 m, tilt at most 0.026 rad, the spin matched the model to within 2%, and no action was clipped.
- **Motor cell, non-spinning hover.** The opposite rotor sits at 0, where its local authority is 0, and yaw torque is then tied to roll and pitch torque (rank 3). The yaw-rate mode at 0 is uncontrollable, so this hover is **not stabilisable**. The spinning hover is.
- **Where the augmented predictor differs.** With the headroom requirement it differs on R-noyaw+B and R-partial (F to I). Without it, it equals the margin label on all nine cells.

## New cells
- **R-bound-5 at bound 5.1:** margin 0.708 per rotor (.948 .708 .948 .948 .708 .948), label I. An independent solver gives 0.949 / 0.709.
- **Held-out candidates:**
  - R-bound-12: margin 1.521, all rotors.
  - R-noyaw-B8 (yaw gains 0, bound 8): margin 1.461.
  - Both are stabilisable with headroom, and their LQR rollouts held.
- **Recommendation for the pilot: R-bound-12.** It is the stock interface with only the bound changed, so it calibrates the budget on the same mechanism (yaw loop plus reach) that R-bound and the 50 rad/s doubt are about. It has the largest margin and headroom. R-noyaw-B8 is no more held-out: it is R-noyaw+B with a wider bound.

## 50 rad/s
- Margin 1.712 (F).
- Hover equilibria exist for spins of 6.8 to 15.7 rad/s, and all are stabilisable.
- Rotor headroom falls from 22% at 14 rad/s to 16.5% at 15 rad/s and to 3% at 15.6 rad/s: the dead rotor's spin group reaches the pwm floor.
- An LQR set up at the 15 rad/s equilibrium held 10 s (3/3 seeds per class).
- **Reading.** The crash is **not explained by instability**, and not by the integrator: yaw drift is about 0.005 in 5 s, against u_yaw ≈ 0.29.
- **Most likely cause: the controller design** (an inference). R5 gives yaw zero weight, so nothing regulates the spin and it can drift toward the floor-saturation edge near 15.7 rad/s. The mechanism is not verified: no traces were analysed.

## Integral term
dI/dt = ki·e (`_pid_impl.py:90-92`), with defaults ki = (5e-7, 5e-7, 2.7e-4) and lim 1 (`presets.py:86-91`).

**Roll/pitch.** Level hover gives e = sp, so the integral only adds reach. The one label it can change is R-noyaw (I to F):
- It needs I = 0.053 to reach 1.0, at a rate of at most ki·π = 1.57e-6/s, so **3.4e4 s**.
- It needs I = 0.068 to reach 1.15, so **4.3e4 s**.
- "About 1e5 s" has the right order but is about 2.5x high.
- Full reach (lim 1) leaves R-stock at 0.85 and R-bound-5 at 0.97 (both still I).

**Yaw.** Beyond the bound the integral winds against the spin, at ≥ ki(|r| - B), about 1e-4 to 2e-4/s.
- It stops once the spin falls inside the bound, at I ≈ 0.035 for R-bound (margin 1.27) and 0.065 for R-partial (about 1.27).
- That takes about 4e2 s. **No label changes at any time.**
- **Correction to the labels' strict reading.** For R-partial it is not 1.04: a feasible point verified directly gives ≥ 1.25 (`check_strict_partial.json`). That solver missed it.

## Chance level (exhaustive; `chance.py`)
- **What is randomised:** only the predictor, uniform over the C(9,4) = 126 labellings with four F. Outcomes and rivals are fixed.
- **At 7 of 9:**
  - Maximum over the 512 outcome patterns: 21/126 = 16.7%. It is attained at 126 patterns, including outcomes = reachability.
  - Reachability passes on 34/512 = 6.6% of patterns.
- **At 8 of 9:**
  - Maximum 6/126 = 4.8%; at outcomes = reachability it is 1/126.
  - Reachability passes on 10/512 = 2.0%.
- All three earlier figures are confirmed. Allowing "unclear" outcomes (3^9 patterns) leaves the maxima unchanged.

## Assumptions
1. Headroom is measured at the best hover point, and 10% is a judgment. M-0.8 sits at 12.2%, and the two cells that flip sit at 6.5-7.2%.
2. The integral is 0 (the labels' reading). Yaw is damped only by drag 1e-4·r|r|, motor noise is left out of the linearisation (it is in the rollouts), and the rate loop is treated as continuous (its poles are 20-100 rad/s against 120 Hz).
3. The LQR uses full simulator state, throttles included: it proves the equilibrium can be held, not that PPO finds it.

## Not done
- Tilted-axis relaxed hovers.
- A robustness margin (gain or delay) for each cell.
- An analysis of the R5 crash traces.
- The strict-reading margins of R-stock and R-noyaw, which may also be solver lower bounds.
