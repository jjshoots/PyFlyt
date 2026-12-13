# Free screen (milestone 1), run 2026-12-11 at commit 26e1b79. $0, about 60 minutes, scratch only. Per-episode data: screen_results.json. Scripts: part1.py, part1b.py, part1c.py, sim.py, assemble.py.

Settings: PyFlyt/Multirotor-Rotor-Fault-v0, 40 Hz, 10 s episodes, episode seeds 0..19, default fault (one rotor, full loss, rotor at random, onset uniform in 1-3 s). Each rotor gives at most 0.50 N; the vehicle weighs 0.981 N; hover is pwm 0.572. Success = full episode, no collision, no out-of-bounds, mean distance to start < 0.5 m over the last 2 s; yaw free.

## Part 1, analysis (W = weight; margin = best achievable thrust / W with roll and pitch torque zero)
(b) Lift, rotors commanded directly: hover with yaw free is feasible for every lost rotor: margin 1.30 at pwm <= 0.8, 2.04 at <= 1.0. Hover WITHOUT spinning works only if the opposite rotor is also off (no yaw authority in one direction).
(c) Fault-blind mixer: if the mixer input could be set freely it IS feasible (margin 1.53-1.71): the command shuts down the dead rotor's spin group, leaving a tri-rotor spinning at about 15.7 rad/s. But a policy sets body-rate setpoints, the stock rate loop is proportional-only (gain 0.04), and setpoints are bounded at +-pi: roll/pitch mixer input is capped at 0.126 and the yaw loop works against the spin. In that steady-state model it is INFEASIBLE for all 6 rotors: best 0.92-0.95 W, with 16-21% of one rotor's moment left unbalanced.
(d) Fault-aware mixer: feasible for every rotor, margin 2.04.
(e) Airframe: in mode 0 each airframe gets its own mixer built from its geometry (multirotor.py:154), so Y6 responds to commands exactly as HEX_X does. HEX_X's mixer applied to Y6 leaks pure roll into (0.193, 0.111, -0.029) instead of (0.257, 0, 0) and loses 2/3 of yaw authority. In mode -1 the rotor index means different things on the two airframes: per-index similarity 0.80, 1.00, 0.23, 0.39, 0.80, 1.00.

## Part 2, scripted controllers, 20 episodes each
| Row | Position-hold success | No-failure | Final 2 s distance | Behaviour |
|---|---|---|---|---|
| R1 position mode (7), stock cascade, rotor loss | 0/20 | 0/20 | - | crashes 0.6 s after the fault |
| R2 body-rate mode (0), zero rates + hover thrust | 0/20 | 0/20 | - | crashes at 1.05 s, BEFORE the fault (invalid reference: see surprises) |
| R3 motor mode (-1), fault-aware, flags observed | 20/20 | 20/20 | 0.11 m | spins about 9 rad/s |
| R3 with a yaw-torque target | 20/20 | 20/20 | 0.04 m | spins about 4.4 rad/s |
| R4 = R3 without the flags | 0/20 | 0/20 | - | crashes 0.57 s after the fault |
| R5 body-rate mode (0), fault-aware scripted controller, setpoints <= pi | 0/20 | 0/20 | - | setpoints pinned at +-pi; crashes 1.3 s after the fault |
| R5 with setpoints up to 50 rad/s (outside the action space) | 0/20 | 0/20 | - | spins 15 rad/s; crashes about 5 s after the fault |
| R6 motor mode, HEX_X-wired controller, no fault: on HEX_X / unchanged on Y6 | 20/20 / 20/20 | 20/20 / 20/20 | 0.03 / 0.04 m | the closed-loop controller tolerates the wrong mixer |
| R6 body-rate mode, no fault: on HEX_X / unchanged on Y6 | 20/20 / 20/20 | 20/20 / 20/20 | 0.02 / 0.02 m | |
R3 worked only after spin compensation was added (without it seed 0 crashed at 7.3 s). R5 got about 10 minutes of tuning, so its 0/20 is a weak negative.

## Simulator surprises
- Reset leaves every episode falling at about 0.9 m/s, so open-loop hover thrust (R2) crashes; not a valid reference.
- The environment does not clip actions to its action space.
- The dense reward's yaw-rate penalty is about -2.5 per step at a 15 rad/s spin (works against a spinning hover).

## Reading (the screen agent's; inference, not measurement)
- Measured: with flags a motor-level controller holds 20/20 after the loss; without flags 0/20. Every body-rate controller fails 0/20.
- The body-rate failure is NOT a property of the allocation alone: the blind mixer can produce a spinning hover (1c). What blocks it is the stock rate loop (proportional-only, gain 0.04) with the +-pi setpoint bound. So the v2 thesis holds only for this interface as configured; a larger setpoint bound, higher rate gains, or a precessing solution not modelled could change it.
- The airframe half is benign in both modes for closed-loop scripted controllers: mode 0 transfers because each airframe gets its own mixer; the mode -1 scripted controller also tolerated the wrong mixer on Y6. A learned mode -1 policy, whose rotor indices change meaning, may not. The S_frame half of the v2 contrast C is therefore at risk of showing no gap.
