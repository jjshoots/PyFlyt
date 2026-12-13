# Does Reachability Predict Learnability? A Registered Test Behind a Flight-Control Interface

**Summary.** A policy that controls a multirotor through a control interface can only cause the motor commands that the interface lets through. We ask whether a steady-state calculation of that reachable set, which takes seconds, predicts whether reinforcement learning (RL) can learn to hold position after a rotor loss. Done so far: the calculation, for nine interface settings on a hexarotor, and a screen with hand-written controllers (20 episodes each). Not done: any training. The registered test: the calculation must match what RL learns in at least 7 of 9 settings and in at least 2 more than each of two simpler predictors. This document is the plan, fixed before training. A dagger (†) marks a literature fact not yet checked against the full paper.

## 1. The observation that motivates the question

Task: a hexarotor with six rotors in a ring, spins alternating, hovers at a point in an open-source multirotor simulator (released). One rotor loses all thrust between 1 s and 3 s into a 10 s episode. The screen:

| Controller | Policy output | Told which rotor failed | Held position |
|---|---|---|---|
| Simulator's default position controller | position | no | 0 of 20 |
| Hand-written, with spin compensation | one command per rotor | yes | 20 of 20 |
| The same | one command per rotor | no | 0 of 20 |
| Hand-written, about ten minutes of tuning | body-rate setpoints within ±π rad/s | yes | 0 of 20 |
| The same | body-rate setpoints up to 50 rad/s | yes | 0 of 20 (spun at 15 rad/s, crashed after about 5 s) |
| Older hand-written controller, no spin compensation; code lost | one command per rotor | yes | 12 of 20; no crash in 20 of 20 |

The easy reading is "learn at the motors, not above them". The calculation says otherwise. The part of the stack that maps torque demands to rotors could still hold the vehicle up after the loss (margin 1.71, defined below). What prevents it is the feedback loop above that part: its yaw channel opposes the spin that the solution needs. With the default settings the margin is 0.27; with a wider setpoint bound it is 1.32. (An earlier figure of 0.92 to 0.95 for the default was an error and is superseded.) So the calculation names single changes that should flip what can be learned.

## 2. Terms

- **Interface**: what the policy outputs. *Motor*: one command per rotor, a fraction of the full command, capped (default 0.8; thrust goes as the square). *Body rate*: three body-rate setpoints inside a **bound** (default ±π rad/s) and a thrust; a **rate loop** multiplies the rate error by fixed gains to get torque demands; the **allocation**, a fixed matrix computed from the healthy airframe, turns the demands into rotor commands.
- **Cell**: one interface with one setting of cap, bound, gains and fault severity. Each is one configuration file with a hash. All nine need no new simulator code.
- **Thrust remaining**: the fraction a failed rotor keeps; 0 is full loss.
- **Fault flags**: one 0/1 value per rotor in the observation, 1 once its fault has begun. Every cell observes them, with one time step of state.
- **Margin**: for a cell and a lost rotor, the largest steady total thrust, divided by weight, that the policy can cause with zero net roll and pitch torque and with yaw torque balanced by drag at whatever spin results. It is the worst value over the six rotors. This is the attainable-moment-set idea (Durham 1993†) and close to the control-authority index (Du et al. 2015†).
- **Label**: *feasible* if the margin is at least 1.15 (a 15% reserve; a judgment), *infeasible* if below 1.0.
- **Condition**: an evaluation setting. *S_fault*: the hexarotor, a rotor loss in every episode. *S_nofault*: no loss.

## 3. The question and the test

**We ask whether** the label predicts whether PPO learns to hold position in each cell, and whether one change that flips the label flips the learned outcome.

**Worked example (motor, cap 0.8, rotor 0 lost).** Roll and pitch balance force the opposite rotor off. Four rotors remain at 0.8: 4 x 0.5 N x 0.8² = 1.28 N against a weight of 0.981 N, so the margin is 1.305. A linear program gives the same. For a body-rate cell the rotor commands must also be an output of the allocation applied to gain x (setpoint - rate), with setpoints inside the bound.

**What is known and what is new.** The motor half is the relaxed-hover computation (Mueller and D'Andrea 2016†). Leaving yaw uncontrolled is a published fix for hexarotors (Du, Quan and Cai 2015†); here the calculation says it is not enough alone (0.52) and is enough with a 5.1 rad/s bound (1.36). The new part is carrying the relaxed-hover condition through the loop gains and the setpoint bound, and testing the label against what RL learns.

**Rivals.** *Interface-only*: motor cells are learned, body-rate cells are not. *Allocation-only*: a cell is learned if the allocation alone, with a free input, could hold the vehicle up.

## 4. The grid

| Cell | One change from | Margin | Reachability | Interface-only | Allocation-only |
|---|---|---|---|---|---|
| M-0.8: motor, cap 0.8 | - | 1.31 | F | F | F |
| M-0.65: cap 0.65 | M-0.8 | 0.86 | I | **F** | I |
| R-stock: body rate, defaults | - | 0.27 | I | I | **F** |
| R-bound: bound 9.6 rad/s | R-stock | 1.32 | F | **I** | F |
| R-bound-5: bound 5 rad/s | R-stock | 0.68 | I | I | **F** |
| R-gain: best rate gain in a x100 range | R-stock | 0.75 at most | I | I | **F** |
| R-noyaw: yaw gains zero | R-stock | 0.52 | I | I | **F** |
| R-noyaw+B: also bound 5.1 rad/s | R-noyaw | 1.36 | F | **I** | F |
| R-partial: thrust remaining 0.32 | R-stock | 1.32 | F | **I** | F |

F = feasible, I = infeasible; bold marks a disagreement with reachability. Four cells are feasible, five infeasible. Each rival disagrees with reachability on four cells, and the two rivals agree with each other only on M-0.8. Six pairs differ by one change and carry opposite labels: M-0.8/M-0.65; R-stock/R-bound; R-stock/R-partial; R-noyaw/R-noyaw+B; R-bound-5/R-bound; R-bound-5/R-noyaw+B (at the freeze R-bound-5 takes the bound 5.1, so the last pair differs in the yaw gain only). A cell with a strong integral term was computed (0.70) and left out: it repeats R-gain's mechanism and its label depends most on the model.

**Assumptions that move labels.** (1) The loop's integral term stays near zero: with the default gains it would take about 1e5 s to settle and an episode lasts 10 s. Under the other reading (full equilibrium) R-noyaw becomes feasible (1.46) and R-partial falls between the thresholds (1.04); the other labels hold. The registered labels use the first reading; a mismatch on those two cells is read against both. (2) Yaw is damped only by one drag coefficient; spin rates scale with it. (3) The policy's outputs stay inside the bound; the simulator does not clip, so the training harness does. The stability of the spinning states is not computed.

## 5. Metric and procedure

**Metric: position-hold success.** An episode succeeds if it lasts 10 s with no ground contact, stays within 3 m of the origin, and its mean distance to the start is below 0.5 m over the last 2 s. Yaw is free. Higher is better. One evaluator scores policies and hand-written controllers.

**Outcome of a cell.** From the Student-t 95% interval of the per-seed mean success on S_fault: *learned* if the lower end is at least 0.60, *not learned* if the upper end is at most 0.20, otherwise *unclear*. These two numbers are **the bars**; they are a judgment, set inside the screen's 20-of-20 and 0-of-20 rows.

**Training.** PPO only. Half the training episodes have a rotor loss. The reward's yaw-rate penalty is set to zero in every cell, because it fights the spinning solution; M-0.8 is also run with the default reward and reported.

**Seeds.** Four disjoint sets: train, dev, screen (used by the hand-written runs so far; never evaluation) and evaluation. Hand-written results that could move the bars, the radius or the budget come from screen or dev seeds only. Evaluation seeds are read once, after the freeze, by trained policies and hand-written baselines together: 100 episodes per seed.

**Baselines.** The hand-written controllers, on every condition. Current values are the screen's (table above; screen seeds).

**Pilot.** M-0.8, R-stock and R-bound, 4 seeds each, 5e6 steps; one repeat at 1e7. R-bound is the feasible body-rate cell because it is one change from R-stock and is the cell that the 50 rad/s crash calls into doubt. The budget **B** is the one at which M-0.8 reaches 0.80 post-loss success and all arms reach 0.90 with no loss, on dev seeds. If M-0.8 fails at 1e7, the study stops and the result is recorded. If R-bound is not learned, the body-rate family is tuned on that cell once, and then the study's sponsor decides. The seed count **n** per cell is the smallest for which, at the upper 80% bound of M-0.8's between-seed standard deviation, the interval's half-width is 0.15 or less (minimum 5).

**Tuning.** Each family (motor, body rate) gets 8 PPO settings x 2 seeds, on dev seeds and no-loss success only.

**Freeze.** Stage 1, before the pilot: seed file, the table above with all three predictors' labels, the calculation's code, the hand-written controllers, the bars, the radius and section 6. Stage 2, after the pilot: B, n and the tuned settings, citing stage 1. Both are dated commits.

**Cost.** Expected 140 CPU-core-hours, cap 350; $0 external spend; no GPU; cap 7 days wall-clock on one workstation.

## 6. Registered tests

**Pass, as a count.** Reachability matches at least 7 of the 9 cells, and at least 2 more cells than each rival. An unclear cell is a mismatch for every predictor.

On this grid the rule is equivalent to: at most 2 mismatches, at most 1 among the four cells where interface-only disagrees and at most 1 among the four where allocation-only disagrees. It then also holds that at least 3 of the 6 opposite-label pairs are matched in both members. It cannot be passed by design: if either rival is right everywhere, reachability scores 5.

**Chance level.** Not a coin flip. A random labelling with four feasible cells passes with probability at most 16.7% (21 of 126 labellings, worst case over outcomes); at 8 of 9 the figure is at most 4.8%. If the nine outcomes were independent coin flips, 34 of 512 patterns (6.6%) would pass.

**Kill test.** "On the rotor-loss hover task, condition S_fault, N = 100 episodes per seed, over the 9 registered cells, compare the reachability label against the better of the interface-only and allocation-only labels on the number of cells whose learned outcome matches the label, with n seeds per cell at B steps per run, to measure the noise band (each cell's Student-t 95% interval, which fixes its outcome). If reachability does not beat the better rival by at least 2 cells beyond that band, with at least 7 of 9 matched, we stop the 'reachability predicts learnability' thread and record the null result in the project's findings record. A miss is not rerun at a larger budget. Written 2026-12-11, before the first training run. Cost cap: $0 external spend, 350 CPU-core-hours, 7 days wall-clock."

**Also reported, never a pass by themselves.** The match count over the seven body-rate cells, whose labels depend on the loop or the bound. Mismatches by direction: infeasible but learned (the steady-state model misses a dynamic solution) and feasible but not learned (a search failure or an unstable state).

**Gated, each with labels committed first.** (a) A hexarotor extension with a fault-aware allocation (margin 1.46) and a residual interface; both need new code. Re-solving the allocation is classical (Johansen and Fossen 2013†), so a pass there reproduces a known result through RL. (b) A replication on an octorotor; on a miss the claim says "hexarotor".

## 7. Related work

| Work | Does | Lacks here |
|---|---|---|
| Action-space studies (Peng and van de Panne 2017; Martín-Martín et al. 2019; Aljalbout et al. 2024; Kaufmann et al. 2022)† | Compare interfaces by trained performance | No prediction before training; no actuator loss |
| Rotor-loss controllability (Mueller and D'Andrea 2014, 2016; Du et al. 2015; Michieletto et al. 2018)† | When hover survives; relaxed hover | Nothing on a learned policy behind a loop and a bound |
| Learned fault tolerance (arXiv 2109.10488: motor-level RL on a quadrotor, yaw not regained; arXiv 2503.02649)† | One airframe, one interface | No interface comparison |
| History-based adaptation (Kumar et al. 2021; arXiv 2505.08223)† | Infer the change from history | Another intervention; not tested here |
| Multirotor generalist policies (arXiv 2509.11481; 2606.10857)† | One policy over airframes, real flights | One interface each; no rotor loss |

We found no study that compares action spaces for multirotor fault tolerance; the search was by topic, not systematic.

## 8. Limits

1. Simulation only: no rotor interaction, no sensor noise, no comparison with flight data.
2. Nine cells, one airframe, one fault type, one algorithm. The result is a count, not a rate.
3. The grid was designed by people who knew the labels. The defence is the table in section 4, committed first, and a rule that neither rival nor a constant guess can pass.
4. One measured hint already runs against the calculation: the 50 rad/s hand-written controller crashed where a 9.6 rad/s bound is labelled feasible. Ten minutes of tuning makes it weak, but stability is the likeliest gap.

---
---

# Owner annex (not part of the reviewer copy)

**What changed from v3, and why.**
- The grid is computed (`labels/LABELS_REPORT.md`, `labels.json`, `model.py`; commit `26e1b79`). R-stock's margin is 0.269, not 0.92-0.95; the blocker is the yaw rate loop, not the roll/pitch reach.
- The primary test now runs on nine cells that need no new code. R-int is dropped. R-noyaw, R-noyaw+B and R-bound-5 are added. The fault-aware allocation and the residual interface are a gated extension.
- The pass rule is a plain count with a computed chance level. The pilot has a feasible body-rate cell and registered outcomes. Intervals are Student-t; n comes from M-0.8's spread.
- The Information panel is parked (motor without flags, with and without a history window): no decision depends on it. The airframe panel is cut from the reviewer copy; Y6 evaluation costs nothing and can be reported if wanted.

**This replaces recorded positions:** `PYFLYT_V2_PLAN.md:462` ("the config architecture is the thesis") and the venues at `:12` and `:479` (RA-L, IROS 2027). Whether the trade is worth weeks of work and the showcase rests on your judgment; the cost of a wrong interface choice is not sized anywhere.

**Decisions needed from you.**
1. Thesis: "reachability predicts learnability".
2. Scope given up: the 22-environment showcase, PettingZoo, non-multirotor vehicles; 11 environments stay unverified.
3. PPO library, and where the harness lives (in the repo, or in `paper/`).
4. Reward: a yaw-rate weight field on the fault task's Config, default unchanged, 0 for the study.
5. The bars: 0.60 / 0.20; pilot 0.80 and 0.90; radius 0.5 m; pass at 7 of 9 (chance at most 16.7%) or 8 of 9 (at most 4.8%, and one mismatch kills it). I recommend 7.
6. Whether the fault-aware allocation and the residual interface are built at all.

**Next milestone (one): the stage-1 freeze.** One commit with the seed file (screen seeds 0-19 and the docs' seeds 1000-1019 excluded from evaluation), `labels.json` with the three predictors' labels for the nine cells (R-bound-5 recomputed at bound 5.1), the calculation's code, the screen's hand-written controllers, the bars and the text of section 6. **Check:** a test recomputes every margin from the commit and matches `labels.json`. Until you rule on decision 3 it lives in `paper/` (untracked). Cap: $0, 2 core-hours, 2 days.

**Exists and to build.**

| Item | State | Effort |
|---|---|---|
| Fault task, both interfaces, flags, thrust remaining, gains as data (`PyFlyt/gymnasium_envs/quadx_envs/multirotor_rotor_fault_env.py`, `PyFlyt/env_base/utils/rotor_fault_sampler.py`, `PyFlyt/core/vehicles/presets.py:76`) | Exists | 0 |
| Calculation and screen controllers (`paper/labels/`, `paper/screen/`) | Exist, untracked | 1 day to clean and commit |
| Reward weight field | To build | 0.5 day |
| Harness: PPO, evaluator, action clipping, wider-bound cells, 50/50 fault mix (the task faults every episode by default), seed file | To build | 5 days |
| Pilot, tuning, main run | To run | 1.5 weeks |
| Writing | To do | 2 weeks |
| Gated: fault-aware allocation (`MixerConfig` member), residual interface, octorotor labels | To build only on a pass | 1 week |

**Compute, itemised** (one run of 5e6 steps is about 1.07 core-hours at an assumed 1,300 steps/s per core; the pilot measures the real rate). Pilot 3 x 4 runs: 13. Tuning 2 x 8 x 2 runs: 34. Main 9 cells x n = 8: 77. M-0.8 with the default reward: 9. Evaluation and baselines: 5. Total about 140; cap 350. The cap holds up to n = 30 at 5e6 steps or n = 12 at 1e7; above that the plan returns to you. The gated work is outside the cap.

**Venue.** RLC 2027 main track (date not announced; 2026 was 5 March). On a miss: a short paper on the mismatch record. ICLR 2027 has passed.

**Alternatives considered.** v2's interface x information x allocation factorial (the screen removed its premise); a cross-embodiment benchmark (the hexarotor-to-Y6 shift is easy); a dynamic feasibility check by trajectory optimisation as the predictor (covers transients, costs more, a different question).

**Working files:** `paper/` (untracked): outlines v1-v3, the three tallies, `screen/`, `labels/`. This file is in the session scratchpad and should be copied there.
