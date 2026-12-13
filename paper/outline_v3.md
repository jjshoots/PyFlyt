# Outline v3: does reachability predict learnability behind a control interface?

# PART A. The paper

**What this document is.** A registered plan for a paper. Nothing has been trained. One free screen has been run (analysis plus hand-written controllers, 20 episodes per row, on the released simulator); its numbers appear below as progress notes, not as results. A dagger (†) marks a literature fact taken from an abstract or a search summary and not yet checked against the full paper.

## A1. Terms

- **Task.** A hexarotor hovers at a point for 10 s; the policy acts at 40 Hz. In half the episodes one rotor, picked at random, loses all thrust at a random time between 1 s and 3 s (**rotor loss**). **Thrust remaining** is the fraction a faulted rotor keeps: 0 is full loss.
- **Flat hexarotor**: 6 rotors in a ring, spin directions alternating. **Y6**: 3 arms, each with two counter-rotating rotors.
- **Interface**: what the policy outputs. *Motor*: one command per rotor, each a fraction of the full motor command, capped at 0.8 (thrust goes as the square, so 64% of full thrust). *Body rate*: three body-rate setpoints, bounded at ±π rad/s, and a collective thrust; a **rate loop** (a feedback controller with fixed gains) turns the rate error into torque demands, and the allocation turns those into motor commands. *Residual* (not yet implemented): body rate plus a bounded per-rotor correction added after the allocation.
- **Allocation**: the fixed matrix, computed from rotor positions and spins, that maps a demanded roll, pitch and yaw torque and thrust to one command per rotor. *Fault-blind*: it always assumes the healthy airframe (the simulator's behaviour today). *Fault-aware* (not yet implemented): it is solved again without the lost rotor.
- **Fault flags**: one 0/1 value per rotor in the observation, 1 once that rotor's fault has begun. No severity, no timing.
- **Reachable set** of an interface: every steady motor-command vector the policy can cause, given the allocation, the rate-loop gains, the setpoint bounds and the motor cap.
- **Cell**: one interface with one setting of those items. Each cell is one serialized configuration with a hash.
- **Flight dome**: a sphere of 3 m radius about the origin; leaving it ends the episode as a failure.

## A2. Hypothesis and primary test

**We ask whether** a steady-state reachability test, which costs seconds and needs no training, predicts whether reinforcement learning can learn to hold position after a rotor loss behind a given interface. We further ask whether a single change that flips the test's label (a wider setpoint bound, a higher loop gain, a fault-aware allocation, a lower motor cap) flips what is learned, and a change that does not flip it does not.

**The reachability test.** For a cell and a lost rotor, search the reachable set for a steady state with zero net roll and pitch torque, yaw free (the vehicle may spin; yaw torque is balanced by drag), and report the **margin**: the largest thrust reached, divided by weight. The label is *feasible* if the worst margin over the six rotors is at least 1.15 and *infeasible* if below 1.0. Cells are designed to stay out of the band between. Yaw is free because theory says a flat hexarotor loses static hover after one rotor loss and can hold position only while spinning (Du et al. 2015†; Mueller and D'Andrea 2014†; Michieletto et al. 2018†).

**Primary comparison.** Ten cells are labelled by the test before training. PPO is trained on each. The test's labels are compared with the learned outcomes, and against two simpler predictors: *interface-only* (motor learns, body rate does not) and *allocation-only* (feasible if the allocation alone could produce the motor commands). The registered test is in A6. It can fail both ways: a policy may exploit transients the steady-state model omits, or fail to find a solution that exists.

## A3. Problem

**Checkable behaviour (the screen; progress notes, 20 episodes per row).** After one rotor loss on the flat hexarotor: a hand-written motor-level controller that reads the fault flags held position in 20 of 20 episodes (0.11 m from the start, spinning at about 9 rad/s); the same controller without flags, 0 of 20. Every body-rate controller failed, 0 of 20, including a fault-aware hand-written one with about ten minutes of tuning. The reading "the allocation is the obstacle" is wrong: the analysis shows that the fault-blind allocation could produce a spinning hover if its input were free (margin 1.53 to 1.71). What blocks it is the rate loop (in effect proportional-only, gain 0.04) together with the ±π setpoint bound: margin 0.92 to 0.95. For the motor interface the margin is 1.30. So two rows already agree with the test, and neither simpler predictor explains both the margins and the cause.

**The gap.** Studies of action spaces compare interfaces by trained performance (Peng and van de Panne 2017†; Martín-Martín et al. 2019†; Aljalbout et al. 2024†; Kaufmann et al. 2022† for one quadrotor). We found none that predicts, before training, which interface settings permit adaptation to a structural fault, or that tests such a prediction.

**Who pays.** The value is scientific. The test would serve anyone who must pick an interface, loop gains and bounds before spending training compute on a fault-tolerant controller. The cost of a wrong pick is not sized; we found no number.

## A4. Cells

All cells: flat hexarotor, rotor loss, fault flags observed, observation of one time step (state, previous action, rotor throttles, flags), same network.

| Label | Cell | Margin (label) | Implemented |
|---|---|---|---|
| M-0.8 | Motor, cap 0.8 | 1.30 (feasible) | yes |
| M-0.65 | Motor, cap 0.65 | about 0.86, from the square law (infeasible) | yes |
| R-stock | Body rate, fault-blind, stock loop and bounds | 0.92-0.95 (infeasible) | yes |
| R-partial | R-stock with thrust remaining above the test's threshold | to compute | yes |
| R-bound | R-stock with a wider setpoint bound | to compute | yes |
| R-gain | R-stock with a higher rate gain | to compute | yes |
| R-int | R-stock with a strong integral term | to compute | yes |
| R-aware | Body rate, fault-aware allocation | to compute (2.04 for the allocation alone) | no |
| Res-lo, Res-hi | Residual, correction bound below and above the test's threshold | by choice of bound | no |

For each "to compute" cell, the setting is the smallest value in a stated range that gives a margin of 1.30; if none does, the cell runs at the end of the range and is labelled infeasible. The committed grid must hold at least three cells of each label and at least two pairs that differ by one change and carry opposite labels (M-0.8 and M-0.65 are one). One weak disagreement is already on record: a hand-written body-rate controller with setpoints up to 50 rad/s spun at 15 rad/s and still crashed.

**Secondary panels, outside the primary test.** *Information*: M-0.8 without flags, with one time step and with a 16-step history (0.4 s). Being told and inferring from history are different interventions (Kumar et al. 2021†; arXiv 2505.08223†); reported descriptively. *Airframe*: every trained policy is run unchanged on the Y6 with no fault. The screen found this shift easy (hand-written motor-level and body-rate controllers, 20 of 20 on both airframes), so it is a panel with one rule: if the motor-level policy passes on the Y6, the paper says that airframe change at equal rotor count does not discriminate interfaces in this simulator.

## A5. Metric, splits, procedure

**Metric: position-hold success.** An episode succeeds if it runs 10 s with no ground contact, stays in the flight dome, and its mean distance to the start is below 0.5 m over the last 2 s. Yaw is unconstrained. Higher is better. One evaluator scores learned policies and hand-written controllers alike.

**Splits.** Seeds are split into train, dev, screen (the 20 seeds the screen used; never evaluation) and evaluation. Train: flat hexarotor, half the episodes with rotor loss. Held-out cells: S_fault (flat hexarotor, rotor loss, evaluation seeds; in-distribution by design: it measures learnability), S_nofault (no loss), S_frame (Y6, no loss; the airframe panel). Every reported number is from evaluation seeds.

**Baselines.** The hand-written controllers from the screen, run on every held-out cell with the same evaluation seeds. Current values are the screen's (20 of 20, 0 of 20; screen seeds), to be replaced.

**Pilot and budget B.** Before the main run, M-0.8 and R-stock are trained with 3 seeds each at 5e6 steps (one repeat at 1e7 allowed). Pass: no-loss success at least 0.90 in all six runs and post-loss success at least 0.80 in the three M-0.8 runs, on dev seeds. B is the budget that passed. The pilot also gives the between-seed standard deviation; the seed count n per cell is the smallest for which, at the upper 80% confidence bound of that deviation, the 95% interval of a cell's mean has half-width 0.15 or less (minimum 5). If n does not fit the cost cap, the plan stops for a decision before the main run.

**Tuning.** Each interface family (motor, body rate, residual) gets the same search: 8 PPO settings, 2 seeds, dev seeds only.

**Three simulator facts.** (1) Each episode starts with the vehicle falling at about 0.9 m/s; this is the same for every cell, and open-loop references are invalid. (2) The environment does not clip actions, so the harness clips every policy output to the cell's bound, which is part of the cell's hash. (3) The stock reward penalises yaw rate (about -2.5 per step at 15 rad/s), which fights the only feasible solution; the study sets that weight to zero for every cell, and M-0.8 is repeated with the stock reward as a reported sensitivity row.

**Frozen before the run.** One dated commit holds the split file, the cell grid with labels, the test's code, the hand-written controllers, B, n, the tuned settings and the registered tests. B, the bars and the 0.5 m radius may change only from analytic or hand-written-controller results, never after a training run has shown a cell's post-loss number; any change re-dates the commit.

**Cost.** Expected 200 CPU-core-hours, cap 500; $0 external spend; no GPU; cap 7 days wall-clock on one 16-core workstation. Basis: about 115 runs of B = 5e6 steps at an assumed 1,300 steps/s per core; the cap covers B = 1e7.

## A6. Registered tests

A cell's **outcome** is *learned* if the lower bound of the 95% bootstrap interval of mean success over seeds is at least 0.60, *not learned* if the upper bound is at most 0.20, otherwise *unclear* (counted as a mismatch). The bars sit inside the screen's 1.00 and 0.00 rows and are a judgment.

**Kill test.** "On the rotor-loss hover task, held-out cell S_fault, N = 100 episodes per seed, over the 10 registered cells, compare the reachability test against the better of the interface-only and allocation-only predictors on the number of cells whose learned outcome matches the predicted label, with n reps per cell at B steps per run, to measure the noise band (the 95% interval that defines each cell's outcome). If the reachability test does not beat the better simple predictor by more than 1 cell beyond that band, with at least 8 of 10 cells matched and both members of at least one opposite-label pair matched, we stop the 'reachability predicts learnability' thread and record the null result in the project's findings file, hypotheses table. A miss is not rerun at a larger budget. Written 2026-12-11, before the first training run. Cost cap: $0 external spend, 500 CPU-core-hours, 7 days wall-clock."

Eight of ten has probability 5.5% under a coin-flip predictor. Mismatches are reported by direction: *infeasible but learned* (the model omits a dynamic solution) and *feasible but not learned* (a search failure).

**Replication** (run only if the kill test passes): six cells on a flat octorotor, labels committed first; pass is 5 of 6. On a miss the claim and the title say "hexarotor". PPO is the only algorithm; the claim says so.

## A7. Related work

| Work | Does | Lacks here |
|---|---|---|
| Action-space studies (Peng and van de Panne 2017; Martín-Martín et al. 2019; Aljalbout et al. 2024; Kaufmann et al. 2022)† | Compare interfaces by trained performance | No prediction before training; no actuator loss |
| Controllability after rotor loss (Du et al. 2015; Mueller and D'Andrea 2014; Michieletto et al. 2018)† | When hover survives; spinning hover | Say nothing about a learned policy behind a rate loop and bounds |
| Control allocation survey (Johansen and Fossen 2013)† | Re-solving the allocation after a fault is classical | So R-aware passing reproduces a known result; the new part is the prediction across cells |
| Learned fault tolerance (arXiv 2109.10488: motor-level RL on a quadrotor, yaw not regained; arXiv 2503.02649)† | One airframe, one interface | No interface comparison |
| History-based adaptation (Kumar et al. 2021; arXiv 2505.08223)† | Infer the change from history | A different intervention; our information panel |
| Multirotor generalists (arXiv 2509.11481; 2606.10857; 2602.15533)† | One policy over airframes, real flights | One interface each; no rotor loss |

## A8. Limits

1. Simulation only: no rotor interaction, no sensor noise, no comparison with flight data; one shared rotor model.
2. The test is steady-state. It is a necessary condition at best; the two mismatch directions are the measurement of where it stops.
3. "Infeasible cells fail by construction": only if the steady-state model is complete, which is what the test checks; the feasible side is not by construction.
4. One task, one algorithm, one fault type; partial loss enters only through R-partial.
5. Ten cells is a small sample; the agreement figure is stated with its count, not as a rate.

---

# PART B. For the owner

**What changed from v2, and why.** The screen ran (commit `26e1b79`; report and per-episode data in `/private/tmp/claude-501/s/325235656535/scratchpad/screen/`). It contradicts v2's claim that adaptation must live at or below the broken layer: the fault-blind mixer can make a spinning hover; the rate loop's gain and the ±π bound stop it. It also shows the airframe half is benign, so v2's contrast C would likely have stopped the thread for the wrong reason. I took your "reachability predicts learnability" direction, with four changes:
- The test is treated as a necessary condition and mismatches are scored by direction; the 50 rad/s row is already a weak "feasible but fails".
- It must beat two simple predictors, one of which is v2's own thesis, so agreement is not trivial.
- Knob values come from the test's thresholds, and two knobs need no new code (motor cap, thrust remaining).
- Airframe transfer leaves the main test: the test asks whether a solution exists, which does not predict zero-shot transfer. It stays as a panel. The octorotor is a gated replication. The velocity and position interfaces, the airframe-count experiment, the SAC repeat and the second spin layout are dropped. The lift-failure rule is moot (margin 1.30).

**This replaces recorded positions.** `PYFLYT_V2_PLAN.md:462` ("the config architecture is the thesis") and the venues at `PYFLYT_V2_PLAN.md:12` and `:479` (RA-L, IROS 2027). Both are your decisions.

**Decisions needed from you.**
1. Thesis: "reachability predicts learnability" in place of the config architecture.
2. Scope given up: the 22-environment showcase, PettingZoo, all non-multirotor vehicles; 11 environments stay unverified.
3. PPO library, and whether the harness lives in the repo.
4. Reward: I recommend a yaw-rate weight field on the fault task's config, set to 0 for this study and hashed; the default keeps today's behaviour.
5. Bars: learned 0.60, not learned 0.20, pilot 0.90 and 0.80, radius 0.5 m.
6. Airframe axis: panel only (my recommendation), or build a harder pair.

**Next milestone (one).** Commit the reachability test as a script, the cell grid with labels and knob values, the split file (screen seeds 0-19 excluded from evaluation) and the screen's controllers. **Checkable output:** `labels.json`, which reproduces the screen's margins (1.30; 0.92-0.95; 2.04) and holds at least three cells per label and two opposite-label pairs. If it cannot, the grid returns to you. Cap: $0 external spend, 2 core-hours, 2 days. Reads no evaluation seed. The pilot follows.

**Exists and to build.**

| Item | State | Effort |
|---|---|---|
| Fault task, motor and body-rate modes, fault flags, thrust remaining (`PyFlyt/gymnasium_envs/quadx_envs/multirotor_rotor_fault_env.py`, `PyFlyt/env_base/utils/rotor_fault_sampler.py`) | Exists | 0 |
| Rate-loop gains and integral as data (`PyFlyt/core/vehicles/presets.py:76`, `controllers/pid.py`) | Exists | 0 |
| Screen analysis and controllers (`screen/part1*.py`, `sim.py`) | In scratch; lost at reboot; commit with the harness | 1 day |
| Reachability script, grid, split file | To build | 2 days |
| Harness, evaluator, action clipping, tuning | To build | 5 days |
| Fault-aware allocation (`MixerConfig` member, `PyFlyt/core/vehicles/multirotor.py`); residual interface; reward weight field | To build | 4 days |
| Pilot, main run, panels, replication; writing | To do | 2 weeks; 2 weeks |

**Venue.** RLC 2027 main track (date not announced; 2026 was 5 March): a registered prediction test fits it. Fallback on a miss: a workshop or benchmarks-track paper on the mismatch record. ICLR 2027 has passed.

**Alternatives considered.**
- v2's interface x fault information x allocation factorial: the screen removed its premise.
- Cross-embodiment benchmark: the screen shows the hexarotor-to-Y6 shift is easy.
- Typed-shift protocol or reproducibility paper: instrument only; no claim.
