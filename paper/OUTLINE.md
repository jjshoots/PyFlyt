# Does Reachability Predict Learnability? A Registered Test Behind a Flight-Control Interface

**Summary.** A proposed plan for a paper, to be fixed before any training. A policy that flies a multirotor through a control interface can only cause the motor commands the interface lets through. For one interface setting, a steady-state calculation, which takes seconds, gives a **margin** (how much thrust the policy can still cause after a rotor loss, relative to weight) and from it a **reachability label** (feasible or infeasible). We ask whether the reachability label predicts whether reinforcement learning (RL) learns to hold position after the loss. Done: the labels for nine settings on a hexarotor, a stability check, and a screen with hand-written controllers. Not done: any training. The registered test: the reachability label must match what RL learns in at least 7 of 9 settings, and in at least 2 more than each of two simpler rivals: *interface-only* (policies that command motors learn; policies that command body rates do not) and *allocation-only* (defined in section 3). A dagger (†) marks a literature fact not yet checked against the full paper.

**Who would use it.** RL researchers who must choose a control interface, loop gains and bounds for a fault-tolerant multirotor policy before spending training compute. The cost of a wrong choice is not sized. A pass would give a check, before training, of whether an action interface leaves a solution reachable; the construction applies wherever a policy acts through a fixed inner loop with bounded setpoints.

## 1. The observation that motivates the question

Task: a hexarotor (six rotors in a ring, spins alternating) hovers at a point in an open-source multirotor simulator (released). One rotor loses all thrust between 1 s and 3 s into a 10 s episode. A screen with hand-written controllers, 20 episodes each:

| Controller | Controller output | Told which rotor failed | Held position |
|---|---|---|---|
| The simulator's default position controller | position | no | 0 of 20 |
| Hand-written; accounts for the vehicle's spin | one command per rotor | yes | 20 of 20 |
| The same | one command per rotor | no | 0 of 20 |
| Hand-written, about ten minutes of tuning | body-rate setpoints within ±π rad/s | yes | 0 of 20 |
| The same | body-rate setpoints up to 50 rad/s | yes | 0 of 20; a linear controller later held this setting, so the row shows a weak controller |

The easy reading is "learn at the motors". The calculation disagrees: the part of the stack that maps torque demands to rotors could still hold the vehicle up, but the feedback loop above it cannot with default settings, because its yaw channel opposes the spin the solution needs. One change, a wider setpoint bound, makes it possible.

## 2. Terms

- **Interface**: what the policy outputs. *Motor*: one command per rotor, a fraction of the full command, capped (default 0.8; thrust goes as the square). *Body rate*: three body-rate setpoints inside a **bound** (default ±π rad/s) and a thrust. A **rate loop**, proportional-integral with a very small default integral gain, turns the rate error into torque demands. The **allocation**, a fixed matrix computed from the healthy airframe, turns the demands into rotor commands.
- **Cell**: one interface with one setting of cap, bound, gains and fault severity; one hashed configuration file. None of the nine needs new simulator code.
- **Fault flags**: one 0/1 value per rotor, 1 once its fault has begun. Every cell observes them, with one time step of state.
- **Relaxed hover**: hover while free to spin about the thrust axis (Mueller and D'Andrea 2016†).
- **Margin**: for a cell and a lost rotor, the largest steady total thrust, divided by weight, that the policy can cause with zero net roll and pitch torque and yaw torque balanced by drag at the resulting spin; the worst value over the six rotors. An attainable-set quantity (Durham 1993†), close to the control-authority index (Du et al. 2015†).
- **Reachability label**: *feasible* (F) if the margin is at least 1.15, a 15% reserve chosen by judgment; *infeasible* (I) if below 1.0.
- **Conditions**: *S_fault*, the hexarotor with the cell's rotor loss in every episode; *S_nofault*, no loss.
- **Hold radius**: 0.5 m.

## 3. The question, the calculation, the rivals

**We ask whether** the reachability label predicts, cell by cell, whether PPO learns to hold position, including across single changes that flip the label.

**Motor cell, worked (cap 0.8, rotor 0 lost).** Roll and pitch balance force the opposite rotor off. Four rotors remain at 0.8: 4 x 0.5 N x 0.8² = 1.28 N against a weight of 0.981 N. Margin 1.305. In general the motor margin is 2.039 x cap².

**Body-rate cell, worked (defaults).** At a steady spin r the loop's torque demands are 0.04 x setpoint for roll and pitch (at most 0.126, since setpoints stay within ±π) and 0.08 x (yaw setpoint - r) for yaw. The allocation maps the demands and the thrust command (at most 0.8) to rotor commands, the dead rotor gives nothing, and yaw torque must equal the drag at r. Maximising thrust under these constraints gives 0.27: once the spin exceeds π the yaw demand opposes it. With the bound at 9.6 rad/s it gives 1.32. The code, with a test that recomputes every margin, is released with the paper.

**Known and new.** The motor half is the relaxed-hover computation. Leaving yaw uncontrolled is a published hexarotor fix (Du, Quan and Cai 2015†); here it is not enough alone, and is enough with a 5.1 rad/s bound. New: carrying the relaxed-hover condition through the loop gains and the setpoint bound, and testing the label against what RL learns.

**Rivals.** *Interface-only*, as above. *Allocation-only*: feasible if the allocation with a free input could hold the vehicle up (margin 1.71 for every body-rate cell; the motor margin for motor cells).

## 4. The grid

| Cell | One change from | Margin | Reachability | Interface-only | Allocation-only | Holdable; headroom |
|---|---|---|---|---|---|---|
| M-0.8: motor, cap 0.8 | - | 1.31 | F | F | F | yes; 12% |
| M-0.65: cap 0.65 | M-0.8 | 0.86 | I | **F** | I | - |
| R-stock: body rate, defaults | - | 0.27 | I | I | **F** | - |
| R-bound: bound 9.6 rad/s | R-stock | 1.32 | F | **I** | F | yes; 16% |
| R-bound-5: bound 5.1 rad/s | R-stock | 0.71 | I | I | **F** | - |
| R-gain: best roll, pitch and yaw rate gain up to x100 | R-stock | 0.75 at most | I | I | **F** | - |
| R-noyaw: yaw gains zero | R-stock | 0.52 | I | I | **F** | - |
| R-noyaw+B: also bound 5.1 rad/s | R-noyaw | 1.36 | F | **I** | F | yes; 7% |
| R-partial: the failed rotor keeps 0.32 of its thrust | R-stock | 1.32 | F | **I** | F | yes; 7% |

Bold marks a disagreement with the reachability label. Each rival disagrees on four cells.

**Holdable**: at a hover with thrust equal to weight, the linearised vehicle is stabilisable through the cell's own interface, with the loop gains and allocation in the input map (an extension of the 2016 analysis), and a linear controller held it for 10 s in simulation in all 42 runs. **Headroom**: the distance from the hover's setpoints or commands to the nearest bound, as a fraction of the range. For the motor cell, the point that maximises the margin does not spin and is not stabilisable; its holdable hover spins slowly, as expected from the 2016 analysis.

**A third label.** The *strict stability-augmented label* is feasible only if the margin is at least 1.15 and the headroom at least 10%. It differs from the reachability label on R-noyaw+B and R-partial.

**Assumptions.** (1) The loop's integral term stays near zero. Only R-noyaw is sensitive: the integral would need about 3.4e4 s to lift its margin to 1.0; an episode lasts 10 s. (2) Yaw is damped by one drag coefficient; spin rates scale with it. (3) The simulator does not clip outputs to the bound, so the training harness does.

## 5. Metric and procedure

**Metric: position-hold success.** An episode succeeds if it lasts 10 s with no ground contact, stays within 3 m of the origin, and its mean distance to the start over the last 2 s is below the hold radius. Yaw is free. Higher is better. One evaluator scores policies and hand-written controllers.

**Outcome of a cell.** From the Student-t 95% interval of success on S_fault, whose unit is the training seed (each of the n runs is scored on the same evaluation episodes): *learned* if the lower end is at least 0.60, *not learned* if the upper end is at most 0.20, otherwise *unclear*. These are **the bars**, a judgment.

**Training.** PPO only. Half the training episodes have a rotor loss. The reward's yaw-rate penalty is zero in every cell, because it fights the spinning solution.

**Seeds.** Four disjoint sets: train, dev, screen (used by all hand-written runs so far; never evaluation) and evaluation. Anything that could move the bars, the hold radius or the budget comes from screen or dev seeds only. Evaluation seeds are read once, after the freeze, by the trained policies and the hand-written controllers of section 1 (the baselines; current values are the screen's): 100 episodes per seed.

**Pilot, on two held-out cells.** No scored cell's S_fault outcome is read before the stage-2 freeze. The budget B and the seed count n come from two cells outside the nine, labelled at stage 1: *M-0.9* (motor, cap 0.9; margin 2.039 x 0.81 = 1.65) and *R-bound-12* (body rate, bound 12 rad/s; margin 1.52, holdable, headroom 17%). Tuning comes first: each family gets 8 PPO settings x 2 seeds on its held-out cell, chosen on S_nofault success, dev seeds. Then 4 seeds per held-out cell at 5e6 steps, with one repeat at 1e7. **B** is the budget (5e6, or the one repeat at 1e7) at which both held-out cells reach 0.90 on S_nofault and 0.80 on S_fault, on dev seeds. The registered pilot stop is in section 6. Pilot cost cap, tuning included: $0 external spend, 60 CPU-core-hours, 2 days wall-clock. The pilot can still separate the reachability label from interface-only: R-bound-12 is a body-rate cell labelled feasible.

**Seed count.** n is the smallest for which the interval's half-width is 0.15 or less at a standard deviation equal to the larger of 0.30 and the larger held-out between-seed standard deviation at its upper 80% bound; minimum 5, capped where the cost cap binds. The floor of 0.30 exists because the scored feasible cells sit nearer the edge than the held-out ones, so their seeds may split; at the floor n = 18. A cell whose seeds split can still be unclear at n = 18, so each unclear cell is listed with its per-seed successes. The half-width reached is stated at stage 2.

**Freeze.** Two dated commits. Stage 1, before the pilot: seed file, grid with every label, held-out cells, code, hand-written controllers, bars, hold radius, section 6. Stage 2, after the pilot: B, n and the tuned settings.

**Cost.** Expected about 238 CPU-core-hours (tuning 34, pilot 26, main run 9 cells x 18 seeds at 5e6 steps 173, evaluation 5), cap 350; $0 external spend; no GPU; cap 7 days of compute wall-clock on one workstation. If the pilot needs 1e7 steps, the main run alone would be about 346, so the plan returns to the project owner for the cap before the main run.

## 6. Registered tests

**Pass rule.** The reachability label matches the learned outcome in at least 7 of the 9 cells, and in at least 2 more cells than each rival. An unclear cell is a mismatch for every label. Only the stage-1 labels count; labels under any other reading are post-hoc and cannot change the verdict.

The grid's construction alone cannot pass it: if either rival is right everywhere, the reachability label scores 5.

**Chance level.** A predictor drawn uniformly from the 126 labellings with four feasible cells, held to the same rule and rivals, passes with probability at most 21 of 126 (16.7%), by enumeration. One in six is weak. At 8 of 9 it is 6 of 126 (4.8%), and one mismatch kills the claim; the project owner chooses between 7 and 8, and the chosen number is written into the pass rule at the stage-1 commit.

**Kill test.** "On the rotor-loss hover task, condition S_fault, N = 100 episodes per seed, over the 9 registered cells, compare the reachability label against each of the interface-only and allocation-only labels on the number of cells whose learned outcome matches, with n seeds per cell at B steps per run, to measure the noise band (each cell's Student-t 95% interval, which fixes its outcome). If the reachability label does not meet the pass rule above, we stop the 'reachability predicts learnability' thread and record the null result in `paper/FINDINGS.md`. A miss is not rerun at a larger budget. Written 2026-12-11; dated again at the stage-1 commit, before the first training run. Cost cap: $0 external spend, 350 CPU-core-hours, 7 days wall-clock."

On a miss the paper says: the reachability label does not predict PPO learnability on this grid. Explanations by direction of mismatch are labelled post-hoc.

**Pilot kill test.** "On the rotor-loss hover task, condition S_fault, dev seeds, N = 100 episodes per seed, compare PPO on the held-out feasible body-rate cell R-bound-12 against the *learned* bar on position-hold success, with 4 seeds at 1e7 steps per run, to measure the noise band (the Student-t 95% interval). If the lower end of that interval is below 0.60 (the cell is not learned or unclear), we stop the 'reachability predicts learnability' thread before any scored cell is trained and record the null result, with per-seed successes, in `paper/FINDINGS.md`. Written 2026-12-11, before the first run. Cost cap: $0 external spend, 60 CPU-core-hours, 2 days wall-clock." If the held-out motor cell M-0.9 fails the gate at 1e7, the study also stops and the result is recorded in the same file. A decision by the project owner to run the grid anyway is logged there as an override of this rule, and the pilot miss is reported in the paper whatever the grid shows.

**The strict stability-augmented label is a reported comparison only.** Its match count on the nine cells is reported beside the reachability label's. It has no pass rule. If it matches more cells, that is stated as a post-hoc observation and a hypothesis for later work; it cannot change the verdict.

**Also reported.** The match count over the seven body-rate cells, whose labels depend on the loop or the bound; it is descriptive, has no pass bar and cannot change the verdict.

**Run only after a pass, labels committed first.** A cell with a fault-aware allocation (classical: Johansen and Fossen 2013†) and an octorotor replication; on a miss there, the claim says "hexarotor".

## 7. Related work

| Work | Does | Lacks here |
|---|---|---|
| Action-space studies (Peng and van de Panne 2017; Martín-Martín et al. 2019; Aljalbout et al. 2024; Kaufmann et al. 2022)† | Compare interfaces by trained performance | No prediction before training; no actuator loss |
| Policy information capacity (Furuta et al. 2021)† | A pre-training predictor of learnability, tested against trained RL; model-free, per task | Does not resolve single interface settings; ours is model-based |
| Rotor-loss analysis (Mueller and D'Andrea 2014, 2016; Du et al. 2015; Giribet et al. 2016; Michieletto et al. 2018)† | When hover survives; attainable sets for hexarotors | Nothing on a learned policy behind a loop and a bound |

We found no study that compares action spaces for multirotor fault tolerance; the search was by topic, not systematic.

## 8. Limits

1. Simulation only; no comparison with flight data.
2. Nine cells, one airframe, one fault type, one algorithm: the result is a count.
3. The grid, thresholds and bars were chosen by people who knew the margins; every label is committed first.
4. The rivals are single-factor simplifications: a pass shows that the loop and bound terms add predictive value, not that the label beats an empirical predictor.
5. Holdable means a full-state linear controller holds the hover, not that PPO finds it.

---
---

# Owner annex (not part of the reviewer copy)

**What changed from v4.**
1. **The blocking finding.** v4's pilot read, and could tune on, R-bound and M-0.8, which are scored cells. The pilot now uses two held-out cells (M-0.9, R-bound-12); tuning uses S_nofault success only; no scored cell's S_fault outcome is read before stage 2.
2. **Stability is computed** (`paper/labels2/STABILITY_REPORT.md`, `stability.json`): every feasible hover is stabilisable and was held by a linear controller in 42 of 42 runs. The grid has a "holdable; headroom" column and a strict stability-augmented label, which calls R-noyaw+B and R-partial infeasible.
3. **The 50 rad/s crash is not evidence against the calculation.** At that bound the margin is 1.71, hover points exist from 6.8 to 15.7 rad/s, and a linear controller held 15 rad/s for 10 s. The likely cause is that hand-written controller's design (zero yaw weight, spin drifting to the command floor); this is an inference, no traces were analysed.
4. Corrections: R-bound-5 is registered at 5.1 rad/s, margin 0.708. Only R-noyaw depends on the integrator reading (3.4e4 s to reach 1.0); the earlier "R-partial falls between the thresholds" was a solver miss (a checked point gives at least 1.25). The earlier R-stock margin of 0.92-0.95 is superseded by 0.269.
5. n is sized from both held-out cells, with a standard-deviation floor of 0.30 (n = 18 at the floor). The pilot now has a registered stop in place of an owner choice, and B needs both held-out cells to pass on S_fault. The strict stability-augmented label is a reported comparison only (settled by review; no longer your decision). The default-reward M-0.8 run is dropped (no decision depends on it). The residual interface is out of the reviewer copy.
6. Kept out of the reviewer copy: the older flag-reading motor controller in the docs (12 of 20 held, 20 of 20 no crash, seeds 1000-1019, code lost).

**This replaces recorded positions:** `PYFLYT_V2_PLAN.md:462` ("the config architecture is the thesis") and the venues at `:12` and `:479` (RA-L, IROS 2027). Whether the trade is worth it rests on your judgment.

**Decisions needed from you.**
1. Thesis: "reachability predicts learnability".
2. Scope given up: the 22-environment showcase, PettingZoo, non-multirotor vehicles; 11 environments stay unverified.
3. PPO library, and where the harness lives (in the repo, or in `paper/`).
4. Reward: a yaw-rate weight field on the fault task's Config, default unchanged, 0 for the study.
5. The pass bar: 7 of 9 (chance at most 21/126 = 16.7%; the reachability labels pass on 34 of 512 outcome patterns) or 8 of 9 (6/126 = 4.8%; 10 of 512). I recommend 7. Also the outcome bars 0.60 / 0.20, the pilot gates 0.90 / 0.80 and the 0.5 m radius.
6. Whether the fault-aware allocation and the residual interface are built at all.
7. Docs: the rotor-fault page keeps its "unverified" status and wording under your standing ruling; the study's yaw-weight-0 runs are not that page's verification protocol.

**Next milestone (one): the stage-1 freeze.** It starts after you rule on 1 and 5. One commit with: the seed file (screen seeds 0-19 and the docs' seeds 1000-1019 excluded from evaluation); the labels for the nine cells and the two held-out cells under all three labels plus the strict augmented one; the holdable and headroom column; the calculation and stability code; the hand-written controllers; the bars; the text of section 6, with your ruling on 7 or 8 of 9 written as a number into the pass rule and the chance-level sentence cut to the chosen bar. **Check:** a test recomputes every margin and label from the commit and matches the committed file. It lives in `paper/` (untracked) until you rule on 3. Cap: $0, 2 core-hours, 2 days.

**Exists and to build.**

| Item | State | Effort |
|---|---|---|
| Fault task, both interfaces, flags, thrust remaining, gains as data (`PyFlyt/gymnasium_envs/quadx_envs/multirotor_rotor_fault_env.py`, `PyFlyt/env_base/utils/rotor_fault_sampler.py`, `PyFlyt/core/vehicles/presets.py:76`) | Exists | 0 |
| Calculation, stability check, chance enumeration, screen controllers (`paper/labels/`, `paper/labels2/`, `paper/screen/`) | Exist, untracked | 1 day to clean and freeze |
| Reward weight field | To build | 0.5 day |
| Harness: PPO, evaluator, action clipping, wider-bound and cap cells, 50/50 fault mix (the task faults every episode by default), seed file | To build | 5 days |
| Tuning, pilot, main run | To run | 1.5 weeks |
| Writing | To do | 2 weeks |
| Gated: fault-aware allocation (`MixerConfig` member), residual interface, octorotor labels | Only on a pass | 1 week |

**Compute, itemised.** One run of 5e6 steps is about 1.07 core-hours at an assumed 1,300 steps/s per core; the pilot measures the real rate. Tuning 2 families x 8 x 2 runs: 34. Pilot 2 cells x 4 runs, with the 1e7 repeat: 26 (pilot cap with tuning: 60 core-hours, 2 days). Main 9 cells x n = 18: 173. Evaluation and baselines: 5. Total about 238; cap 350. The cap allows n up to about 29 at 5e6 steps. At B = 1e7 the main run alone would be about 346 at n = 18, so the plan returns to you for the cap before the main run. The gated work is outside the cap.

**Venue.** RLC 2027 main track (date not announced; 2026 was 5 March). On a miss: a short paper on the mismatch record. ICLR 2027 has passed.

**Alternatives considered.** v2's interface x information x allocation factorial (the screen removed its premise); a cross-embodiment benchmark (the hexarotor-to-Y6 shift is easy); a dynamic predictor by trajectory optimisation or controller search (covers transients, but it is another learner, not a seconds-cost check).

**Parked.** The Information panel (motor without flags, with and without a history window) and the Y6 airframe panel.

**Working files:** `paper/` (untracked): `OUTLINE.md` (this file), `outline_v1.md` to `outline_v5.md` (history), `review_v1_tally.md` to `review_v5_tally.md`, `screen/`, `labels/`, `labels2/`.

**Review record.**
- Four full review rounds and one narrow re-check.
- Serious findings that survived, per round: 11 of 24, 8 of 27, 5 of 22, 5 of 14 (one blocking, fixed).
- Narrow re-check: 3 of 4 survived; all are applied here.
- Cold readers matched the intended takeaway in every round (16 of 16).
- This file has not itself been re-reviewed after the last three fixes.
