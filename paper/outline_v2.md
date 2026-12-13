# Outline v2: where must adaptation live in a learned flight controller?

Written 2026-12-11. No training run exists; every claim below is a hypothesis. Part A is for a conference reviewer. Part B is for the project owner. † marks a literature fact taken from an abstract or a search summary, not a full read.

---

# PART A. The paper

## A1. Hypothesis

**Working title.** Where Must Adaptation Live? Control Interface, Fault Information and Allocation in Learned Multirotor Flight.

**We ask whether** a learned flight controller can adapt to a structural change only at or below the layer whose assumption the change breaks. Two predictions follow. A change of airframe breaks no assumption above the allocation, so a policy that commands body rates should transfer to an unseen airframe with no retraining, and a policy that commands motors should not. A rotor loss breaks the allocation itself, so a body-rate policy above an allocation that does not know of the loss should fail to hold position even when trained on the loss, and should succeed when either the allocation or a motor-level policy is told.

## A2. Terms, defined once

**Allocation.** A fixed matrix, computed from rotor positions and spin directions, that turns a commanded roll, pitch, yaw and thrust into one command per rotor. A *fault-blind* allocation always uses the nominal airframe. A *fault-aware* allocation is solved again without a rotor that is flagged as lost.

| Interface | The policy outputs | Simulator mode |
|---|---|---|
| Motor | One command per rotor; no allocation is used | -1 |
| Body rate | Three body rates and a collective thrust; a rate loop and the allocation follow | 0 |
| Velocity | Ground-frame velocity and yaw rate | 6 |
| Position | Position and yaw | 7 |
| Residual | Body-rate outputs plus one correction per rotor, added after the allocation | to build |

| Airframe | Description |
|---|---|
| Flat hexarotor (`HEX_X`) | 6 rotors in a ring, spins alternate (PNPNPN) |
| Y6 (`Y6`) | 3 arms, each a counter-rotating coaxial pair; 6 rotors |
| Flat octorotor (`OCT_X`) | 8 rotors in a ring, spins alternate |
| Coaxial X8 (`COAX_X8`) | 4 arms, each a coaxial pair; 8 rotors |
| PPNNPN hexarotor | The flat hexarotor with another spin order; to build |
| Dev hexarotor | The flat hexarotor ring turned by 30 degrees; to build |

All airframes share one rotor model.

| Shift | Meaning |
|---|---|
| Airframe shift | Evaluate on an airframe never seen in training, same rotor count |
| Rotor loss | One rotor's thrust goes to zero at a random time between 1 s and 3 s. Severity is the thrust that remains: 1 is healthy, 0 is lost |
| Allocation mismatch | Each rotor's true thrust coefficient is scaled by a random factor that the allocation does not know |

## A3. Problem

**The failure, as checkable behaviour.** On a flat hexarotor hover task with one rotor lost: the stock controller at the *position* interface crashed in 20 of 20 episodes; a hand-written *motor*-level controller that reads the fault flags had no failure in 20 of 20, but held within 0.5 m in only 12 of 20; the same controller without the flags failed 20 of 20. These numbers show that fault *information* matters at the motor level. They do not separate interface from information, the position-interface number predates a controller change, and the hand-written controller's code was not kept. No published result we found crosses interface with structural shift: Kaufmann et al. (2022)† compare interfaces on one quadrotor; the multirotor generalists (arXiv 2509.11481†, 2606.10857†) each fix one interface and do not test rotor loss.

**Who pays.** Anyone who must choose an interface for a controller that will meet more than one airframe or a fault. The cost of a wrong choice is not sized: we found no number for it.

**What theory says before any run.** For a flat PNPNPN hexarotor, one rotor loss removes static hover; position can still be held if yaw is given up, provided each remaining rotor has enough lift (Du, Quan, Yang and Cai 2015†; Mueller and D'Andrea 2014†; Michieletto, Ryll and Franchi 2018†). So the correct solution after rotor loss is a spinning hover, and the metric must not penalise yaw. Predictions per arm:

| Arm | Prediction |
|---|---|
| Motor, flags observed | Ceiling is a spinning hover. Reachable in principle; the hand-written reference reached 12 of 20 |
| Motor, no flags | Must infer the loss from the state. Open |
| Body rate, fault-blind allocation | The allocation keeps commanding the dead rotor. Theory does not say whether a policy can steer the rate loop into a spinning hover. **This is the empirical question** |
| Body rate, fault-aware allocation | Static hover is still infeasible; a commanded yaw rate may make the remaining demand feasible. Open, leaning feasible |

We keep PNPNPN as the primary frame because it is the common layout and it pairs with Y6 at equal rotor count. A PPNNPN hexarotor stays controllable for some single failures†, so it is a second registered condition, not a replacement: there the fault-aware allocation should hold a static hover, and the fault-blind arm remains the question.

## A4. Metric, splits, tuning

**Primary metric: position-hold success.** An episode is a success if it runs the full 10 s with no ground contact, stays inside the 3 m flight dome, and has a mean distance to the start point below 0.5 m over the last 2 s. Yaw and yaw rate are unconstrained; no attitude bound is added. Higher is better. The evaluator (to build) reads the environment's failure flags and position. Secondary: the no-failure rate (first two conditions only). Caveat: the task reward penalises tilt and yaw rate, the same for every arm.

**Splits** (hover, 40 Hz, 10 s). Train: flat hexarotor, half the episodes with rotor loss, half without. Each held-out cell differs from a Train cell in one named factor.

| Cell | Airframe | Rotor loss | Differs from Train in | Role |
|---|---|---|---|---|
| S_fault | Flat hexarotor | yes | seeds only | Learnability under fault; in-distribution by design |
| S_nofault | Flat hexarotor | no | seeds only | Reference |
| S_frame | Y6 | no | airframe | Zero-shot airframe shift |
| S_frame+fault | Y6 | yes | airframe | Reported, not in the test |

**Dev and tuning.** Dev is the dev hexarotor (airframe shift) and the flat hexarotor with rotor loss on dev seeds, so dev can measure both things that are tuned for. Each arm gets the same search: 8 PPO settings, one seed. The chosen setting per arm is frozen by configuration hash before the first held-out read.

**Statistics.** 10 training seeds per arm, 100 evaluation episodes per seed and cell, evaluation seeds disjoint from training seeds; interquartile mean and 95% stratified bootstrap intervals over seeds (Agarwal et al. 2021).

## A5. Experiments

| | Question | Arms | Baseline |
|---|---|---|---|
| **E0, the factorial** | Where must adaptation to rotor loss live, and what does it cost in airframe transfer? | Body rate x {fault-blind, fault-aware allocation}, flags observed; body rate, fault-blind, no flags; motor x {flags, no flags} | Hand-written controllers, re-measured through the same evaluator (first milestone) |
| **E1, the ladder and replication** | Does any interface above a fault-blind allocation pass both cells? Does E0 hold on other frames? | Velocity, position and residual interfaces on the hexarotor pair; the E0 arms on flat octorotor -> coaxial X8; three E0 arms on the PPNNPN hexarotor | E0 body-rate arm |
| **E2, dose** | Where does each arm break? | E0 and E1 policies, evaluation only: rotor-loss severity {1, 0.75, 0.5, 0.25, 0}; allocation mismatch {0, 10, 20, 40}% | The same policy with no shift |
| **E3, data against interface** | How many training airframes does a motor-level policy need to match the body-rate policy on Y6? | Motor level trained on 1, 4, 16, 64 generated 6-rotor frames, with and without the allocation matrix as an input (the conditioning of arXiv 2606.10857†) | E0 body-rate arm, one airframe |

E3 frame list: generated once, frozen and hashed before training. A frame is excluded if it has a coaxial rotor pair or three-arm symmetry; the distance from Y6 to its nearest training frame, in allocation-matrix space, is reported. E3 is a measurement; a null is reportable.

**Cost.** Expected 400 CPU-core-hours, cap 800; $0 external spend; no GPU; cap 7 days wall-clock on one 16-core workstation. This assumes 1,300 agent steps/s per core (half the 2,400 to 2,970 measured with random actions); the pilot measures the true rate. E0 alone: expected 53 core-hours.

**Figures.** Fig. 1: the control stack and where each shift acts. Fig. 2 (main): arms x cells, success with intervals (E0, E1). Fig. 3: success against severity and mismatch (E2). Fig. 4: Y6 success against training airframes (E3). Table 1: related work. Table 2: splits with hashes.

## A6. Registered tests

Definitions. *Rate* is the body-rate arm with a fault-blind allocation and flags observed; *motor* is the motor arm with flags observed: they see the same information and differ only in interface. C = min( success(rate) - success(motor) on S_frame , success(motor) - success(rate) on S_fault ). B is the per-run training budget at which the pilot passed.

**Main kill test.** "On the rotor-fault hover task, held-out cells S_frame and S_fault, N = 100 episodes per seed per cell, compare the rate arm against the motor arm on the contrast C of position-hold success, with 10 reps per arm at B steps per run, to measure the noise band (the 95% bootstrap interval of C over training seeds). If the rate arm does not beat the motor arm by more than 0.20 beyond that band, that is, if the lower bound of the interval of C is not above 0.20, we stop the 'adaptation must live below the broken layer' thread and record the null result in the project's findings file, hypotheses table. A miss is not rerun at a larger budget. Written 2026-12-11, before the first run. Cost cap: $0 external spend, 100 CPU-core-hours, 2 days wall-clock."

The 0.20 is a judgment: four standard errors of one seed's 100-episode estimate at worst case, and the smallest gap we would call a practical difference.

**Rule on the fault-aware allocation.** If the body-rate arm above a fault-aware allocation passes the bar on both S_frame and S_fault, the paper states that adaptation to rotor loss can live in the allocation, and the claim is limited to "no interface above a fault-blind allocation passes both". If it fails S_fault and the motor arm passes, the paper states that the adaptation had to live in the policy.

**Rule on "no interface passes both"** (E1). An arm passes a cell if the lower bound of its interval is at or above `<open: bar, to be set before E0; 0.80 proposed>`. If any arm above a fault-blind allocation passes both cells, the phrase leaves the title, abstract and claims.

**Replication rule.** The main test is repeated on flat octorotor -> coaxial X8. An octorotor has spare rotors, so theory predicts a smaller fault effect. If C misses there, the claim is stated for the hexarotor pair only and the title says "hexarotor".

**Timestamp.** The split file, the frozen settings and this section are committed, dated, before the first training run; the paper cites the commit.

## A7. Related work

| Work | Does | Lacks for this question |
|---|---|---|
| Earlier version of this simulator (arXiv 2023) | Quadrotor, fixed-wing and rocket tasks | No claim; no faults, airframe pools or fixed splits |
| Kaufmann et al. 2022† | Three interfaces, one quadrotor, sim-to-real | No airframe shift, no faults |
| arXiv 2509.11481† | One motor-level policy on 10 real quadrotors | One interface; quadrotors; no rotor loss |
| arXiv 2606.10857† | Allocation-matrix-conditioned policy, real hexarotors | Fixed rotor count; no faults; one interface |
| Du et al. 2015; Mueller and D'Andrea 2014; Michieletto et al. 2018† | Controllability after rotor loss; spinning hover | Model-based; say nothing on what a learned policy can reach through a rate loop |
| Legged cross-embodiment (URMA†); shift suites (CARL, Robust-Gymnasium†); learned fault tolerance on one quadrotor (arXiv 2503.02649†) | Many bodies; parametric shifts; rotor loss | Interface fixed; no structural shift crossed with interface |
| GPU multirotor simulators (Aerial Gym, OmniDrones, DiffAero, Crazyflow)† | 1e6 or more physics steps/s | Stronger on speed by 2 to 3 orders; no cross of interface and fault |

## A8. Limits and objections

1. **Simulation only; the allocation is exact here.** No downwash, no sensor noise, no comparison with flight data. The airframe-transfer half may be an artefact of an exact allocation, so E2's allocation mismatch is a headline panel, not an appendix. Claims are about learning in simulation.
2. **"Theory already answers it."** Theory bounds the motor arm and removes static hover. It does not say what a policy can reach through a fault-blind rate loop. The predictions are written above, before the run.
3. **"The fault cell is in-distribution."** Yes, by design: it measures whether the task is learnable at that interface. The airframe cell is the zero-shot one.
4. **One algorithm, one rotor model, hover only.** One E0 cell is repeated with SAC. The shared rotor model and the single task are stated limits.
5. **The lift condition.** Spinning hover needs enough lift per rotor, and the motor command is capped at 0.8. If the flat hexarotor does not meet it, the motor arm cannot pass; the first milestone checks this.
6. **Slow simulator.** GPU simulators are 2 to 3 orders faster. The study fits the cost above, so speed does not bound it; no speed claim is made.

---

# PART B. For the owner

**What changed from v1, and why.**
- The claim moved from a binary crossover ("no interface survives both") to a three-factor question: interface x fault information x allocation awareness. Reason: a fault-aware allocation under a rate policy is a fair arm that v1 lacked; with it, the paper says *where* adaptation lives (policy, allocation, or nowhere), and every outcome is a result.
- The seed evidence is restated exactly: the 0/20 was at position mode, not rate mode (`tests/test_components_rotor_faults.py:359-366`, `docs_source/environments/multirotor_rotor_fault.md:152`), it may be stale after `72a46ed`, and the fault-aware controller's code is not in the repo (`multirotor_rotor_fault.md:167`; `PYFLYT_V2_FINDINGS.md:134`).
- Controllability theory is cited and each arm has a prediction; the metric is now position hold and does not penalise yaw.
- Train is a 50/50 mix of fault and no-fault episodes (two configs across workers; no new code), so each held-out cell differs in one factor. Per-arm tuning on a dev set that can measure both shifts.
- E4 (waypoints) and E5 (cross-platform replay) are deleted: E4 could not test the claim; no decision depended on E5.
- Title, abstract and thesis are hypotheses.

**This replaces two recorded positions.** `PYFLYT_V2_PLAN.md:462` says the config architecture is the thesis; here it is the instrument. The plan records RA-L and IROS 2027 as venues (`PYFLYT_V2_PLAN.md:12`, `:479`); this pitch proposes RLC 2027. E3 is item 1 of the plan's scope-cut order (`:465`) and stays cuttable. Both are your decisions.

**Decisions needed from you.**
1. Thesis: accept "where must adaptation live" in place of "the config architecture".
2. Scope given up: the 22-environment showcase, PettingZoo, non-multirotor vehicles in the main text; 11 environments stay unverified.
3. PPO library, and whether the harness lives in the repo or beside it.
4. Survival bar for "passes a cell" (0.80 proposed).
5. Reward: keep the yaw-rate and tilt penalties (they work against a spinning hover) or add a weight field.
6. Mass/payload as a config field: not needed for this paper; drop unless you want the shift.
7. Second simulator for one cell of Fig. 2: decide after E0.

**First milestone: scripted ceiling probe.** No harness, no training. On the flat hexarotor with rotor loss, 20 seeded episodes each: (a) body-rate interface with a scripted fault-aware rate-setpoint controller; (b) the fault-aware motor-level controller, written again and committed; reference rows: stock cascade at position mode, and body-rate mode with zero rates and hover thrust. It also checks the lift condition. **Output:** one JSON file with position-hold success and no-failure rate per row, the commit and the config hashes. **Rule:** if (a) reaches 0.80 or more, the thread returns to you before any training. Cap: $0 external spend, 1 core-hour, 60 minutes wall-clock.

**Milestone 2: harness and pilot.** Rate and motor arms, 3 seeds each, 5e6 steps (one repeat at 1e7 allowed; the passing budget becomes B). Pass: full-episode no-fault success of 0.90 or more for all six runs, and post-fault success of 0.80 or more for the three motor runs. The rate arm's post-fault success is reported with no threshold. All numbers are labelled "progress note, 3 seeds". The scripted 12/20 warns that the motor bar may fail; then the bar or the 0.5 m radius is revisited with you before E0, not after. Cap: $0 external spend, 20 core-hours, 4 hours compute, 4 days build.

**Exists and to build.**

| Item | State | Effort |
|---|---|---|
| Rotor-fault task at motor and body-rate modes; hexarotor + Y6 pool; fault flags switch (`PyFlyt/gymnasium_envs/quadx_envs/multirotor_rotor_fault_env.py`) | Exists; probed 2026-12-11 | 0 |
| Airframes (`PyFlyt/core/vehicles/presets.py`, `tools/generate_multirotor_frames.py`); allocation (`GeometryMixerConfig`, `PyFlyt/core/vehicles/multirotor.py:133`) | Exists | 0 |
| Scripted controllers and probe script | To build | 1 day |
| Fault-aware allocation as a `MixerConfig` member (the mixer does not see faults today) | To build | 2 days |
| Harness, evaluator, split file, tuning | To build | 5 days |
| PPNNPN and dev hexarotor presets; velocity and position modes on the fault task; residual interface | To build | 4 days |
| E3 frame generator, exclusion rule, allocation-matrix input | To build | 1 week |
| Runs E0-E3; writing | To do | 2.5 weeks; 2 weeks |

**Venue.** RLC 2027 main track: it rewards a registered empirical question, and it has an award for environments and evaluation†. Its date is not announced (2026: 5 March); E0-E2 fit, E3 is at risk. Fallback if the main test fails: a benchmarks track (NeurIPS 2027) with the typed-shift protocol. ICLR 2027 has passed.

**Alternatives considered.**
- Cross-embodiment flight benchmark: the allocation does the transfer work, and two groups already have real flights.
- Typed-shift robustness protocol with hashed splits: kept as the instrument and as the fallback paper.
- Configuration-as-data reproducibility result, or a position paper: no evidence in hand that would carry a main-track paper.
