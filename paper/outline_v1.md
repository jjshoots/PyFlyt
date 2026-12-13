# Paper pitch for the PyFlyt 2.0 release — outline v1

Written 2026-12-11. No training run exists yet. Repo paths are relative to the PyFlyt repository, branch `v2`, release `2.0.0a4`. "FINDINGS" is `PYFLYT_V2_FINDINGS.md`. Literature claims marked † come from abstracts or search summaries, not a full read; check the PDF before citing.

## 1. Thesis

**Claim.** In learned flight control, the point where the policy enters the control stack (motor commands, body rates, velocity, position) decides which shifts it survives: above a geometry-derived mixer a plain policy transfers zero-shot to an unseen airframe but cannot learn to survive a rotor loss, and at the motor level the reverse holds. No interface survives both, and we measure how much training-airframe diversity or embodiment conditioning it takes to close each gap.

**Title.** The Interface Is the Prior: Where a Flight Policy Enters the Control Stack Decides Which Airframe Shifts It Survives.

**Abstract draft (150 words).** Generalist flight policies are trained at one control interface and tested on one kind of shift, so their results cannot be compared. We cross the two. Using a simulator in which the airframe, the fault schedule, the wind and the control interface are typed, hashable configuration data, we train policies at five interfaces and evaluate each on held-out airframes, rotor loss, mixer mismatch and wind, with splits fixed by configuration hash. We find [to measure] that a policy above a geometry-derived mixer keeps [x]% survival on an unseen airframe and [y]% after a rotor loss, while a motor-level policy shows the opposite pattern; [k] training airframes or an allocation-matrix descriptor close [z] of the motor-level gap. The interface acts as a prior that buys transfer for the shifts its designer expected and blocks adaptation to the others. All 1,000 CPU-core-hours of experiments replay from published configuration files.

## 2. Problem

**The failure, as checkable behaviour.** Take a hexarotor hover task. (i) Fly it through the stock cascaded controller and stop one rotor: 0 of 20 episodes survive; a hand-written motor-level controller that reads the fault flags survives 20 of 20 (FINDINGS 1.8, `tests/test_rotor_failure.py`). (ii) A motor-level policy is bound to one allocation; whether it survives a swap from `HEX_X` to `Y6` (same rotor count, different layout) is to measure (E0). The published generalists each fix one interface and one shift family, so nobody can say which choice fails where.

**Who pays.**

| Who | Cost | Source |
|---|---|---|
| Labs that train a controller per airframe | Full training per airframe is the status quo; a transfer scheme is sold on saving "up to 73.5%" of environment interactions | Rehberg et al., RA-L 2026, arXiv 2602.15533† |
| Users of a generalist policy | 85% (hexarotor) and 80% (quadrotor) zero-shot success, failures on non-planar and asymmetric frames; rotor loss not tested | arXiv 2606.10857† |
| Users who pick an interface by convention | Body rates transfer sim-to-real better than single-rotor thrust on one quadrotor; magnitude unsourced | Kaufmann et al., ICRA 2022, arXiv 2202.10796† |
| Anyone comparing these papers | Of the four nearest works (the three above and RAPTOR, arXiv 2509.11481), 0 vary interface and shift type together | My count from abstracts; not a systematic survey |

No field-wide rate or money figure exists for "wrong interface chosen": unsourced.

## 3. Candidates considered

| | A. Cross-embodiment flight benchmark | B. Configuration-as-data reproducibility | C. Typed-shift robustness protocol | D. Position paper on environment design | **E. Interface x shift (recommended)** |
|---|---|---|---|---|---|
| Claim | One policy over a pool of airframes; held-out airframes are hard | A config hash identifies an experiment; misconfiguration explains part of RL variance | A standard held-out split over composable shifts | Environments should be typed data | Section 1 |
| Why a reviewer cares | Popular topic | Reproducibility | Standard splits are scarce | RLC likes methodology | A causal factor that explains conflicting results |
| New against prior work | Weak: RAPTOR (10 real quadrotors) and 2606.10857 (3 real hexarotors, 5 min on a GPU) are stronger on realism and speed | Henderson 2018 and Agarwal 2021 own the variance story; hash is engineering | CARL and Robust-Gymnasium cover parametric shift; structural shift in flight is new but reads as "one more suite" | No evidence, opinion only | No factorial interface x structural-shift study found; Kaufmann 2022 is one quadrotor, sim-to-real only |
| Experiments | Train on pool, test held-out | Audit of third-party papers | Baselines on all shifts | None | E0-E5 |
| Compute | ~300 core-h | Low compute, months of audit | ~500 core-h | 0 | ~460 core-h, cap 1,000 |
| How it fails | Mixer hides the morphology in rate mode, so the task is trivial; motor mode is outdone by GPU sims | "Fraction of variance" needs data we do not have | Seen as a release note | Rejected as unsupported | No crossover: one interface wins everywhere |

**Why E wins.** A probe of the repo shows the weakness of A: every multirotor preset shares one rotor model and a `GeometryMixerConfig`, and the pooled waypoint environment accepts only 4-value setpoints (`PyFlyt/core/vehicles/presets.py`, lines 170-290). The mixer, not the policy, does the cross-embodiment work. E turns that weakness into the question. It needs what this simulator has and the neighbours lack in one place: flight modes -1 to 7 on the same vehicle, any rotor count from data, per-rotor faults, and typed splits. It does not need throughput. B and C survive as the instrument (hashed splits, typed shifts); A survives as E3.

**Given up.** The 22-environment showcase, the PettingZoo environments, and fixed-wing, rocket, airship and quadplane in the main text. At least 10 environments stay "unverified". Reproducibility is a property of the method, not the headline.

## 4. Contributions

1. **Finding:** an interface x shift survival matrix with a pre-registered crossover test. To build (E0, E1).
2. **Finding:** dose-response of each interface to fault severity and to mixer mismatch. To build (E2); shifts exist: `RotorFaultSpec` in `PyFlyt/core/components/motors.py`, `Randomizer` in `PyFlyt/base/randomize.py`.
3. **Finding:** how many training airframes, or which embodiment descriptor, closes the motor-level gap. To build (E3).
4. **Protocol:** train / dev / held-out splits as serialized configs named by hash. Exists in part: `config.hash` (`PyFlyt/base/hashing.py`), `vehicle_pool` (`PyFlyt/env_base/env_config.py`), `tests/test_serialization.py`. Split files: to build.
5. **Instrument:** the simulator. Exists: `PyFlyt/gymnasium_envs/quadx_envs/multirotor_rotor_fault_env.py`, `multirotor_waypoints_env.py`, presets `HEX_X`, `Y6`, `OCT_X`, `COAX_X8`; cross-platform agreement of physics to 2.3e-13 (FINDINGS 1.2).
6. **Trained baselines** for the two environments used; these two lose "unverified" by the docs' own recipes. To build.

## 5. Paper layout (9 pages)

| Section | Pages | Content |
|---|---|---|
| 1 Introduction | 1.25 | The conflicting interface choices in prior work; the claim; Fig. 1 |
| 2 Related work | 0.75 | Section 9 condensed; Table 1 |
| 3 Instrument | 1.25 | Config -> instance, interfaces as flight modes, shifts as data, hashed splits; limits of the physics stated here, not in an appendix |
| 4 Protocol | 1.0 | Splits, metric, statistics, kill test as registered; Table 2 |
| 5 Results | 3.5 | E0-E4; Figs. 2-4, Table 3 |
| 6 Limits | 0.75 | Simulation only, exact mixer, throughput, one algorithm family |
| 7 Conclusion | 0.5 | What to choose when |

| Item | Shows | Fed by |
|---|---|---|
| Fig. 1 | The control stack, five entry points, where each shift acts | none |
| Fig. 2 (main) | Heatmap: interface x shift, survival with 95% intervals | E0, E1 |
| Fig. 3 | Survival against fault effectiveness and against thrust-coefficient mismatch, one line per interface | E2 |
| Fig. 4 | Held-out survival against number of training airframes; descriptor arm | E3 |
| Table 1 | Neighbours: interface, shift types, rotor counts, real flight, throughput (ours is the lowest row) | literature, `docs_source/reference/performance.md` |
| Table 2 | Splits: vehicles, shifts, seeds, config hash | split files |
| Table 3 | Waypoint task replication; per-seed numbers in the appendix | E4 |
| Appendix fig. | Same hashes on Linux x86-64 and macOS arm64 | E5 |

## 6. Experiments

Common to all. Algorithm: PPO, MLP, one fixed hyperparameter set tuned on dev only. **Primary metric: survival** = fraction of evaluation episodes that reach truncation with `info["collision"]` and `info["out_of_bounds"]` false; higher is better. Evaluator: to build (`experiments/evaluate.py`), reading `AircraftEnvInfo` (`PyFlyt/env_base/env_payloads.py`). 10 training seeds per arm; 100 evaluation episodes per seed and split; evaluation seeds disjoint from training seeds; interquartile mean with 95% stratified bootstrap intervals (Agarwal et al. 2021). Throughput basis: 2,400 to 2,970 agent steps/s per process on `PyFlyt/Multirotor-Rotor-Fault-v0` with random actions (probe, 2026-12-11, 16-core Apple M-series). Costs assume 1,300 steps/s per core to allow for the learner. Trained-policy rate: to measure in the milestone.

Splits (hover task, 10 s at 40 Hz). **Train:** `HEX_X`, one full rotor loss per episode, onset 1-3 s, fault flags observed. **Dev** (tuning only): `HEX_X`, thrust coefficient x0.9-1.1. **Held-out:** S_frame = `Y6`, no fault; S_fault = `HEX_X`, rotor loss, new seeds; S_mismatch, S_wind as in E2. Every headline number comes from held-out. Second pair for replication: `OCT_X` -> `COAX_X8`.

| | Question | Arms | Baseline and its value | Cost (cap) |
|---|---|---|---|---|
| E0 | Is there a crossover? | Rate interface (mode 0) vs motor interface (mode -1) | Scripted: stock controller 0/20, fault-aware motor-level 20/20 under rotor loss (FINDINGS 1.8). Trained: to measure, this run | 1e8 steps, 21 core-h (60 core-h, 2 days) |
| E1 | Does it hold over the ladder? | Modes -1, 0, 6, 7 and a residual interface (rates plus per-rotor residual; to build as a `ModeControllerConfig`); trained with and without faults; both frame pairs | Mode 0 from E0 | 200 runs x 5e6 = 1e9 steps, 214 core-h (400) |
| E2 | Where does each interface break? | E1 policies, evaluation only: fault effectiveness {1, 0.75, 0.5, 0.25, 0}; per-rotor thrust-coefficient mismatch {0, 10, 20, 40}%; gust wind | No-shift survival of the same policy | 10 core-h (20) |
| E3 | Can data or conditioning replace the interface? | Motor level trained on k = 1, 4, 16, 64 generated 6-rotor frames (extend `tools/generate_multirotor_frames.py`; to build); same with an allocation-matrix descriptor in the observation (the conditioning of 2606.10857); held-out `Y6` | Rate interface, k = 1, from E1 | 80 runs x 1e7 = 8e8 steps, 171 core-h (300) |
| E4 | Does it hold on a second task? | `PyFlyt/Multirotor-Waypoints-v0`, modes 0 and 7; train {`QUADX_CF2X`, `HEX_X`, `OCT_X`}, held-out {`COAX_X8`, `Y6`}; metric adds `num_targets_reached` | Scripted 27/30; random 0 waypoints (FINDINGS 1.8) | 3e8 steps, 64 core-h (120) |
| E5 | Is the instrument stable? | E0 policies replayed from the same hashes on Linux x86-64 and macOS arm64 | Physics agrees to 2.3e-13 (FINDINGS 1.2); closed-loop survival difference: to measure | 2 core-h (5) |

Total about 480 core-hours; cap 1,000 core-hours, about 4 days on 12 workers. No GPU is needed. Motor level over mixed rotor counts is not in scope: the environments reject it today (probe: "same action bounds" validation error).

## 7. First milestone

Build the training and evaluation harness and run the pilot: PPO on the Train split at mode 0 and mode -1, 3 seeds each, 5e6 steps. **Checkable output:** one file `experiments/results/e0_pilot.json` that lists, per run, the config hash, the in-distribution survival before fault onset, and the measured steps/s. Pass: survival >= 0.90 for all 6 runs. If it fails at 5e6, repeat once at 1e7; if it fails again, E0 is not interpretable and the plan returns to the owner.

## 8. Kill test

Definition used below: C = min( surv(rate) - surv(motor) on S_frame , surv(motor) - surv(rate) on S_fault ).

"On `PyFlyt/Multirotor-Rotor-Fault-v0`, held-out splits S_frame (`Y6`, no fault) and S_fault (`HEX_X`, one full rotor loss), N = 100 episodes per seed per split, compare PPO at the body-rate interface (flight mode 0) against PPO at the motor interface (flight mode -1) on the crossover contrast C, with 10 reps per arm, to measure the noise band (the 95% bootstrap interval of C over training seeds). If the rate arm does not beat the motor arm on S_frame, and lose to it on S_fault, by more than 0.20 survival beyond that band (lower bound of the interval of C <= 0.20), we stop the 'interface is the prior' thread and record the null result in `PYFLYT_V2_FINDINGS.md` section 2 (Hypotheses). Written 2026-12-11, before the first run. Cost cap: 60 CPU-core-hours, 2 days wall-clock."

The uncertain half is S_fault: the rate loop may reject the lost rotor well enough for a rate-level policy to survive. If the thread stops, the paper falls back to candidate C at a benchmarks track.

## 9. Related work map

| Work | Does | Lacks for this claim | Position |
|---|---|---|---|
| PyFlyt 1.0, arXiv 2304.01305 | Simulator and tasks for quadrotor, fixed-wing, rocket | No scientific claim; no pools, faults, typed configs, held-out splits | 2.0 is the instrument; new are the finding, the protocol, rotor count as data, faults, wind family |
| Kaufmann et al. 2022 | Compares 3 action spaces on one quadrotor, sim-to-real | No airframe shift, no faults | We extend its axis to structural shift |
| Aljalbout et al. 2024, arXiv 2312.03673 | 250+ agents, 13 action spaces, manipulation† | Not flight, no morphology shift | Same question, other domain |
| RAPTOR, arXiv 2509.11481 | One recurrent motor-level policy, 10 real quadrotors† | Quadrotors only; one interface; no rotor loss | Stronger on reality; we test its interface choice |
| arXiv 2606.10857 | Allocation-matrix-conditioned policy, real hexarotors, 5 min on a GPU† | Fixed rotor count per policy; no faults; private simulator | Its descriptor is an arm of E3 |
| arXiv 2602.15533 | RL controller plus learned allocation network, policy library† | One interface; no held-out protocol | Evidence that per-airframe cost is real |
| Shared Modular Policies, URMA, embodiment scaling laws | One policy over many legged bodies; ~1,000 embodiments† | No flight; interface fixed at joints | E3 borrows the scaling question |
| CARL; Robust-Gymnasium | Parametric contexts; 60+ perturbed tasks† | No structural shift, no interface axis | Our shifts are typed and include structure |
| Learned fault-tolerant control (arXiv 2503.02649, 2109.10488) | Rotor loss on a quadrotor† | One airframe, one interface | We vary both |
| Aerial Gym, OmniDrones, DiffAero, Crazyflow, MuJoCo-Drones-Gym | GPU-parallel multirotor simulation, 1e6 to 1e7 physics steps/s reported† | Splits and shifts are code, not data; mostly multirotor | Stronger on throughput by 2 to 3 orders of magnitude; we do not compete on it |
| Henderson 2018; Agarwal 2021 | Variance and statistics in deep RL | Not about environments as data | We follow their reporting rules |

## 10. Risks and reviewer objections

1. **"A software release."** The simulator gets 1.25 pages. The paper stands on a registered test that can fail.
2. **"Simulation only, and the mixer is exact in your simulator."** True: `docs_source/concepts/components.md` lists no downwash, no sensor noise and no comparison with flight data. E2 breaks the mixer's assumptions by dose. The claim is limited to learning in simulation. Open: replicate one cell of Fig. 2 in a second simulator; decide after E0.
3. **"The result is obvious."** Half of it may be. The S_fault half is uncertain, E3 asks whether data removes the effect, and nobody has the numbers.
4. **"Too slow to matter."** About 2,100 agent steps/s per process (FINDINGS 1.6) against 1e6 or more on GPU simulators. Table 1 says so. The full study costs under 1,000 core-hours, so speed does not bound this question. We make no speed claim.
5. **"Narrow: PPO, hover, frames that share one rotor model."** E4 adds a task and a second frame pair; one E0 cell is repeated with SAC (about 20 core-hours, inside the cap). The shared rotor model is a stated limit; E3's generated frames vary geometry only. Mass and payload shift are not config fields today (URDF data): `<open: add a field or drop the shift>`.

## 11. Venue fit

**RLC 2027, main track.** It rewards a careful empirical claim, and it has given an award for tooling, environments and evaluation†. The 2026 deadline was 5 March; the 2027 date is not announced, so assume about 12 weeks. That is enough for E0-E2 and E4; E3 is the item at risk. **ICLR:** the 2027 deadline has passed (inferred from the usual September date); ICLR 2028 is the target only if E3 grows into the main result. **NeurIPS Datasets and Benchmarks 2027** is the fallback if the kill test stops the thread.

## 12. What exists and what must be built

| Item | State | Effort |
|---|---|---|
| Simulator, 5 multirotor frames, flight modes -1 to 7, rotor faults, wind, Randomizer, hashes | Exists (2.0.0a4) | 0 |
| Rotor-fault environment in modes -1 and 0 with a `HEX_X` + `Y6` pool | Exists; probed 2026-12-11 | 0 |
| Training and evaluation harness, split files, statistics | To build; PPO library is not a dependency: `<open: owner picks the library and whether it lives in the repo>` | 4 days |
| E0 pilot and kill test | To run | 3 days |
| Modes 6 and 7 on the fault environment; residual interface | To build | 3 days |
| E1, E2 | To run | 1 week |
| Frame generator for E3; allocation-matrix descriptor | To build | 1 week |
| E3, E4, E5 | To run | 1.5 weeks |
| Writing, figures | To do | 2 weeks |
| Real-flight validation; trained baselines for the other 10 unverified environments | Not planned | - |
