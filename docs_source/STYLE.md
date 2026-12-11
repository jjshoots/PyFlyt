# Style guide for the PyFlyt documentation

The documentation uses Simplified Technical English, in the style of ASD-STE100. The aim: a reader with limited English reads a page one time and understands it in one way.
`tools/docs_style_check.py` enforces the rules that a program can check. It reads the tables below.

## Rules

1. Write an instruction in 20 words or less. Write a description in 25 words or less. Inline code is one word.
2. Put one instruction or one topic in each sentence.
3. Use the active voice. Write "The Aviary steps the vehicle", not "The vehicle is stepped".
4. Use the imperative for an instruction. Write "Run `make test`."
5. Use simple tenses: present, past, future. Do not use perfect or progressive tenses.
6. Do not use an `-ing` verb form, unless it is part of a technical name.
7. Put the condition first. Write "If the build fails, read the log."
8. Give each thing one name. Use the approved term in the tables below each time.
9. Use literal words. Do not use idioms, metaphors, slang or contractions. Keep the small words: "the", "a", "that".
10. Write a noun cluster of 3 words maximum.
11. Write a paragraph of 6 sentences maximum, with one topic.
12. Use a numbered list for steps. Start each step with the verb.
13. Put a warning before its step. Give the command, then the reason.
14. Write numbers as digits. Give the units.
15. Put each code identifier in backticks. Do not change identifiers, paths or commands.

## Pages

- One page has one type: tutorial (one path that works), how-to guide (one task), concept page (explanation) or reference page (facts).
- Do not write a field table by hand. Use the `pyflyt-config`, `pyflyt-space` and `pyflyt-info` directives.
- Each Python snippet runs in the docs build. The snippets of one page run in order as one script.
- Each environment page has the same sections in the same order. Copy `environments/quadx_hover.md`.
- A new environment starts as an unverified environment. Copy `environments/_template.md`. Put the `pyflyt-unverified` directive directly below the title.

## Controlled vocabulary

This table is the source of the glossary page. A word in double quotes matches exactly as written.

| Approved term | Meaning | Do not use |
| --- | --- | --- |
| Config | A frozen pydantic model that holds each parameter of one object. Its `instantiate` method builds the Instance. | "config", "configs", configuration object, settings object |
| Instance | The live object that a Config builds. It holds the runtime state. | "instance", "instances", live class, runtime object |
| Spec | The data of one physical element of a component, such as one rotor. | "spec", "specs", specification |
| config tree | A Config together with each Config that it contains. An `AviaryConfig` is the root of a simulation. | configuration tree, config hierarchy, config graph |
| context | The runtime inputs that `instantiate` receives, such as the random generator. A Config does not hold them. | runtime arguments, runtime inputs |
| field | One named value of a Config. | attribute, setting, knob, hyperparameter |
| variant | The string that names a Config class in its variant family. | discriminator, type tag, kind tag |
| variant family | A root Config class and each subclass that is registered below it. | polymorphic family, config family, class family |
| preset | A complete vehicle Config that PyFlyt supplies as a constant, such as `QUADX_CF2X`. | stock vehicle, prefab, bundled vehicle, ready-made vehicle |
| Aviary | The Instance of an `AviaryConfig`: one live simulation with its vehicles. | "aviary", simulator object, world object |
| vehicle | One simulated flying machine. The API calls a vehicle a drone, for example in `AviaryConfig.drones` and `DroneConfig`, and an aircraft in `AircraftEnvInfo`. | drone, aircraft, craft |
| component | One group of physics elements of a vehicle, such as its rotors. | abstraction, building block, sub-system |
| drag body | A link of a vehicle that feels only aerodynamic drag: no lift and no thrust. The API calls it a boring body, for example in `BoringBodySpec`. | "boring body", "boring bodies" |
| mixer | The part of a multirotor that changes the `[roll, pitch, yaw, thrust]` command into one pwm for each rotor. | motor mixer, allocation matrix |
| pwm | The command of one rotor or thruster: a fraction of `max_rpm`, from 0 to 1. The name comes from the pulse-width modulation signal of a motor. | duty cycle |
| throttle | The output of one rotor or thruster: a fraction of `max_rpm`. It follows the pwm with a delay, the time constant `tau`. The auxiliary state holds it. | - |
| flight controller | The object that supplies the built-in flight modes of a vehicle. | autopilot, low-level controller, inner controller |
| mode controller | An object that adds one custom flight mode to a vehicle. | custom controller, user controller, outer controller |
| flight mode | An integer that selects the meaning of the setpoint. | control mode, mode id, mode number |
| setpoint | The command vector that a vehicle follows in its flight mode. | set point, target command, reference command |
| auxiliary state | The joined state of the components of a vehicle, such as each throttle. | aux state, extra state, internal state |
| rotor fault | A scheduled change of one rotor: a loss of thrust or a stuck command. | rotor failure, motor failure, engine out |
| spawn pose | The position and the orientation of a vehicle at the start. | start pose, initial pose, starting pose |
| ground frame | The fixed reference frame: X is East, Y is North, Z is Up. | world frame, inertial frame, global frame |
| body frame | The reference frame that moves with the vehicle. | local frame, vehicle frame |
| wind field | A function from a time and positions to wind velocities. | wind model, wind function |
| Randomizer | A base Config together with rules. It samples new Configs for domain randomization. | "randomizer", sampler, perturber |
| environment | A task with the Gymnasium API or the PettingZoo API. The API uses the short name env, for example in `EnvConfig`. | "env", "envs", gym, task environment |
| unverified environment | An environment that no trained policy confirms: no result shows that an agent can learn its task. A later release can change the task. | untested environment, experimental environment, unvalidated environment |
| episode | The agent steps of an environment from one `reset` to termination or truncation. Gymnasium and PettingZoo use the same word. | playthrough, run of the environment |
| rollout | A recorded or sampled trajectory of a simulation, such as the saved states of one flight. The run of an environment is an episode, not a rollout. | - |
| agent step | One call of `step` on an environment. It occurs at `agent_hz`. | env step, environment step, policy step |
| control step | One update of the flight controller: one call of `aviary.step()`. It occurs at `control_hz`. | control tick, controller step, control loop iteration, simulation step |
| physics step | One integration step of PyBullet. It occurs at `physics_hz`. | physics tick, sim step, simulation tick |
| termination | The end of an episode because of an event of the task. | terminal state, done flag |
| truncation | The end of an episode because of a limit that is not part of the task. | timeout, time limit end |
| PyBullet window | The interactive window that PyBullet opens when it renders. | GUI, viewer, debug window |
| headless | With no PyBullet window and no display. | offscreen, windowless, displayless |
| snippet | A Python code block of the documentation that the docs build runs. | code sample, listing, code example |

## General words

| Approved word | Meaning | Do not use |
| --- | --- | --- |
| must | An obligation. | should, ought to, shall, needs to |
| can | A capability or a permission. | may, might, could |
| will | A future event. | would, is going to |
| use | To put into service. | utilize, leverage, make use of |
| for example | An introduction to an example. | e.g., for instance, such like |
| that is | An introduction to a second statement of the same fact. | i.e., in other words, aka |
| easy | Not difficult. | simply, just, obviously, trivially, of course |
