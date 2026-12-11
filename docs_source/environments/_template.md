% TEMPLATE FOR ONE UNVERIFIED ENVIRONMENT PAGE. The Sphinx build excludes this file.
%
% How to use it:
% 1. Copy this file to `docs_source/environments/<page>.md`. The page name is the
%    module name of the environment without `_env`: `quadplane_transition_env.py` gives
%    `quadplane_transition.md`, `ma_quadx_formation_env.py` gives `ma_quadx_formation.md`.
% 2. Keep each section, in this order, with these exact headings. Do not add a section
%    between them. Put extra facts in "Notes".
% 3. Replace each `<...>` placeholder. Delete each line that starts with `%`.
% 4. Write the prose in STE (`docs_source/STYLE.md`). Run
%    `python3 tools/docs_style_check.py docs_source/environments/<page>.md`.
% 5. Do not write a field table, a space table or an info table by hand. The
%    `pyflyt-config`, `pyflyt-space` and `pyflyt-info` directives make them.
% 6. Do not repeat the text of the `pyflyt-unverified` mark in your own words.
%
% Gymnasium and PettingZoo: the body below is for a Gymnasium environment. Each
% `% PettingZoo:` line gives the change for a PettingZoo environment.
%
% Registration (the integrator does it, not the implementer of the page):
% - Add the id to `UNVERIFIED_ENV_IDS` in `PyFlyt/gymnasium_envs/__init__.py`, or the
%   PettingZoo name to `UNVERIFIED_ENVS` in `PyFlyt/pettingzoo_envs/__init__.py`.
% - In `docs_source/environments.md`, add `environments/<page>` to the hidden toctree,
%   change the count sentence, and add one card to the Gymnasium grid or the
%   PettingZoo grid, after the card of its nearest sibling. The card of an unverified
%   environment has the options `:footer: Unverified` and
%   `:class-footer: pyflyt-card-unverified`. Do not use the `+++` separator: it is
%   deprecated and the build fails on its warning.
%
%   :::{grid-item-card} [PyFlyt/<Name>-v0](environments/<page>)
%   :class-card: pyflyt-env-card
%   :img-top: _static/clips/<page>.jpg
%   :img-alt: <The alt text of the clip.>
%   :footer: Unverified
%   :class-footer: pyflyt-card-unverified
%
%   <The one sentence of the page that says the task.>
%   :::
%
%   PettingZoo: the card title is the class name, such as `MAQuadXFormationEnv`.
% - `python3 tools/docs_unverified_check.py` must pass. `tests/test_docs_unverified.py`
%   runs the same check.
%
% TITLE. Gymnasium: the registry id. PettingZoo: the class name, such as `MAQuadXFormationEnv`.
# PyFlyt/<Name>-v0

% THE MARK. It must be the first block directly below the title. It has no argument
% and no content. `tools/docs_unverified_check.py` fails if it is in another place.
```{pyflyt-unverified}
```

% ONE SENTENCE that says the task. Do not start it with "This environment".
The agent flies a `<vehicle>` to `<goal>`.

% THE CLIP. The name is the page name. `tools/docs_render_clips.py` makes the poster
% and the video; the integrator adds the entry there. Until then the poster is missing,
% so the build gives no warning, but the image does not show.
```{pyflyt-clip} <page>
:alt: <One sentence that says what the clip shows.>

A scripted policy in `PyFlyt/<Name>-v0`.
```

% THE ITEM TABLE. Keep each row. The "Status" row stays "Unverified" until a trained
% policy verifies the task; then the integrator removes the row and the mark together.
% PettingZoo: the "API" row is "PettingZoo parallel, <N> agents (<what sets N>)", and
% the "Gymnasium id" row becomes "| PettingZoo name | `ma_<name>_v0` |", the value of
% `metadata["name"]`. The page must name this id: the check looks for it.
| Item | Value |
| --- | --- |
| API | Gymnasium, 1 agent |
| Gymnasium id | `PyFlyt/<Name>-v0` |
| Environment class | `PyFlyt.gymnasium_envs.<Name>Env` |
| Config class | [`PyFlyt.gymnasium_envs.<Name>EnvConfig`](#<name>envconfig) |
| Default vehicle | `<PRESET>` |
| Status | Unverified |

## Quick start

% One short snippet that runs headless in the docs build: the Config line and the
% line that builds the environment, then `env.close()`. Do not reset or step: the
% home page and tutorial 3 show the episode loop. Set a field or print a value
% only if it shows something specific to this environment.
% Keep the link line below the snippet. Do not repeat the rules of the
% Environments page (the arguments, the render modes, the reset, `aviary`).
```python
from PyFlyt.gymnasium_envs import <Name>Env, <Name>EnvConfig

config = <Name>EnvConfig()
env = <Name>Env(config)
env.close()
```

The [rules for each environment](../environments.md#rules-for-each-environment) give the arguments, the render modes and the reset.

## Observation space

% One `pyflyt-space` directive for the default Config. Add one more for each field
% that changes the space, with `:config:` and a JSON object of the field values.
% Exception: `angle_representation` needs no second table.
% For the vehicle state, write one "Attitude" row that links to the state table
% of the flight modes page, as in `quadx_hover.md`.
% PettingZoo: if the agents have the same space, use one directive with no
% `:agent:`. If they have different spaces, the build fails without `:agent:`:
% add one directive for each different space, with `:agent: uav_0`, `:agent: uav_1`
% and so on.
```{pyflyt-space} PyFlyt.gymnasium_envs.<Name>Env
:kind: observation
```

The observation is one vector with these parts, in this order:

| Part | Size | Content |
| --- | --- | --- |
| `<part>` | `<size>` | `<content, with the frame and the unit>` |

## Action space

% PettingZoo: the same `:agent:` rule as in "Observation space".
```{pyflyt-space} PyFlyt.gymnasium_envs.<Name>Env
:kind: action
```

% QuadX vehicle: add the `pyflyt-flight-modes` directive below the two lines.
% `:modes:` gives the default flight mode and each flight mode that the page
% names, for example `:modes: 0 -1 7`. Do not write a flight mode table by hand.
% Other vehicles: give the meaning, the unit and the range of each value.
% Say whether the environment clips an action, and what an action out of bounds does.
The action is the setpoint of the flight mode that `flight_mode` selects.
The [flight modes page](../reference/flight_modes) gives the meaning of each flight mode.

## Reward

% Write the reward as STE sentences and a list of terms. Give each term with its
% unit and its field. Say when the environment adds each term.
The reward of an agent step is the sum of the terms below.

- `<term>`

## Termination and truncation

% One row for each event. Keep the three columns. A success that ends the
% episode with a truncation says "Truncation, not termination.".
| Event | Effect | Key of `info` that becomes `True` |
| --- | --- | --- |
| A body touches the floor. | Termination and failure. The reward of the agent step is `-100`. | `collision` |
| The count of agent steps is equal to `max_duration_seconds * agent_hz`. | Truncation. | No key of `info` changes. |

## Info keys

% PettingZoo: if the agents have different info keys, add `:agent: <name>`.
% If the environment never sets `env_complete`, add `:unset: env_complete`.
```{pyflyt-info} PyFlyt.gymnasium_envs.<Name>Env
```

## Config

% One sentence, then one directive with the full dotted path of the Config
% class. The directive writes a heading with the class name above the table,
% and a caption with the rates of the default Config. Do not write the count of
% control steps by hand. Add no other table.
Each field of `<Name>EnvConfig` has a default.

```{pyflyt-config} PyFlyt.gymnasium_envs.<Name>EnvConfig
```

## Notes

% Short facts, one for each list item. Give only the facts of this environment: the
% termination table already gives the failure penalty, and the Environments page gives
% the rules of each environment. If there is no fact, delete the section.
- <A fact of this environment.>

## Verification

% Keep the first sentence. Then give the check that will verify the task, in 3 to 5
% sentences: the algorithm, the count of agent steps, the seeds, the metric and its
% threshold, and the baseline that the policy must beat.
This environment is unverified.
To verify it, train `<algorithm>` for `<N>` agent steps with the default Config and 3 seeds.
The check passes if `<metric>` is `<threshold>` or better over 100 evaluation episodes for each seed.
