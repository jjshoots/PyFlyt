"""PyFlyt's PettingZoo environments.

Every env is built from one config and a render mode::

    env = MAQuadXHoverEnv(MAQuadXHoverEnvConfig(sparse_reward=True))

which is the same as ``MAQuadXHoverEnvConfig(sparse_reward=True).instantiate()``.
"""

from PyFlyt.pettingzoo_envs.fixedwing_envs.ma_fixedwing_base_env import (
    MAFixedwingEnvConfig,
)
from PyFlyt.pettingzoo_envs.fixedwing_envs.ma_fixedwing_dogfight_env import (
    DogfightEnvInfo,
    MAFixedwingDogfightEnv,
    MAFixedwingDogfightEnvConfig,
)
from PyFlyt.pettingzoo_envs.ma_base_env import MAEnvConfig, MARenderMode
from PyFlyt.pettingzoo_envs.mixed_envs.ma_relay_scout_env import (
    MARelayScoutEnv,
    MARelayScoutEnvConfig,
    RelayScoutEnvInfo,
)
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_base_env import (
    MAQuadXEnvConfig,
    MAQuadXFleetEnvConfig,
)
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_formation_env import (
    FormationEnvInfo,
    MAQuadXFormationEnv,
    MAQuadXFormationEnvConfig,
)
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_hover_env import (
    MAQuadXHoverEnv,
    MAQuadXHoverEnvConfig,
)
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_pursuit_evasion_env import (
    MAQuadXPursuitEvasionEnv,
    MAQuadXPursuitEvasionEnvConfig,
    PursuitEvasionEnvInfo,
)
from PyFlyt.pettingzoo_envs.quadx_envs.ma_quadx_slung_load_env import (
    MAQuadXSlungLoadEnv,
    MAQuadXSlungLoadEnvConfig,
    SlungLoadEnvInfo,
    SlungLoadResetOptions,
)

__all__ = [
    "UNVERIFIED_ENVS",
    "DogfightEnvInfo",
    "FormationEnvInfo",
    "MAEnvConfig",
    "MAFixedwingDogfightEnv",
    "MAFixedwingDogfightEnvConfig",
    "MAFixedwingEnvConfig",
    "MAQuadXEnvConfig",
    "MAQuadXFleetEnvConfig",
    "MAQuadXFormationEnv",
    "MAQuadXFormationEnvConfig",
    "MAQuadXHoverEnv",
    "MAQuadXHoverEnvConfig",
    "MAQuadXPursuitEvasionEnv",
    "MAQuadXPursuitEvasionEnvConfig",
    "MAQuadXSlungLoadEnv",
    "MAQuadXSlungLoadEnvConfig",
    "MARelayScoutEnv",
    "MARelayScoutEnvConfig",
    "MARenderMode",
    "PursuitEvasionEnvInfo",
    "RelayScoutEnvInfo",
    "SlungLoadEnvInfo",
    "SlungLoadResetOptions",
]

# The names (`metadata["name"]`) of the unverified envs: no trained policy
# confirms that an agent can learn the task, so the task can still change. Each
# name here must have a docs page that carries the `pyflyt-unverified`
# directive directly below its title (`tools/docs_unverified_check.py`, run by
# `tests/test_docs_unverified.py`).
UNVERIFIED_ENVS: tuple[str, ...] = (
    "ma_quadx_formation_v0",
    "ma_quadx_pursuit_evasion_v0",
    "ma_quadx_slung_load_v0",
    "ma_relay_scout_v0",
)
