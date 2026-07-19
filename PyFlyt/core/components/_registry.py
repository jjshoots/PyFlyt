"""Import trigger for component configs.

Importing this module defines every component config subclass, which registers
each of them in the :class:`~PyFlyt.core.components.base.ComponentConfig`
family registry. It is auto-imported by the variant machinery on a registry
miss.
"""

from PyFlyt.core.components.motors import RotorsConfig as RotorsConfig
