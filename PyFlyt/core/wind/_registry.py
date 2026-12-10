"""Import trigger for wind field configs.

Importing this module defines every wind field config subclass, registering
them in the :class:`~PyFlyt.core.wind.base.WindFieldConfig` family registry.
"""

from PyFlyt.core.wind.models import ConstantWindConfig as ConstantWindConfig
from PyFlyt.core.wind.models import GustWindConfig as GustWindConfig
from PyFlyt.core.wind.models import PowerLawWindConfig as PowerLawWindConfig
from PyFlyt.core.wind.thermal import ThermalWindConfig as ThermalWindConfig
