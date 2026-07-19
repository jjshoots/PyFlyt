"""Import trigger for flight controller configs.

Importing this module defines every flight controller config subclass, which
registers each of them in the
:class:`~PyFlyt.core.vehicles.controllers.base.FlightControllerConfig` family
registry. It is auto-imported by the variant machinery on a registry miss.
"""

from PyFlyt.core.vehicles.controllers.quadx_cascade import (
    QuadXCascadeConfig as QuadXCascadeConfig,
)
