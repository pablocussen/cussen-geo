"""MAR — Marine / Coastal indices.

Currently implemented:

- :func:`k0_weiss` — MAR.01, CO2 solubility (Weiss 1974).
- :func:`khai`     — MAR.02, Kelp Habitat Affinity Index (proposed).

References
----------
Weiss, R. F. (1974). Carbon dioxide in water and seawater: the solubility of
a non-ideal gas. *Marine Chemistry*, 2(3), 203-215.
https://doi.org/10.1016/0304-4203(74)90015-2

Krause-Jensen, D. & Duarte, C. M. (2016). Substantial role of macroalgae
in marine carbon sequestration. *Nature Geoscience*, 9, 737-742.
https://doi.org/10.1038/ngeo2790
"""

from cussen_geo.mar.k0 import k0_weiss
from cussen_geo.mar.khai import khai

__all__ = ["k0_weiss", "khai"]
