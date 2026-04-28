"""SP — Space mining and planetary prospection indices.

The SP domain groups four families of *proposed* spectral indices designed
for resource prospection across different planetary contexts:

- :mod:`cussen_geo.sp.clpi` — Cussen Lunar Prospection Indices
  (M3/Moon: MRI, HPI, OPI).
- :mod:`cussen_geo.sp.cmpi` — Cussen Mars Prospection Indices
  (CRISM/Mars: HMI, CBI, AHI).
- :mod:`cussen_geo.sp.capi` — Cussen Analog Prospection Indices
  (Sentinel-2 / ASTER analog sites: MAS, EVI, HAZ).
- :mod:`cussen_geo.sp.casi` — Cussen Asteroid Spectral Indices
  (NEO VNIR spectroscopy: VMI, MMI, MVI).

All indices in this domain are **proposed by the author** (Cussen, 2026)
and have not yet been peer-reviewed or validated against ground truth
beyond the published spacecraft observations cited in each docstring.

References
----------
Bus, S. J. & Binzel, R. P. (2002). Phase II of the Small Main-Belt Asteroid
Spectroscopic Survey. *Icarus*, 158(1), 146-177.

DeMeo, F. E. et al. (2009). An extension of the Bus asteroid taxonomy into
the near-infrared. *Icarus*, 202(1), 160-180.

Ehlmann, B. L. et al. (2008). Orbital identification of carbonate-bearing
rocks on Mars. *Science*, 322(5909), 1828-1832.

Murchie, S. et al. (2007). CRISM (Compact Reconnaissance Imaging
Spectrometer for Mars) on MRO. *JGR Planets*, 112, E05S03.

Pieters, C. M. et al. (2009). The Moon Mineralogy Mapper (M3) on
Chandrayaan-1. *Current Science*, 96(4), 500-505.

Viviano-Beck, C. E. et al. (2014). Revised CRISM spectral parameters and
summary products. *JGR Planets*, 119(6), 1403-1431.
"""

from cussen_geo.sp.capi import evi, haz, mas
from cussen_geo.sp.casi import mmi, mvi, vmi
from cussen_geo.sp.clpi import hpi, mri, opi
from cussen_geo.sp.cmpi import ahi, cbi, hmi

__all__ = [
    # CLPI — Lunar
    "mri", "hpi", "opi",
    # CMPI — Mars
    "hmi", "cbi", "ahi",
    # CAPI — Analog
    "mas", "evi", "haz",
    # CASI — Asteroid
    "vmi", "mmi", "mvi",
]
