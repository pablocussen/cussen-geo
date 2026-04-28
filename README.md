# cussen-geo

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**Framework Cussen** — Geospatial indices for marine, volcanic, fire, agricultural, forestry, geology and space mining domains.

A reproducible, citable Python implementation of the Framework Cussen (FC), a collection of remote-sensing-based indices designed to quantify environmental processes across seven domains:

| Code | Domain | Indices |
|------|--------|---------|
| **MAR** | Marine / Coastal | CO₂ solubility (K₀), Kelp Habitat Affinity (KHAI), …  |
| **VOL** | Volcanology | thermal anomalies, ash plumes, … |
| **FIR** | Fire | burn severity, smoke detection, … |
| **AGR** | Agriculture | crop water stress, yield estimation, … |
| **FOR** | Forestry | canopy structure, biomass, blue carbon, … |
| **GEO** | Geology / Geomorphology | hazard mapping, kriging, … |
| **SP**  | Space Mining | CLPI, CMPI, CAPI, CASI |

## Status

🚧 **Alpha** — under active development. v0.1 ships the **MAR** module:

- `MAR.01` — CO₂ solubility (Weiss 1974)
- `MAR.02` — Kelp Habitat Affinity Index (KHAI, proposed)

## Installation

```bash
pip install cussen-geo
```

For raster / vector / lidar workflows:

```bash
pip install "cussen-geo[all]"
```

## Quick start

```python
import numpy as np
from cussen_geo.mar import k0_weiss, khai

# CO2 solubility at 12 °C, salinity 33 psu
sst_celsius = 12.0
salinity = 33.0
k0 = k0_weiss(sst_celsius, salinity)
print(f"K0 = {k0:.2f} mmol/(L·atm)")
# K0 = 41.18 mmol/(L·atm)

# Kelp Habitat Affinity Index (triangular, T_opt = 12 °C, ΔT = 4 °C)
sst_grid = np.array([10.0, 12.0, 14.0, 17.0])
habitat = khai(sst_grid, t_opt=12.0, delta_t=4.0)
print(habitat)
# [0.5, 1.0, 0.5, 0.0]
```

## Citation

If you use `cussen-geo` in academic work, please cite:

```bibtex
@software{cussen_geo,
  author = {Cussen Eltit, Pablo},
  title  = {cussen-geo: Framework Cussen geospatial indices},
  year   = {2026},
  url    = {https://github.com/pablocussen/cussen-geo},
  note   = {ORCID: 0009-0008-4853-4200}
}
```

## License

[MIT](LICENSE) © 2026 Pablo Cussen Eltit
