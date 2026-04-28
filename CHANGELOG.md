# Changelog

All notable changes to **cussen-geo** are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] — 2026-04-28

### Added

- **SP module** — Space mining and planetary prospection indices:
  - **CLPI** (Lunar, M3/Chandrayaan-1): `mri`, `hpi`, `opi`
  - **CMPI** (Mars, CRISM/MRO): `hmi`, `cbi`, `ahi`
  - **CAPI** (Analog, Sentinel-2/ASTER): `mas`, `evi`, `haz`
  - **CASI** (Asteroid, NEO VNIR): `vmi`, `mmi`, `mvi`
- **Core helpers**: `minmax_norm`, `safe_ratio`.
- 81 unit tests + 16 doctests, 100% coverage on all index modules.

## [0.1.0] — 2026-04-28

### Added

- Initial alpha release.
- `cussen_geo.mar.k0_weiss` — MAR.01, CO₂ solubility (Weiss 1974).
- `cussen_geo.mar.khai` — MAR.02, Kelp Habitat Affinity Index (proposed).
- Test suite (37 unit tests + 2 doctests, 100% coverage on MAR module).
- MIT license.
- Quick-start notebook (`notebooks/examples/01_mar_chonchi.ipynb`).
