# Contributing to cussen-geo

Thanks for considering a contribution! This project is in **alpha**, so the
codebase and conventions are still settling. Issues, PRs, and discussions
are all welcome.

## Development setup

```bash
git clone https://github.com/pablocussen/cussen-geo.git
cd cussen-geo
pip install -e ".[dev]"
pytest
```

## Code style

- **Linter / formatter**: `ruff` (configured in `pyproject.toml`)
- **Type checker**: `mypy`
- **Test runner**: `pytest` with coverage

```bash
ruff check src tests
ruff format src tests
mypy src
pytest --doctest-modules src/cussen_geo
```

## Adding a new index

Each index lives in a domain module (`mar`, `vol`, `fir`, `agr`, `for_`, `geo`, `sp`)
under `src/cussen_geo/<domain>/<index>.py`.

A complete index contributes:

1. **Implementation** with type hints and a numpy-style docstring including:
   - Mathematical definition (LaTeX inside the docstring)
   - Citation of the published reference (or marked as "proposed")
   - Examples (doctests)
2. **Tests** under `tests/<domain>/test_<index>.py`, with at least:
   - One reference test against published values
   - One vectorized test
   - One input-validation test
3. **Changelog** entry under `[Unreleased]`.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat(mar): add MAR.03 sea-air CO2 flux (Wanninkhof 2014)`
- `fix(mar/k0): correct unit conversion factor`
- `docs: add Chonchi case study notebook`
- `test(mar): add Pilson 2013 reference values`

## Citation

If you contribute substantially, your work will be acknowledged in the
release notes and (eventually) in any associated publication.
