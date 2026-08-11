# my_py_learnings

Personal collection of Python learning notebooks, kept for the user's own reference (viewed on GitHub, not imported as a package). Repo: https://github.com/GProtoZeroW/my_py_learnings (public, default branch `main`).

## Structure

- `notebooks/<topic>/<topic>.py` + `<topic>.ipynb` — one folder per topic, each holding a jupytext-paired `.py:percent` file and its `.ipynb`. Edit either; jupytext keeps them in sync (see `[tool.jupytext]` in `pyproject.toml`).
- Both the `.py` and `.ipynb` are committed (user's choice — not the common "ignore .ipynb" pattern, so notebooks render with output on GitHub).
- New topics: add a new `notebooks/<topic>/` folder and a line to the Contents list in `README.md`.

## Environment

- Managed with `uv`. `pyproject.toml` has `[tool.uv] package = false` — this is not a distributable package, just an environment. `uv sync` installs deps; there's nothing to build/import.
- `.venv/` is gitignored, `uv.lock` is committed.

## Conventions

- `.gitignore` is the standard GitHub Python template plus `.ipynb_checkpoints` (Jupyter Notebook section already covers this).
- No `src/` layout, no tests-as-package intent — `tests/` referenced in `[tool.pytest.ini_options]` is for pytest examples within notebooks (via `ipytest`), not a package test suite.
