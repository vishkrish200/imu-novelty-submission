# Project Structure

This repository is organized as a submission-first ML project.

## Top-Level Folders

```text
submission/       public CSVs to send
reports/          diagnostics, selector reports, validation reports
docs/             method notes, run guides, project documentation
src/marginal_value/
                  installable Python package
pipelines/modal/  remote execution entrypoints
configs/          promoted artifact packaging config
scripts/          local validation helpers
tests/            focused tests for submission and held-out-new paths
```

## Design Rules

- Keep `submission/` small. It should contain only files an evaluator may
  directly receive.
- Keep report-heavy artifacts in `reports/`, not `submission/`.
- Keep code under `src/marginal_value/` so imports reflect the installed package,
  not accidental repo-root imports.
- Keep Modal runners under `pipelines/modal/`; they are execution wrappers, not
  core library code.
- Keep experiment history out of this repo. The old `active-learning-v2` project
  remains the lab notebook.

## Primary Interfaces

Use the CLI for human-facing workflows:

```bash
imu-novelty prepare-hidden-test ...
imu-novelty validate-hidden-test ...
imu-novelty package-final ...
imu-novelty validate-final ...
```

Use package modules for tests and internal code:

```python
from marginal_value.active.run_hidden_test import prepare_hidden_test_run
from marginal_value.active.run_final import package_final_submission
```

Use `pipelines/modal/` only through generated held-out-new `commands.sh` files or
explicit Modal runs.
