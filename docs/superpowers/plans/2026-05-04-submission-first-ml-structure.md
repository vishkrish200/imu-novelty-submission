# Submission-First ML Structure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the clean IMU novelty repository into a submission-first ML project with conventional package, pipeline, CLI, documentation, and test boundaries.

**Architecture:** Keep the evaluator-facing CSV package small, keep reports and docs separate, move Python package code into `src/`, and keep remote execution entrypoints under `pipelines/modal/`. Add a thin `imu-novelty` CLI over the existing package-final and held-out-new flows so users do not need to memorize module paths.

**Tech Stack:** Python 3.11, setuptools `src/` layout, NumPy, pandas, optional Modal, optional PyTorch for TS2Vec inference.

---

### Task 1: Move Code Into Best-Practice Directories

**Files:**
- Move: `marginal_value/` -> `src/marginal_value/`
- Move: `modal/` -> `pipelines/modal/`
- Modify: `pyproject.toml`
- Modify: `README.md`

- [x] Create `src/` and move the `marginal_value` package there.
- [x] Create `pipelines/` and move Modal runner scripts under `pipelines/modal/`.
- [x] Update setuptools package discovery to use `src`.
- [x] Update references from `modal/...` to `pipelines/modal/...`.

### Task 2: Add CLI Entrypoint

**Files:**
- Create: `src/marginal_value/cli.py`
- Modify: `pyproject.toml`
- Test: `tests/test_cli.py`

- [x] Add `imu-novelty prepare-hidden-test` as a wrapper for `marginal_value.active.run_hidden_test`.
- [x] Add `imu-novelty validate-hidden-test` as a wrapper for hidden-test package validation.
- [x] Add `imu-novelty package-final` as a wrapper for `marginal_value.active.run_final`.
- [x] Add `imu-novelty validate-final` as a wrapper for final package validation.
- [x] Add focused tests that run the CLI help and validate subcommand dispatch.

### Task 3: Update Docs And Tests

**Files:**
- Modify: `README.md`
- Modify: `docs/RUN_ON_HELDOUT_NEW.md`
- Modify: `docs/SUBMISSION_GUIDE.md`
- Modify: `tests/test_active_run_hidden_test.py`
- Modify: `tests/test_submission_package.py`
- Create: `Makefile`

- [x] Document the new layout and install command.
- [x] Document the `imu-novelty` commands as the preferred interface.
- [x] Add `make test`, `make validate-submission`, `make smoke`, and `make clean`.
- [x] Update tests for the `src/` layout and `pipelines/modal/` paths.

### Task 4: Verify And Commit

**Files:**
- All changed files.

- [x] Run focused unit tests.
- [x] Run CLI help smokes.
- [x] Validate the public submission folder.
- [x] Run final-package creation and validate-only smoke.
- [x] Remove generated caches.
- [x] Commit with message `Adopt submission-first ML project structure`.
