# IMU Novelty Submission

Clean submission-first repository for the Build active-learning IMU challenge.

The project ranks newly arrived 30 Hz IMU clips by how much useful new
information they add relative to the existing old-support corpus.

## Primary Public Submission

Submit:

```text
submission/ranked_new_clips.csv
```

It contains exactly 2,000 ranked public candidate clips:

```text
rank,score,new_worker_id
```

`rank=1` is the clip selected as most valuable/new-information-rich by the
selector. A backup internal-ID variant is available at:

```text
submission/ranked_new_clips_worker_id.csv
```

## Method

The submitted method is:

```text
Exact full-support TS2Vec/window novelty-ranking selector with quality gates,
k-center redundancy control, and artifact-aware reranking.
```

It compares each new clip against all 200,000 old-support clips in two views:

- a trained TS2Vec temporal representation;
- a handcrafted `window_mean_std_pool` representation.

The selector blends novelty scores, applies quality and physical-validity gates,
uses k-center-style redundancy control within the new batch, and demotes likely
sensor artifacts.

## Install

For local packaging and validation:

```bash
python3 -m pip install -e .
```

For held-out-new runs that launch Modal jobs:

```bash
python3 -m pip install -e ".[modal]"
```

For local TS2Vec checkpoint inference outside Modal:

```bash
python3 -m pip install -e ".[ts2vec]"
```

## Common Commands

Validate the tracked public submission:

```bash
make validate-submission
```

Run the focused test suite:

```bash
make test
```

Prepare a held-out-new run package:

```bash
imu-novelty prepare-hidden-test \
  --old-manifest /path/to/pretrain_urls.txt \
  --new-manifest /path/to/hidden_new_urls.txt \
  --run-dir artifacts/hidden_test_run \
  --run-id eddy_hidden_new
```

Validate that package before remote compute:

```bash
imu-novelty validate-hidden-test \
  --run-dir artifacts/hidden_test_run
```

Run the generated package:

```bash
cd artifacts/hidden_test_run
REPO_ROOT=/path/to/imu-novelty-submission ./commands.sh
```

Primary held-out output:

```text
artifacts/hidden_test_run/final_package/ranked_new_clips.csv
```

The same runner emits an exact-window-only fallback under:

```text
artifacts/hidden_test_run/final_package_exact_window_old_novelty/
```

## Repo Layout

```text
submission/       public CSVs to send
reports/          diagnostics, selector reports, validation reports
docs/             method notes and run guides
src/marginal_value/
                  installable Python package
pipelines/modal/  Modal entrypoints used by held-out-new runs
configs/          packaging config for the promoted public artifact
scripts/          small local validation helpers
tests/            focused submission-path tests
```

## Important Assumption

The exact TS2Vec old-support cache is exact for the public 200,000-clip old
corpus. If the evaluator changes the old corpus itself, exact TS2Vec support
must be recomputed, or the exact-window fallback should be used.

## What This Is Not

This is not a downstream retraining proof, a learned query policy, or a semantic
workflow discovery model. It is a deterministic novelty-ranking / marginal data
value selector built on a trained TS2Vec representation and fixed handcrafted
IMU features.
