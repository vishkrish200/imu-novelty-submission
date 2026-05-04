# IMU Novelty Submission

This repository contains the clean submission package and runnable algorithm
surface for the Build active-learning IMU challenge.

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
selector.

The submission folder is intentionally small:

```text
submission/
  ranked_new_clips.csv
  ranked_new_clips_worker_id.csv
  README.md
  SUBMISSION_MANIFEST.json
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

## Held-Out New Manifest

For the likely held-out mode:

```text
same public 200,000-clip old corpus + different hidden new-candidate manifest
```

prepare a run package:

```bash
python -m marginal_value.active.run_hidden_test \
  --old-manifest /path/to/pretrain_urls.txt \
  --new-manifest /path/to/hidden_new_urls.txt \
  --run-dir artifacts/hidden_test_run \
  --run-id eddy_hidden_new
```

Validate before remote compute:

```bash
python -m marginal_value.active.run_hidden_test \
  --run-dir artifacts/hidden_test_run \
  --validate-only
```

Then run:

```bash
cd artifacts/hidden_test_run
REPO_ROOT=/path/to/imu-novelty-submission ./commands.sh
```

Primary output:

```text
artifacts/hidden_test_run/final_package/ranked_new_clips.csv
```

The same runner emits an exact-window-only fallback under:

```text
artifacts/hidden_test_run/final_package_exact_window_old_novelty/
```

The Modal entrypoints used by the generated run package live under `modal/`.
They are kept out of the root so the public submission files stay easy to find.

## Repo Layout

```text
submission/     public CSVs to send
reports/        diagnostics, selector reports, validation reports
docs/           method note, held-out instructions, submission guide
marginal_value/ runnable ranking and packaging code
modal/          Modal entrypoints used by the held-out-new runner
tests/          focused submission-path tests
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
