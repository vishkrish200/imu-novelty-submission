# Active Learning Challenge Submission

## Primary File

Submit:

```text
ranked_new_clips.csv
```

It contains exactly 2,000 ranked clips:

```text
rank,score,new_worker_id
```

`rank=1` is the clip selected as most valuable/new-information-rich by the
selector.

## Backup ID File

Use this only if the evaluator expects the internal manifest-hash ID:

```text
ranked_new_clips_worker_id.csv
```

## Method

The submitted ranking is:

```text
Exact full-support TS2Vec/window geometric acquisition selector with
artifact-aware trace rerank.
```

It combines TS2Vec novelty, `window_mean_std_pool` novelty, quality and
physical-validity gates, k-center-style redundancy control, and artifact-aware
reranking.

## More Detail

The repo-level files contain the rest:

```text
README.md                       main project overview
docs/METHODS.md                 method note
docs/RUN_ON_HELDOUT_NEW.md      held-out-new runner instructions
docs/SUBMISSION_GUIDE.md        short submission/email guide
reports/                        diagnostics and validation reports
```
