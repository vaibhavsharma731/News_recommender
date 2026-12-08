# Experimental ranker provenance

This directory contains the **verbatim** artifacts from
`level2_ranking_v3_results.zip`. Nothing here is retrained, refit, or modified in
this repository.

| File | SHA-256 | Source |
| --- | --- | --- |
| `experimental_ranker.joblib` | `8d9a7083b61e64c98e7e3f27c62d642cf2cea825c43fcdc333867ac16e39221a` | `level2_ranking_v3_results/experimental_ranker.joblib` |
| `manifest.json` | verbatim copy | `level2_ranking_v3_results/manifest.json` |

## What the artifact is

- Kind: `five_class_xgboost`, variant `gliner`.
- `XGBClassifier`, 47 features, classes `[0 1 2 3 4]`.
- Class order: `same_event, follow_up, useful_background, different_event, unrelated`.
- Utility used by the research run: `probs @ [1, 1, 3/7, 0, 0]`.

## Status

- `status = research_only`.
- Label quality: **AI drafts only** (not verified editorial labels).
- Model selection was on a validation split (NDCG@5 `0.9670` vs baseline
  `0.9326`). The earlier held-out test was **worse** than baseline
  (`0.7539` vs `0.8519`), so the ranker is disabled by default and every
  probability it emits is labelled *uncalibrated, not verified*.
- The model is never executed on Kaggle and never trained at request time.

## Verification

`src/experimental_ranker.py` fail-closes at load time unless:

1. the artifact is a `five_class_xgboost` dictionary,
2. the stored `columns` list equals the verified 47-column schema **in order**,
3. `class_order` equals the verified 5-class order,
4. `model.classes_ == [0, 1, 2, 3, 4]`,
5. `model.n_features_in_ == 47`.

If any check fails the API reports the ranker as **Not Ready** and serves the
unchanged live baseline.
