# Per-person calibration and later cuff testing

~~~sh
python personal-calibration/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/calibration-run"
python personal-calibration/run.py --data "$ND_DATA" --check-only --out "$ND_RUNS/eligibility-run"
~~~

Each person enrolls with their first **six distinct eligible cuff blocks**. Later eligible blocks form the test set. For each block the workflow averages its retained windows' embeddings and population outputs. Ridge regression fits the residual `cuff − population` to the enrollment embeddings. It then applies the correction to later embeddings. The encoder and population output stay frozen. Each eligible subject receives a separate saved adapter.

The intercept equals the mean enrollment residual. The regression centers enrollment features and weights each cuff event equally. `--alpha` defaults to 1.0 in native feature units. This implementation choice can be replaced by a known source-training penalty before evaluation. `--enroll K` allows a separately labeled analysis with another reference budget. Only enrollment labels enter fitting. Several windows sharing one cuff event count once.

Four methods use exactly the same later blocks: frozen population, mean of earlier cuff readings, population plus personal mean residual, and feature-dependent ridge. The output includes event-level and per-code metrics. The `personal_models` directory retains each subject's enrollment block IDs, feature center, intercept, coefficients and frozen model identity. A subsequent event uses `population + intercept + (features − feature_center) @ coef` with the same encoder and preprocessing.

Ineligible codes appear in the output eligibility counts. The November snapshot has no eligible codes at the six-reference budget. The synthetic workflow check exercises fitting, testing and saved-adapter replay with enough events.
