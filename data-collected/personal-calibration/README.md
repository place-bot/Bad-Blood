# Per-person calibration and later cuff testing

~~~sh
python personal-calibration/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/calibration-run"
python personal-calibration/run.py --data "$ND_DATA" --check-only --out "$ND_RUNS/eligibility-run"
~~~

Each person has a **chronological 80% calibration / 20% test split**. For a person with `n` eligible cuff blocks, the earliest `floor(4 × n / 5)` go into calibration and the remaining blocks go into testing. A person needs at least two blocks for this split. All retained ten-second windows from one cuff reading stay together. With three blocks, for example, the model fits on the first two and predicts the third.

Within each block, the script averages the retained windows’ waveform features and population predictions. A separate ridge regression for each person learns to predict the difference between the cuff reading and population prediction. Its inputs are the frozen waveform features. Each later estimate adds the fitted correction to the population prediction. The population network stays frozen.

The intercept equals the mean calibration residual. The regression centers the calibration features and weights each cuff block equally. The ridge penalty (`--alpha`) defaults to 1.0 in native feature units. Only calibration labels enter the fit. An explicit `--enroll K` reproduces a fixed-count experiment such as the earlier six-reading protocol.

The four methods share the same held-out readings. They estimate blood pressure using the frozen population model, the person's training mean, a personal bias correction or a feature-dependent ridge correction. The output gives the mean absolute error, root mean squared error, signed bias, sample error standard deviation and fractions within 5, 10 and 15 mmHg for each pressure target. Sample error standard deviation needs at least two test blocks. The run records every training and test block ID, the per-person metrics and a reusable adapter for each eligible person.

In the November 30 ZIP, five study codes each have three cuff blocks passing both waveform checks. That gives **ten calibration blocks and five held-out blocks**, one test prediction per code per method. The `--check-only` command verifies this split without a model checkpoint.

The December compact export preserves recording order within each code's single file. With `--quality exported`, 44 retained cuff blocks give 29 calibration and 15 held-out blocks across 15 codes. The [combined data instructions](../data/README.md) show the split check and describe the waveform representation.
