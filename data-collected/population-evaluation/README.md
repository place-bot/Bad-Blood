# Frozen population evaluation

~~~sh
python population-evaluation/run.py --data "$ND_DATA" --model "$BP_MODEL" --out "$ND_RUNS/population-run"
~~~

Supported inputs are a checksummed `bp_release_v2` FP32 bundle, a completed `bp_checkpoint_v1` run directory with status.json and best.pt, or its selected best.pt. For another checkpoint format, `--adapter /path/to/adapter.py` loads a local adapter. Its `load(model_path)` returns an object with a stable `model_id` and a `predict_features(waves_raw)` method. That method receives [N,2,1250] raw ECG/PPG and returns [N,2] predictions in mmHg and [N,F] waveform embeddings. A custom adapter owns its preprocessing and target conversion.

The bundled runtime is the [project release code at f90d11d](https://github.com/place-bot/Bad-Blood/tree/f90d11de7c4cf80d64365f706d600ecc0149e9a8/bp_runtime). It validates release hashes and golden predictions. Inference filters each raw window once, scales each channel to [0,1] and restores the checkpoint's pressure units. The waveform embedding is the input to the final pressure-output layer. The compact CNN supplies 32 features. Only waveforms reach the model.

For the December compact data export, `--quality exported --adapter /path/to/adapter.py` passes the waveform samples exactly as supplied to the custom adapter. Its preprocessing should match the export once the acquisition transform is known. The [data inventory](../data/README.md) identifies the available contact checks and the two subsets.

`event_predictions.csv` averages window predictions within each cuff block. `metrics.json` gives SBP and DBP MAE, RMSE, signed bias (prediction minus cuff), sample error SD, counts and fractions within 5, 10 and 15 mmHg, plus equal-person MAE and its distribution. Secondary window results repeat cuff labels. `per_subject.csv` provides subject-level results. Sample error SD is null for a single observation. Model identity and the input file hash accompany the results.
