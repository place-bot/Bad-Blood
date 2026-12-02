# Notre Dame CRC execution

Use the [training guide](../../bp_training/README.md) for data preparation, experiment definitions and evaluation. This directory provides a CRC environment installer, scheduled data preparation, a frozen source snapshot, and a single-GPU Grid Engine job. The general-access queue and resource names were verified on CRC on October 13, 2026. A queued submission is not proof that CUDA training has passed; inspect the preflight and epoch logs.

The general CRC cluster uses Grid Engine (`qsub`). `grid_engine.sh` requests `gpu@@crc_gpu`, one `gpu_card`, four `smp` CPU slots, 4 GiB `m_mem_free` per slot (16 GiB total), and a maximum of 96 hours. `gpu_binding.py` matches the scheduler's `SGE_HGR_gpu_card` device number (`gpuN` or `N`) to the NVIDIA device minor number, then binds CUDA by UUID. This handles cgroup-visible index renumbering and rejects missing, multiple or unmatched allocations. The mapping was verified in an allocated A10 session on October 26, 2026. `prepare_job.sh` uses the CPU `long` queue with four slots and a 12-hour limit. CAML uses a different workflow. [CRC quick start](https://docs.crc.nd.edu/new_user/quick_start.html), [CAML](https://docs.crc.nd.edu/resources/caml.html).

## Reproduce the CRC baseline launch

Run from a CRC login node with at least 50 GiB free in your home quota before installation/download. The source archive is about 17.3 GiB; extraction is sequential and temporary, and the approximately 5 GiB prepared arrays stay in private shared storage. Allow extra space for the CUDA environment. Do not place persistent data in login-node `/tmp`.

```bash
export BP_WORK="$HOME/bad-blood-crc"
bash deployment/crc/setup.sh
export BP_PYTHON="$BP_WORK/venv/bin/python"
module load python/3.12.15
export BP_REPO=$("$BP_PYTHON" deployment/crc/snapshot.py --work "$BP_WORK")
export BP_MANIFEST="$BP_WORK/manifests/vitaldb-development-v1.json"
export BP_RUN_ROOT="$BP_WORK/runs"
export BP_CONFIG="$BP_REPO/configs/model_v2/A_v1.json"
export BP_RUN_ID=A-20260923-r1
export BP_SEED=20260923

prepare_id=$(qsub -terse -N bp_prepare -o "$BP_WORK/logs/prepare.log" \
  -v BP_REPO,BP_PYTHON,BP_WORK "$BP_REPO/deployment/crc/prepare_job.sh")
qsub -terse -N bp_A_seed1 -hold_jid "$prepare_id" \
  -o "$BP_WORK/logs/$BP_RUN_ID.log" \
  -v BP_REPO,BP_PYTHON,BP_MANIFEST,BP_RUN_ROOT,BP_CONFIG,BP_RUN_ID,BP_SEED \
  "$BP_REPO/deployment/crc/grid_engine.sh"
```

Save the two job IDs and the exported paths in a private run ledger. Use a new run ID for a new run; existing runs cannot be overwritten. Never edit a source snapshot or its environment while a job is pending/running. `snapshot.json` records the original Git revision and SHA-256 of every copied file, including uncommitted changes; `working-tree.patch` records the tracked diff.

CRC's `qsub` wrapper rewrites the submitted script to normalize line endings. Submit a separate copy of each job script (for example under `$BP_WORK/submissions/`) instead of passing the frozen snapshot's script directly. Keep `BP_REPO` pointing to the snapshot. This preserves its recorded file hashes.

Preparation runs the V2 software tests, reuses the unchanged V1 waveform converter, preserves `data/PulseDB/split.json`, checks test/AAMI participant exclusion, hashes the source archive, and writes the manifest only after the audit succeeds. Extraction checks ZIP CRCs for the three selected members. The GPU job runs preflight before training, and fails if preparation did not produce a valid manifest. Grid Engine dependencies alone do **not** imply that the upstream job succeeded.

The baseline uses the existing A configuration: FP32, batch size 256, seed 20260923, at most 40 epochs, and early stopping after eight non-improving epochs. This launches one baseline, not the 18-run experiment campaign. Measure the first complete epoch and peak GPU memory before expanding the campaign. `environment/installed.txt` records the installed package versions; the GPU preflight records the actual driver/device-compatible runtime.

Monitor with `qstat -u "$USER"`, `qstat -j JOB_ID`, and `tail -f "$BP_WORK/logs/$BP_RUN_ID.log"`. A status of `qw` means waiting; `r` means running; training completion is recorded in `runs/RUN_ID/status.json`. `history.json` records each completed epoch and `last.pt` supports epoch-boundary resume. To resume, export `BP_RESUME=1` and include it in the `qsub -v` list while retaining the same snapshot, environment, config, seed and run ID.

## Other allocations and campaign planning

1. Obtain an allocated compute session and verify the GPU/driver, project storage and dataset permissions. Do not train on a login node.
2. Provision a working Torch 2.8 CUDA environment. Resolve/pin its actual Linux packages or container digest after the smoke check; the local Mac environment is not a CRC lockfile.
3. Prepare one immutable dataset and audited manifest. Every job must see the same absolute paths. The current wrapper uses shared storage; per-node staging needs a consistent manifest/path design before use.
4. Start with one GPU, four CPU cores and 32 GiB RAM if permitted. These are profiling defaults, not a confirmed allocation. Check worker/thread counts against the scheduler CPU allocation.
5. Run one preflight and one V1 job. Measure a full epoch including validation/checkpoints and peak device memory before estimating GPU-hours or increasing concurrency.
6. Freeze the environment and code revision, then schedule the predeclared seed/config combinations. Save scheduler logs and IDs alongside the private run ledger.

Example environment, with all paths replaced by verified account-specific values:

```bash
export BP_REPO=/project/bp/Bad-Blood
export BP_PYTHON=/project/bp/environment/bin/python
export BP_MANIFEST=/project/bp/manifests/vitaldb-development-v1.json
export BP_RUN_ROOT=/project/bp/runs
export BP_CONFIG=/project/bp/Bad-Blood/configs/model_v2/A_v1.json
export BP_RUN_ID=A-20260923-r1
export BP_SEED=20260923
bash "$BP_REPO/deployment/crc/run_job.sh"
```

Run that wrapper only inside the verified allocation or from the configured scheduler job. It performs preflight then replaces itself with the trainer, allowing termination signals to reach the training loop. It forces CUDA and never automatically submits more jobs. To resume a stopped run, retain the same environment/config/seed/run ID and set `BP_RESUME=1`; see lock recovery and epoch-boundary limitations in the training guide.

The legacy `grid_engine.template` exits with an error until copied/configured; use `grid_engine.sh` for the verified general-access resource. `condor.template` has no submission stanza until configured. Those guards remain for other allocations whose resource names and dataset-transfer rules have not been verified. Keep filled-in scripts and account paths in your private project storage.

`experiments.json` describes the initial 18 runs and optional nine attention runs. The three-run combined candidate depends on initial findings. The wrapper does not infer results, auto-select a model, tune on held-out data, or reserve unverified resources.
