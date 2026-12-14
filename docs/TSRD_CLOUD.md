# TSRD cloud experiments

## Targets and score definitions

Keep three results separate:

1. **4/64-band scheduling:** maximize global interception recall without changing the receiver budget.
2. **Wider-band scheduling:** test whether 32/64-band global interception recall reaches 90% across independent test recordings.
3. **Pulse deinterleaving:** target 0.90 V-measure on the publisher's test split. This is a separate clustering task and needs raw labelled PDWs, not the occupancy grids below.

For scheduling, recall is detected occupied band-time cells divided by all occupied band-time cells. The oracle ceiling is the sum of the best legal contiguous window in each slot, divided by all occupied cells, assuming perfect future knowledge and detection. On the one bundled validation recording, the 4/64 ceiling is **43.03%**, the 16/64 ceiling is **65.52%**, and the 32/64 ceiling is **100%**. One seed of the existing untrained Thompson policy measured **37.33%** at 4/64 and **90.85%** at 32/64. These are a feasibility check on one historical validation file, not a full-dataset result.

The existing `docs/validation/tsrd` archive uses one validation recording from revision `68a07b0e0189c5b4ec748c4b66dedfe26f8f1c51`. The publisher has since announced a seed-generation fix. The full experiment pins revision `112dd8866f5dff5b015438c26227f7fe152e54d1` in `params.yaml`; do not combine results from the two revisions. The current [publisher card](https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset) lists 6,000 pulse trains and 213 GB total, rather than relying on an earlier 72 GB estimate. Dataset access is gated by the publisher.

## Implemented comparison

`research/tsrd/prepare.py` streams each authorized stare-mode HDF5 in two bounded passes and stores a 240 × 64 Boolean occupancy grid. It does not put raw PDWs or emitter labels in the grid. Each grid has a source hash, split, pulse count, geometry and artifact hash in `manifest.json`. Zero-pulse training recordings are retained. `fetch_prepare.py` downloads one source recording at a time and checkpoints the manifest after each conversion. By default it removes the local HDF5 after successful processing, bounding worker disk to the largest recording plus compact outputs. `--raw-out` copies each labelled HDF5 to a private Cloud Storage mount before removing local staging; this supports the deinterleaving task without accumulating all raw files on the worker disk.

`train_eval.py` compares vanilla Thompson, fixed sweep and a Thompson policy initialized with a frequency prior learned only from training recordings. It selects prior strength on independent validation recordings, then opens test grids. It reports each receiver width, the per-recording oracle ceiling, paired test recall against Thompson, and a bootstrap interval across independent recordings. Receiver seeds are averaged within a recording before confidence intervals are calculated.

`rl.py` trains DQN or PPO from selected-window detections, belief estimates, recency and previous-window geometry. Its training reward is available from receiver detections and retuning cost. A checkpoint is selected by validation recall, then the test split is evaluated once against Thompson and fixed sweep under identical modeled detector draws. The RL code is an experiment harness; no full-dataset RL score exists until cloud jobs finish.

`deinterleave_baselines.py` compares MiniBatchKMeans, Gaussian mixtures, HDBSCAN and DBSCAN on labelled raw-PDW files. It samples pulses without looking at their labels when fitting clusters, assigns all pulses to the sampled centres, selects the candidate on validation recordings and reports the independent test-recording V-measure. This is an **approximate clustering baseline**, not the publisher's exact HDBSCAN algorithm. Its full-dataset score is unknown.

As a local diagnostic on the **single bundled historical validation recording** (648,034 pulses, 10,000 unlabelled fit pulses), this implementation measured V-measure **0.536** for KMeans-16, **0.468** for KMeans-32, **0.408** for KMeans-64 and **0.491** for diagonal GMM-32. These were exploratory comparisons on an old validation file. They are not independent test scores, do not establish a selected final model and cannot be compared directly with a full-test target of 0.90.

These scheduling experiments use a modeled receiver over publisher pulse occupancy. They do not measure hardware RF accuracy or the publisher's deinterleaving V-measure. The publisher's [reference challenge](https://github.com/alan-turing-institute/turing-deinterleaving-challenge) reports HDBSCAN V-measure **0.538** on stare-mode test data. A 0.90 deinterleaving claim requires a separate raw-PDW training and test run with the publisher's scoring protocol.

## Google Cloud deployment and free-tier limit

The chosen design uses [Vertex AI CustomJobs](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/training/configure-compute), a private Cloud Storage bucket mounted at `/gcs/<bucket>`, a CPU preparation worker and a one-GPU NVIDIA T4 worker (`n1-standard-4`) for DQN/PPO. `deploy/gcp/Dockerfile` installs a CUDA-enabled PyTorch wheel. `deploy/gcp/job_config.py` renders the Vertex job spec without making API calls; `--submit` creates the billable job. The GPU job requires CUDA to be visible and errors if it silently falls back to CPU. The Hugging Face token is read from Google Secret Manager through the job service account; only the secret resource name appears in the job config. The dataset, raw labels and reports stay in a private bucket. The repository's Azure ML job examples remain an alternative.

**The requested free-only Google Cloud account cannot execute this GPU training.** [Google's Free Trial rules](https://docs.cloud.google.com/free/docs/free-cloud-features) prohibit adding GPUs and requesting quota increases while the account is non-billable. For accounts opened or upgraded on or after November 16, 2026, the $300 credit also cannot pay for Vertex AI services. [Quota requests](https://docs.cloud.google.com/docs/quotas/view-manage) require a paid billing account, and even an upgrade does not guarantee a nonzero GPU quota. Do not invoke `--submit`, create Cloud Build resources or download the gated data while the requirement is **free only**. No Google Cloud run has been started.

## Run sequence

1. Once an eligible billing account and quota exist, accept the publisher's Hugging Face terms and grant the Vertex job service account `secretmanager.versions.access` only on `hf-tsrd-read-token` and object read/write only on the private experiment bucket. Confirm the project, region, quota and spending limit before creating anything billable. GPU price and availability vary by region; `us-central1` is only the config generator's default, **not a verified cheapest region**.
2. Build the image from the repository root with `gcloud builds submit --config deploy/gcp/cloudbuild.yaml --substitutions _IMAGE_URI=<region>-docker.pkg.dev/<project>/<repository>/aams-tsrd:<git-sha> .`. Create separate `pilot-8` and `full` prefixes. Render the CPU prepare job with `python deploy/gcp/job_config.py --stage prepare --project <project> --region <region> --bucket <private-bucket> --image <image-uri> --prefix aams-x/tsrd/pilot-8 --revision <pinned-sha> --pilot-limit-per-split 8 --secret-resource projects/<project>/secrets/hf-tsrd-read-token/versions/latest --out prepare.json`. Review `prepare.json`; only then add `--submit` to create the job. The full stare split contains 2,500 train, 250 validation and 250 test recordings. Keep pilot outputs separate and labelled.
3. After preparation completes, render and submit CPU `prior` and `cluster` jobs and NVIDIA T4 `rl` jobs for `{dqn, ppo} × {4, 32}` using the same project, bucket, image, prefix and revision. `job_config.py --help` lists stage options. The cluster job reads the private raw output; other jobs read compact grids. Preserve outputs from unsuccessful experiments too.
4. Compare the **independent test-recording mean** and paired differences, oracle ceiling, training revision, source hashes, receiver geometry and costs. A 90% target is met only when the full test split reaches at least 0.90 on its stated metric; a pilot or one validation recording does not count. Do not run the full download in the always-on demo Container App.

## DVC and storage

`dvc.yaml` defines the compact-grid preparation and prior-evaluation lineage. `.dvc` is initialized, and `params.yaml` pins the publisher revision, geometry and evaluation seed count. Configure a **private** Google Cloud Storage remote only after a project and bucket are approved:

```sh
python -m pip install 'dvc[gs]>=3.60,<4'
dvc remote add -d tsrd gs://<private-bucket>/aams-x/tsrd/dvc
```

Use Application Default Credentials or the Vertex job service account for the remote. Put any account-specific credential settings in `.dvc/config.local`, which DVC ignores. Run `dvc repro` on a cloud worker with gated source access; `dvc push` stores the compact grids and reports in Cloud Storage. Commit `dvc.lock`, `params.yaml` and source code, not raw HDF5 files. The separate raw output is for labelled deinterleaving and must not be exposed through the demo app or a public DVC remote.

Current operational blockers: the user requires free-only Google Cloud, which cannot supply the requested NVIDIA GPU; no authenticated Google Cloud project, bucket or quota is available in this environment; publisher-approved gated access and `HF_TOKEN` have not been verified. The local C: drive has less than 250 MB free. Therefore no full-data training job has been submitted and no full test score is claimed.
