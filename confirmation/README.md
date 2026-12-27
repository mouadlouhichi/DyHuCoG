# Reviewer confirmations

Use the `main` branch, from the repository root. These launchers preserve the
original scientific implementations, splits, frozen settings and seed schedules.
Data and original validation receipts are external inputs; no new tuning on
test data is permitted.

## MovieLens-1M: separate loss and graph placement

Use the existing Modal Stage C volume (`dyhucog-stage-c-preflight-v1`) with its
pinned MovieLens archive and assignment files. If it does not exist, prepare
the reference evaluation as described in the root README. Install the Modal CLI
and authenticate locally. From the repository root:

```sh
modal run --detach confirmation/ml1m_modal.py --stage fit
modal run confirmation/ml1m_modal.py --stage aggregate
```

The fit command covers seeds 7201–7208, up to four A10 workers. An individual
seed may be submitted with `--seed 7201`. Repeat the same run ID to resume;
aggregate only after all 40 fits have completed. Retain the persistent volume.
For independently submitted calls, `modal deploy confirmation/ml1m_modal.py`
exposes the worker in the deployed app. Do not run duplicate workers for a seed.

The five arms are uniform, loss Shapley and matched shuffle, graph Shapley and
matched shuffle. Shuffles preserve each active user's post-EMA weight values,
not just the expected dispersion. Primary comparisons use two-sided exact
sign-flip tests with Holm correction. The newly reserved partition uses the
same eligible corpus, not an external dataset. The original volume stores the
run under `/data/confirmation/ml1m-route-confirm-v2`. Default aggregation writes
`ml1m_route_confirm_v2.json`.

## Amazon-Book: original nine-arm comparison

Five paired seeds (42–46), 120 epochs, original 70/10/20 partition, six external
baselines and three native weight sources. The original validation receipts
and shared native learning rate are mandatory. This is a targeted comparison,
not the full historical 22-arm campaign.

The exact source is recovered from `amazon_source_base.zip` (49 modules) and
`amazon-v2-training.py` (the remaining original module). The launcher verifies
all 50 Python source files against `amazon_lock.json`; the scientific campaign
runner is unchanged. Supply the pinned original dataset and recovered diagnostic
and validation evidence; the launcher checks their digests and declarations.

### Linux terminal with one or two T4 GPUs

In a dedicated Python 3.11 environment, install g++, libarchive and the pinned
reference dependencies. For example:

```sh
python3.11 -m venv .venv-amazon
source .venv-amazon/bin/activate
python -m pip install -r reference/requirements-reference.txt
```

Put the original `amazon.rar` (or byte-identical `amazon.rar.bin`) and
`amazon-stage-c-v2-evidence.zip` (or its extracted receipt tree) in INPUTS.
The original source is already included in the repository; do not supply an
alternate training module. Set INPUTS, WORK and OUTPUT to accessible directories,
with OUTPUT on persistent storage.

```sh
python confirmation/amazon_kaggle.py --inputs INPUTS --work WORK --verify-only
python confirmation/amazon_kaggle.py --inputs INPUTS --work WORK --output OUTPUT --devices 0,1
```

Use `--devices 0` for a single T4 or when the 28 GiB available host RAM guard
rejects two workers. The launcher sets the verified source parent in the worker
environment so isolated numerical subprocess imports resolve the same code.
It verifies the original data, source and receipts before launch.
Use `--seeds 42` for a single-seed pilot. Resume with the same OUTPUT or pass
`--resume PREVIOUS_OUTPUT` once when creating a new output directory. Never reuse
an output with a different scientific declaration. Once all five manifests
exist, the launcher aggregates automatically; `--aggregate` explicitly regenerates
the summary without fitting. Preserve the full run directory and log. Actual wall
time depends on hardware, input preparation, and saved checkpoints.

### Modal A10, L4 or T4

Use the original Stage C volume and verified Amazon archive/receipts it contains.
The launcher reconstructs the exact source automatically; an optional
`DYHUCOG_AMAZON_SOURCE` override must pass the same 50-file lock. Choose one GPU
type for all 45 fits, retaining the corresponding run ID.

```sh
export DYHUCOG_AMAZON_GPU=A10
modal run --detach confirmation/amazon_modal.py --stage fit
modal run confirmation/amazon_modal.py --stage aggregate
```

The original scientific settings are unchanged, and the previous results
remain valid for their recorded protocol. The current wrapper updates source
staging and the subprocess environment only; a new full GPU run has not been
performed to test these wrapper changes.
