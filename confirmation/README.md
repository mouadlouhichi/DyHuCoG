# Reviewer confirmation (prospectively fixed)

This branch adds two targeted evaluations. No test-selected configurations or
new tuning are permitted. Report every seed and all outcomes, including null
or negative effects. Existing results and the main reproduction branch remain
unchanged.

## MovieLens: isolate loss weighting and propagation
On a Mac with Modal installed, from the repository root:

```sh
modal run confirmation/ml1m_modal.py --stage fit --seed 7201
modal run confirmation/ml1m_modal.py --stage fit
modal run confirmation/ml1m_modal.py --stage aggregate
```

The first command is a full frozen seed, not a test screen; it does not score
the test partition. The second runs remaining seeds with up to four A10s and
skips completed fits. The third scores only when all 40 fits are present.
The source is the pinned ML-1M loss implementation; the single fixed partition
is newly reserved from the previously studied eligible corpus, not an external
dataset or proof that none of its interactions were previously observed.

Five arms, eight paired seeds (7201–7208): uniform, loss-only Shapley and matched
shuffle, graph-only Shapley and matched shuffle. The uniform fit is shared since
all weights are one in either route. Shuffles replay each treatment's actual
post-EMA weight values within each active user's support using fixed priorities.
They test credit placement at exactly matched weight strength, not independently
adapting alternative games. Four primary paired NDCG contrasts use two-sided
exact sign-flip tests with Holm correction; the +0.002 mean target is separate.
Recall, coverage, diversity, context and fit time are recorded. No Banzhaf or
attention superiority claim follows from this experiment. Estimated 2.5–4
A10 GPU hours, or 45–90 minutes in parallel; CPU tests pass, GPU run pending.

## Amazon: final matched-budget original baseline comparison
The archived baseline check, preflight, diagnostic, 120-epoch validation are
already verified. The original frozen settings and 70/10/20 data are mandatory.
Six original baseline models (MF, NCF, LightGCN, RecDCL, HCCF, HPCF) and three
native modes (joint Shapley, uniform, attention), five seeds 42–46, 120 epochs.
No additional search. Native LR is shared; each external uses its original
validation-selected grid point. Attention is a native variant, not a claim of
Shapley improvement. The run is not the full historical 22-arm campaign.

Set the original source checkout (contains dyhucog/) or reconstruct the source
from the bundled **49 verified files** plus the exact original training.py:

```sh
unzip confirmation/amazon_source_base.zip -d /tmp/amazon-v2-exact
cp /path/to/original/training.py /tmp/amazon-v2-exact/dyhucog/native/training.py
export DYHUCOG_AMAZON_SOURCE=/tmp/amazon-v2-exact
python confirmation/amazon_campaign.py --source "$DYHUCOG_AMAZON_SOURCE" --verify-source
```

Do not launch if the source verification fails. Once verified:

```sh
modal run confirmation/amazon_modal.py --stage fit
modal run confirmation/amazon_modal.py --stage aggregate
```

The launcher verifies all 50 files locally, checks the recovered receipts and
frozen settings on the existing Stage C volume, and stores the targeted results
in a new persistent directory; no writes to original validation records. One
worker per seed, up to four A10s; resume the same command after interruption.
Expected 5.8 A10 GPU hours including reserve, or 1.5–2.5 hours wall time.
The original training.py remains a prerequisite; no GPU run has been performed.

For both scripts, an identical run ID resumes completed fits. Do not run two
launchers for the same run ID simultaneously. A new recipe requires a new ID.

### L4 or Lightning Studio

The final comparison may use A10, L4 or T4. Choose the same GPU type for all 45
fits. Validation receipts remain the original A10 measurements; runtime
comparisons with them must identify the hardware difference. The new run
specification records the requested GPU type and each fit records its actual
device. The default Modal run identifier now includes the GPU type and v3:
do not switch an already-started v1 or v2 run to this runner.

On Modal, after source reconstruction:

```sh
export DYHUCOG_AMAZON_GPU=L4
modal run confirmation/amazon_modal.py --stage fit --seed 42
modal run confirmation/amazon_modal.py --stage fit
modal run confirmation/amazon_modal.py --stage aggregate
```

For Lightning, transfer only the existing Amazon validation evidence ZIP
(original unmodified receipts), the exact training.py and the pinned
amazon.rar (14.6 MiB). On your Mac, download the dataset if needed:

```sh
modal volume get dyhucog-stage-c-preflight-v1 /archives/amazon.rar ./amazon.rar
```

In the Lightning Studio terminal, check `nvidia-smi`, use a Python 3.11
environment with g++ and libarchive available, install:

```sh
python -m pip install 'tensorflow[and-cuda]==2.18.0' numpy==1.26.4 scipy==1.15.3 libarchive-c==5.3 pandas==2.2.3 threadpoolctl==3.6.0 psutil==7.0.0
```

From the repository root with the three transferred files available there:

```sh
unzip -o confirmation/amazon_source_base.zip -d ./amazon-v2-exact
cp amazon-v2-training.py ./amazon-v2-exact/dyhucog/native/training.py
unzip -o amazon-stage-c-v2-evidence.zip -d ./amazon-receipts
export DYHUCOG_GATE_SOLVER=isolated_lbfgsb DYHUCOG_LIGHTGCL_SVD=isolated_arpack
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python confirmation/amazon_campaign.py --source ./amazon-v2-exact --receipts ./amazon-receipts/amazon-stage-c-v2-recovered/amazon --data ./amazon.rar --gpu L4 --verify-inputs
```

Then run one seed first on the L4 Studio, using a persistent output directory:

```sh
for seed in 42 43 44 45 46; do
  python -u confirmation/amazon_campaign.py --source ./amazon-v2-exact --receipts ./amazon-receipts/amazon-stage-c-v2-recovered/amazon --data ./amazon.rar --output ./amazon-targeted-v2-l4 --gpu L4 --seed "$seed" || break
done
python confirmation/amazon_campaign.py --source ./amazon-v2-exact --receipts ./amazon-receipts/amazon-stage-c-v2-recovered/amazon --output ./amazon-targeted-v2-l4 --gpu L4 --aggregate
```

Repeat the loop to resume; completed arms are reused. Parallel workers may
run distinct seeds using the same shared persistent output directory, but
never two workers for the same seed. If outputs are on different machines,
copy the completed seed directories into the same run directory for aggregation.
Expected L4 time is an unprofiled estimate of 5–8 GPU hours, or 2–3 hours with
four workers. The GPU execution must be checked on the first seed.

### Kaggle T4

For a Kaggle T4 notebook, attach a private dataset with exactly:
`amazon-stage-c-v2-evidence.zip`, `amazon-v2-training.py`, `amazon.rar`.
Enable a T4 accelerator and Internet for cloning and installing the pinned
dependencies above (Python 3.11/3.12). No new tuning or dataset download from
an uncontrolled mirror is needed. From the notebook terminal or a bash cell:

```sh
cd /kaggle/working
git clone -b experiment/reviewer-confirmation https://github.com/mouadlouhichi/DyHuCoG.git
python -m venv /kaggle/working/amazon-env
/kaggle/working/amazon-env/bin/python -m pip install 'tensorflow[and-cuda]==2.18.0' numpy==1.26.4 scipy==1.15.3 libarchive-c==5.3 pandas==2.2.3 threadpoolctl==3.6.0 psutil==7.0.0
```

Substitute your actual Kaggle dataset directory for the input path:

```sh
cd /kaggle/working/DyHuCoG
/kaggle/working/amazon-env/bin/python -u confirmation/amazon_kaggle.py --inputs /kaggle/input/dyhucog-amazon-v2 --verify-only
/kaggle/working/amazon-env/bin/python -u confirmation/amazon_kaggle.py --inputs /kaggle/input/dyhucog-amazon-v2 --devices 0 --seeds 42
/kaggle/working/amazon-env/bin/python -u confirmation/amazon_kaggle.py --inputs /kaggle/input/dyhucog-amazon-v2 --devices 0 --seeds 43 44 45 46
```

Two T4 devices can be used with `--devices 0,1` if at least 28 GiB host RAM
is available. This conservative guard reflects recorded host allocations;
successful two-worker execution is not guaranteed. Each seed uses exactly one
GPU, and all seeds use the same T4 recipe. Prefer one GPU if memory is tight.
Keep `/kaggle/working/amazon-targeted-v3-t4` (including checkpoints).
On a new Kaggle session attach the saved notebook output and pass
`--resume /kaggle/input/previous-output/amazon-targeted-v3-t4` once. Never
overwrite an existing run folder with a different code revision. The runner
aggregates automatically when all five seed manifests exist, or use
`--aggregate` explicitly. Check available session duration and quota before
starting; plan 7–12 GPU hours total for one T4, unmeasured. Two T4s may take
4.5–7.5 hours wall time if resources allow. Transfer the full output directory
before the session ends.
