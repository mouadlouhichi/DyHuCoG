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
