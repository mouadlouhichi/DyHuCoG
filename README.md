# DyHuCoG — thesis reproducibility

Dynamic Hypergraph Cooperative Game for Preference-aware Recommendation. The implementations below preserve the experimental revisions used in the thesis; the training and list-construction protocols are separate.

## Run

```bash
git clone -b thesis-reproducibility https://github.com/mouadlouhichi/DyHuCoG.git
cd DyHuCoG
```

**Reference benchmark (MovieLens-1M / Amazon-Book).** Python 3.11, Modal CLI, A10. The launcher downloads and checks the original datasets/assignments. Use the same run ID at every stage.

```bash
cd reference
python -m pip install modal
modal run scripts/stage_c_preflight_modal.py --dataset ml1m --stage baseline_check
modal run scripts/stage_c_preflight_modal.py --dataset ml1m --stage preflight
modal run scripts/stage_c_preflight_modal.py --dataset ml1m --stage diagnostic --output diagnostic.json
modal run scripts/stage_c_preflight_modal.py --dataset ml1m --stage validation120 --output validation120.json
# After reviewing validation and budget: supply hashes from the completed reports.
modal run scripts/stage_c_preflight_modal.py --dataset ml1m --stage campaign \
  --review "Approved validation" --diagnostic-sha "$DIAGNOSTIC_SHA" \
  --validation-sha "$VALIDATION_SHA"
```

Use `--dataset amazon` for Amazon-Book. Budget ceilings: 20 GPU-hours (ML-1M), 40 (Amazon); not a runtime guarantee. Other development screens have their original Python launchers in `reference/scripts/`.

**Independent loss weighting.** Run each snapshot in its own environment (ML-1M Python 3.13/T4, Amazon Python 3.11/L4); install its `requirements-reference.txt`, plus system g++, libarchive and unrar for Amazon. Use absolute paths. Obtain [ML-1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip), the [IHGCL assignments](https://github.com/wangyu0627/IHGCL/tree/e99132f3de5a279567d6985ea5357fb10b80a0bb/data/movielens-1m) (train.txt/test.txt) and [Amazon archive](https://github.com/akaxlh/HCCF/blob/main/Data/amazon.rar); the original loaders verify SHA-256.

```bash
cd ml1m-loss
python -m pip install -r requirements-reference.txt
python run_loss.py --smoke
python run_loss.py /data/ml-1m.zip /data/ihgcl /runs/ml1m-loss /runs/optional-primary
```

```bash
cd ../amazon-loss
python -m pip install -r requirements-reference.txt
export DYHUCOG_GATE_SOLVER=isolated_lbfgsb DYHUCOG_LIGHTGCL_SVD=isolated_arpack
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
python run_loss.py --smoke
python run_loss.py /data/amazon.rar /runs/validated-amazon-base /runs/amazon-loss /runs/optional-primary
```

Amazon requires a validated L4 environment receipt and 40-epoch diagnostic receipts (`l4_environment.json`, `diagnostic/{declaration,summary,frozen_config}.json`) from the matching revision. The original final execution was on Modal L4; the archived Modal hardware record reproduces the original environment SHA-256 exactly. The recovered original environment and diagnostic files are in `results/amazon-l4/`. Use that directory as the base input for a new fit under a compatible environment. The original diagnostic files are available in `results/amazon-l4/diagnostic/` (all three match the historical hashes). The separately stored `later-validation/` receipts reflect a newer L4 environment, not the original run. Revalidate before a fresh run; do not use them for historical resume. Optional primary receipts avoid refitting Uniform; use a nonexistent path to refit. Use new output paths, not the old result directories. The Amazon archive audit is reproducible without training: from `amazon-loss/`, run `python verify_archive.py /path/to/amazon_loss_confirm_v1_results.zip`. All 30 fit hashes, user-aligned means and paired statistical contrasts match. Both loss studies use five seeds (42–46), 120 epochs, fixed six-method comparisons. Recorded fit + evaluation time: ML-1M ~2.0 h; Amazon ~6.6 h, excluding setup/tuning.

**List construction (validation only).** Python with PyTorch; install `slate/requirements.txt`. The original frozen V17 policy and archived checkpoints/locks are required for historical replay and replication. Use absolute paths.

```bash
cd ../slate
python -m pip install -r requirements.txt
python -m tools.slate_reranking_v17 --self-test
python replications/replay_v17.py --repo /archive/dyhucog-new --data /data/ihgcl-ml1m \
  --run /archive/v4/seed_7521 --v9 /archive/v9 --out /runs/v17-replay
python replications/replay_v17.py --repo /archive/dyhucog-new --data /data/ihgcl-ml1m \
  --policy "$(pwd)/../results/v17/replay/policy.json" --out /runs/r56 --mode confirm
python replications/run_r80.py --data /data/ihgcl-ml1m \
  --clean-archive /archive/v17 --out /runs/r80
```

Eight-hour default per-invocation CPU budget; actual time depends on hardware/checkpoint reuse. The recovered V17 policy, metadata, original replay report and replication summaries are in `results/v17/`; the policy matches all 60 source hashes. R56 can use the recovered policy/report directly. Both original V17 arrays have been recovered and checked (72/72 NDCG means match exactly; see `results/v17/array_audit.json`). The arrays are retained separately to avoid distributing user-level records and keep the repository small. Extract the two files to a local directory, verify with `python replications/verify_v17_arrays.py /path/to/arrays`, then copy them alongside the recovered metadata in a local archive before running R80; original V4 checkpoints remain necessary for a new historical replay. R80 checks their identity. R56 uses split 20263121, R80 split 20264211. Both are validation replications, not test or native-training evidence.

## Results and provenance

Compact original seed-level summaries are in `results/`. Reference: [051b4dcb](https://github.com/mouadlouhichi/DyHuCoG-18-12/commit/051b4dcb00c2136da629fc17f557e11c9c1e5672). Loss weighting: [c6c20e3b](https://github.com/mouadlouhichi/DyHuCoG-18-12/commit/c6c20e3b0162f27eac4db969ab14fc5d65bfaf78) and [e7d7ab13](https://github.com/mouadlouhichi/DyHuCoG-18-12/commit/e7d7ab13b20b45313b7296da3fae51af066cc3e6). V17: `luigi-saas/dyhucog-new@98904b62bc8265a9e9b38530f2d7e4e7e80268d6`. Historical loss runners use a SHA-256 source lock instead of the old Git HEAD; R56/R80 use the vendored V17 source. The R80 clean-only adapter extracts the original statistical/quality helpers, omitting unrelated dropout experiments. No data or model checkpoints are distributed. Original published benchmark and subsequent controlled evaluations should not be conflated.

## Citation

M. Louhichi, R. Nesmaoui, and M. Lazaar, “DyHuCoG: A Dynamic Hypergraph Cooperative Game for Preference-aware Recommendation,” *International Journal of Intelligent Engineering and Systems*, vol. 19, no. 2, 2026. [doi:10.22266/ijies2026.0228.54](https://doi.org/10.22266/ijies2026.0228.54).
