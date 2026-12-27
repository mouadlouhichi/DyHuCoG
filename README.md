# DyHuCoG

Dynamic Hypergraph Cooperative Game for Preference-aware Recommendation.

## Reproduce the thesis experiments

```bash
git clone https://github.com/mouadlouhichi/DyHuCoG.git
cd DyHuCoG
```

The repository contains the original implementations and aggregate results for three core studies:

| Study | Dataset | Expected compute time |
|---|---|---|
| Controlled benchmark and ablations | ML-1M, Amazon-Book | A10 budget ceilings: 20 h, 40 h |
| Five-seed Shapley loss weighting | ML-1M, Amazon-Book | Recorded fit + evaluation: ~2 h, ~6.6 h |
| Frozen Shapley list construction | ML-1M validation | CPU: up to 8 h per invocation (budget) |

### 1. Controlled benchmark

Install Python 3.11 and the Modal CLI. Datasets and assignments are downloaded automatically.

```bash
python -m pip install modal
python run.py reference --dataset ml1m
# Review the validation and cost reports in runs/reference/, then:
python run.py reference --dataset ml1m --review "Validation reviewed"
```

Use `--dataset amazon` for Amazon-Book. Repeat a command with the same run ID to resume.

The root Dockerfile describes the reference Python 3.11 environment. Build it
with `docker build -t dyhucog .`, then mount the checkout and inputs when running
with compatible NVIDIA container support. It is an equivalent environment
specification, not an independently validated image.

### 2. Independent Shapley training contribution

Use separate Linux GPU environments: Python 3.13/T4 for MovieLens, Python 3.11/L4 for Amazon. Install g++, libarchive and unrar (Amazon). Download [MovieLens-1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip), and [Amazon-Book](https://github.com/akaxlh/HCCF/blob/main/Data/amazon.rar). Obtain the fixed MovieLens train/test assignment files using the source and integrity checks specified in the [reference data preparation script](reference/scripts/stage_c_preflight_modal.py) (place them in `/data/assignments`).

```bash
python -m pip install -r ml1m-loss/requirements-reference.txt
python run.py loss --dataset ml1m --smoke
python run.py loss --dataset ml1m --data /data/ml-1m.zip --assignments /data/assignments
```

```bash
# In a separate GPU environment:
python -m pip install -r amazon-loss/requirements-reference.txt
python run.py loss --dataset amazon --smoke
python run.py loss --dataset amazon --data /data/amazon.rar
```

The Amazon study uses the original validation settings in `results/amazon-l4/`. Both studies use five paired seeds and 120 epochs.

### 3. Shapley list construction

```bash
python -m pip install -r slate/requirements.txt
python run.py slate --data /data/movielens
```

Use a directory containing the MovieLens-1M archive `ml-1m.zip` (downloaded automatically if absent). This reproduces the frozen-policy validation replication (R56).

### 4. Reviewer confirmations

All launchers are on the default `main` branch. See
[confirmation/README.md](confirmation/README.md) for the eight-seed
MovieLens route comparison and the five-seed Amazon comparison:
persistent outputs, data and validation-receipt prerequisites, environment
setup and aggregation. The exact original Amazon source is included as a
verified 49-file archive plus its original training module.

## Results

See `results/` for benchmark, loss-weighting and list-construction statistics. Datasets and model checkpoints are kept outside the repository. The controlled studies follow the protocols provided with their results.

## Citation

M. Louhichi, R. Nesmaoui, and M. Lazaar, “DyHuCoG: A Dynamic Hypergraph Cooperative Game for Preference-aware Recommendation,” *International Journal of Intelligent Engineering and Systems*, vol. 19, no. 2, 2026. [doi:10.22266/ijies2026.0228.54](https://doi.org/10.22266/ijies2026.0228.54).
