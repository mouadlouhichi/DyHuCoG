# DyHuCoG

Dynamic Hypergraph Cooperative Game for Preference-aware Recommendation.

## Reproduce the thesis experiments

```bash
git clone -b thesis-reproducibility https://github.com/mouadlouhichi/DyHuCoG.git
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

### 2. Independent Shapley training contribution

Use separate Linux GPU environments: Python 3.13/T4 for MovieLens, Python 3.11/L4 for Amazon. Install g++, libarchive and unrar (Amazon). Download [MovieLens-1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip), [IHGCL train/test assignments](https://github.com/wangyu0627/IHGCL/tree/e99132f3de5a279567d6985ea5357fb10b80a0bb/data/movielens-1m) and [Amazon-Book](https://github.com/akaxlh/HCCF/blob/main/Data/amazon.rar).

```bash
python -m pip install -r ml1m-loss/requirements-reference.txt
python run.py loss --dataset ml1m --smoke
python run.py loss --dataset ml1m --data /data/ml-1m.zip --assignments /data/ihgcl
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

## Results

See `results/` for benchmark, loss-weighting and list-construction statistics. The other experimental launchers are available in the [archived revision](https://github.com/mouadlouhichi/DyHuCoG/tree/16344c51c99abc636c0888a7520ea4a0e346cf39). Datasets and model checkpoints are kept outside the repository. The controlled studies follow the protocols provided with their results.

## Citation

M. Louhichi, R. Nesmaoui, and M. Lazaar, “DyHuCoG: A Dynamic Hypergraph Cooperative Game for Preference-aware Recommendation,” *International Journal of Intelligent Engineering and Systems*, vol. 19, no. 2, 2026. [doi:10.22266/ijies2026.0228.54](https://doi.org/10.22266/ijies2026.0228.54).
