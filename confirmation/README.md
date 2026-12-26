# Prespecified loss-weighting replication

This is a new confirmation, not a reproduction of the original paper. It uses the
already studied MovieLens corpus with a single newly reserved partition. The old
assignment files are needed only to reconstruct the identical eligible population.
The historical training code and the loss-only settings remain unchanged.

On a Linux GPU machine (Python 3.11, C++ compiler and CUDA-compatible driver):

```sh
python -m pip install -r ml1m-loss/requirements-reference.txt
python confirmation/confirm_loss.py --data /path/ml-1m.zip --assignments /path/assignments --output /persistent/confirm --seed 7201
```

Run once for each seed 7201–7208, sequentially on one GPU or concurrently on
separate GPUs with persistent output. Use the same output directory and one job
per seed. Repeating a seed resumes its own checkpoints. First run one seed to
verify the environment. Do not change the recipe after viewing results.
Only after all fits are complete:

```sh
python confirmation/confirm_loss.py --data /path/ml-1m.zip --assignments /path/assignments --output /persistent/confirm --aggregate
```

The fixed permutation replays the treatment's delivered weight values within
each active user support after EMA. It tests placement relative to exactly
matched weight strength, not an independently adapting alternative game.
Report both paired NDCG comparisons, all ancillary metrics and every seed.
Two-sided exact sign-flip tests (assuming independent symmetric paired seed
differences) are Holm adjusted; the +0.002 mean target is separate. Eight seeds
allow a nonzero two-sided exact test below 0.05 even after two comparisons.
The corpus was previously studied; the result does not establish external
dataset generalization or superiority to Banzhaf or attention.

Estimated A10 time: 1.5–2.5 hours total, or 30–60 minutes with four GPUs.
CPU checks of partition, permutation and statistics pass; full GPU execution
is pending. No results are claimed.
