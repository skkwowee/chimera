# Chimera 09 · Frozen motion replication

This package reproduces the 23-series expansion comparison from cached inputs. It includes the 52-demo training cache and frozen weights, prior replay caches for verifying the checkpoints, the separate replication inputs, and all 90 checkpoint files used by the evaluation. It excludes unrelated experiments, raw demos and historical validation sets.

Extract to an empty directory. Run the following from the directory containing this README. The reference environment used Python 3.12, NumPy 2.4.4, pandas 3.0.1 and PyTorch 2.11.0 on CPU in Ubuntu. No GPU or network is needed once these packages are available.

```sh
sha256sum -c manifest.sha256
python studies/chimera09/replication.py
python studies/chimera09/sensitivity.py
python studies/chimera09/portable_check.py
python outputs/chimera09/portable/portable.py outputs/chimera09/portable/example.npz
```

For a separate training check, run the command below. It uses only the 52 archived training demos, fits all 15 seeds for each of the two main models, and compares every resulting weight with its frozen counterpart. Exact equality can depend on platform and package versions.

```sh
python studies/chimera09/refit.py
```

The comparison planned in studies/chimera09/replication_plan.md evaluates five groups of three models. Within each group, average probabilities, compute squared errors for the binary outcome, average within each series, then give each series and each group equal weight. Lower Brier is better. In outputs/chimera09/replication/results.csv the main row should show 14,086 windows across 23 series, 19 wins and a .001608 improvement from .161483 to .159875. The portable predictor instead averages all 15 probabilities first. Its average score is .159397. These estimates use the same matches.

The 23 series had previously been used for a separate replay task. They are new to the expansion study, with potential team and event overlap. Do not treat overlapping windows as independent observations. See replication/results.csv for sparse and complete-horizon checks. The archive stress test excluding both event and map did not confirm a universal improvement on new maps.

The optional extraction and raw-label audit scripts are included for provenance and require the original local archive tree, neighboring project manifests and PyArrow. These steps are unnecessary to replay predictions or refit models. Extracting this package into the original repository could overwrite results there. Use a fresh directory.
