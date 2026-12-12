# Chimera 08 — Does multi-map supervision transfer?

**Keep the Mirage baseline for now.** On StarSeries Fall 2026 the four-map ensemble lost both series to both Mirage ensembles. The effect was small and Vitality played in both series. This test does not establish a general ranking.

## Separate tournament test

We used all six available maps from series 2398107 and 2398108, unseen in the expansion experiments. The team expansion target is a rise of more than 100 units in average pairwise separation over five seconds. Brier is mean squared probability error, lower is better. Windows are averaged within each series, then series receive equal weight.

| Deep Sets training set | All 3,244 windows | Seconds 12–30 | Cache and Anubis | Full horizon |
|---|---:|---:|---:|---:|
| Original 10 Mirage demos | .160252 | .170697 | .158815 | .160381 |
| 22 Mirage demos | .160084 | .170420 | .158208 | .160327 |
| 52 demos across four maps | .160895 | .171156 | .158264 | .161068 |

The four-map ensemble beat the 22-demo model on Cache only. It lost on Inferno, Anubis and Mirage. Excluding the 17 windows ending early did not change the overall ranking. On the two maps absent from training the difference was just .000056. The previously used Budapest set was excluded throughout.

## Archived event checks

Retraining both new ensembles while excluding one tournament at a time yielded the following results. Each event counts equally after averaging its series. ESL Pro League Season 23 Stage 2 and Finals share one fold. Teams can recur. These 30,158 windows have been studied before.

| Evaluation | Mirage training | Multi-map training | Events favoring multi-map |
|---|---:|---:|---:|
| All | .152958 | .151261 | 7/10 |
| Mirage | .161017 | .163679 | 0/4 |
| Other maps | .150816 | .147538 | 9/9 |

The mean overall reduction of .001697 has a descriptive 95% paired event bootstrap range of −.000008 to .003309 (20,000 draws, seed 808). Folds share training data and some tournaments have only one series. The two training pools differ in size and composition, so the experiment cannot isolate map diversity alone.

An exploratory rule used the multi-map ensemble on Inferno, Dust2 and Ancient and the 22-demo model elsewhere. The map list was fixed across folds, even when a fold lacked training examples of a specific map. The rule improved the archive score to .150513 but scored .160237 at StarSeries, behind Mirage-only. It was chosen after seeing scores. Test a fixed rule on fresh series from multiple tournaments before adoption.

## Reproduce

Extract Chimera-08.zip into a fresh directory and run from its root with Python, torch 2.11.0, pandas 3.0.1 and numpy 2.4.4.

```sh
sha256sum -c manifest.sha256
python studies/chimera08/experiment.py
python studies/chimera08/audit.py
```

The bundle includes cached inputs, three original checkpoints, six new full-fit checkpoints, predictions and diagnostics under outputs/chimera08. The run uses CPU and trains 60 fold models plus six final models. Each uses 240 AdamW updates, batch size 192, learning rate .003, equal series sampling and the original pair encoder. Probabilities average seeds 17, 41 and 83. The archive spans 48 series across Mirage, Dust2, Inferno and Ancient. Source hashes, tick/side alignment and expansion labels were checked when creating the archive cache. The original ensemble reproduced archived held-out predictions within tolerance. Two complete runs gave identical prediction file hashes. The audit also checks player-order reversal against saved predictions.

Optional raw rebuild uses the repository's StarSeries parsed-v2 files with pyarrow and extract.py. It samples nine XY frames at 2 Hz, every two seconds from 4 through 30 seconds after freeze end, holding the forecast roster fixed and carrying the last live sample through departures or round end. The archive uses earlier extraction and eligibility conventions. To rebuild archive.npy and archive.csv from scratch, run experiment.py without the cached archive files and with Chimera 06 extracted in outputs/chimera07/prior.
