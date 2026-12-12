# Chimera 07 — Budapest transfer, 12 December 2026

Keep Deep Sets for team expansion. On the 2025 Budapest Major it beat the original pretrained Transformer in six of seven series. The mean Brier reduction was 0.003271 (paired series bootstrap 95% interval 0.001458 to 0.004821). Neither broader pretraining run beat it.

| Three-seed ensemble | All | 12–30 seconds | Maps absent from 06 |
|---|---:|---:|---:|
| Deep Sets | 0.166990 | 0.177315 | 0.181316 |
| Transformer, 400 supervised updates | 0.170047 | 0.181448 | 0.184202 |
| Pretrained, 10 demos, 200 updates | 0.170261 | 0.181523 | 0.185362 |
| Pretrained, 52 demos, 1,040 updates | 0.170388 | 0.181622 | 0.185311 |
| Transformer, 200 supervised updates | 0.170691 | 0.181963 | 0.185053 |
| Pretrained, 52 demos, 200 updates | 0.170755 | 0.182126 | 0.186250 |

Brier measures squared probability error, lower is better. Each series has equal weight. The wider pretraining pool covers four maps and includes earlier evaluation examples without their labels. Only Budapest is held out here. All pretrained variants then use 200 supervised steps on the same ten Mirage demos. Seeds 17, 41 and 83. The 1,040-step follow-up was added after inspecting the first scores to match expected samples per demo. Its difference from original pretraining was inconclusive (extended minus original +0.000127, interval −0.000244 to +0.000535). The original pretraining advantage over scratch also remains uncertain on this event.

## Evaluation

All 18 local demos identified by Budapest server headers, 7 series, 10,382 overlapping team windows. Train, Nuke and Overpass contribute 3,174 windows in five series. Each team pairing occurs in one series here. This is a retrospective test on an earlier event than the archived 2026 samples. Teams recur and only one tournament was tested. Intervals resample series 20,000 times with seed 707 and omit model selection and shared-team effects.

The local extractor uses spectator XY at 2 Hz for four seconds and scores every two seconds from 4 through 30 seconds after freeze end. Side coding follows archived Mirage spawn positions (T 0, CT 1). At least two active players are required. Predict whether their mean pair distance increases by more than 100 units over five seconds. Carry the last sampled live position through departures or round end. Dropping 25 short-horizon cases leaves the ranking unchanged. This extractor was reconstructed separately. Archived predictions were checked on their original caches, which does not establish identical raw replay processing.

## Reproduction

From the Chimera root, using local CPU with torch 2.11.0, pandas 3.0.1, numpy 2.4.4 and pyarrow 23.0.1. The bundle contains both original ZIPs and the cached Budapest inputs. Extract its contents at the repo root in a fresh workspace. Skip extract.py when using cached windows.

```sh
cd outputs/chimera07
python3 -m zipfile -e Chimera-03.zip baseline
python3 -m zipfile -e Chimera-06.zip prior
(cd prior/six && sha256sum -c inputs.sha256 && sha256sum -c outputs.sha256)
cd ../..
.venv/bin/python studies/chimera07/extract.py  # optional, requires local processed demos
.venv/bin/python studies/chimera07/experiment.py
```

The script checks the original Deep Sets predictions on demos 10–43 and the nine Transformer checkpoints on demos 10–51 before reporting results. Per-series CSVs, individual predictions, weights and extended.log are in outputs/chimera07. Log comparisons subtract the second loss from the first.

Next test whether training Deep Sets directly on multiple maps improves performance on a separate event. Keep Budapest for development from now on.
