# Chimera 14 · Five-hour forecast search

## Confirmation protocol · December 13, 2026

Use Chimera 12–13 as development data. Tests during selection reuse the existing eight grouped folds. Rank candidates by equal-series Brier, with each round weighted equally within its series. Track separate winners for round win, the five-outcome five-second forecast, and T-favorable direction conditional on an ongoing round with a net change in team size. A direction probability conditions on the outcome being down or up. It does not estimate how likely a change is. Use only recorded spectator inputs available by the observation tick. No player identity, team identity, future observations or label availability as input.

The [locked confirmation cohort](confirmation.json) has 17 maps in six complete series, one per additional tournament. Drawn before model selection from the Chimera 10 eligible pool by availability and event coverage. No series, event or hash overlaps the development manifests. The sample is historical and teams recur. Exclude an entire series if a map fails provenance or completeness checks, record reasons, and do not substitute based on scores. Use no confirmation labels, predictions or performance summaries for model selection. Extraction integrity checks are allowed. Preserve earlier validation partitions.

Before scoring, commit the selected specifications and full scoring script. For final fitting drop all development series with any of the six confirmation team pairings, including reversed names. Refit controls identically on that reduced training pool. Compare against the Chimera 12 state network for round win and the Chimera 13 navigable-distance network for the five-outcome and conditional-direction tasks. Also report the unchanged published checkpoints separately if useful, since their training included some pairings. For the main comparison, require a positive lower bound for the paired series gain to recommend a replacement. Use 20,000 paired tournament bootstrap draws, seed 1414 and a descriptive 95% percentile interval. Disclose the small sample, repeated teams, multiple objectives and any failures. No post-test tuning. Scores from different targets are not directly comparable. Observational forecasts do not establish causal effects.

## Development search

Use the Chimera 12 and 13 derived caches with the repository Python environment. Install scikit-learn 1.8.0, threadpoolctl 3.6.0 and joblib 1.5.3 in outputs/chimera14/deps (isolated from the project environment). Run scripts from the repository root.

- features14.py builds development matrices from current state, time, economy, current route distances, posture and historical changes. The objective duration feature observes only the eight-second input history. The phase block uses round number modulo 12, which conflates overtime and regulation.
- search14.py compares 180 settings across boosted trees with 4, 7 or 15 leaves, five groups of features, three targets and four iteration counts. Direct directional classifiers train on eligible examples only and still score every row.
- joint14.py combines shared player recurrence, attention, mean and maximum team pooling, a residual game-state prediction, a five-class endpoint, individual behavior and optional directional supervision. Five variants, three seeds and eight folds give 120 fits evaluated at four epochs. The snapshot version drops player history and velocity but retains the common phase block, including recent objective duration. The weighted version emphasizes shorter rounds using training-only row weights.
- rank14.py aggregates fully predicted folds only. Reference uses the archived held-out Chimera 12 state probabilities and Chimera 13 route endpoint probabilities. These are development scores. Candidate selection is optimistic on this pool.
- acquire_holdout.py uses the frozen series manifest and resumed hash-verified downloads. All confirmation files remain separate under outputs/chimera14/confirmation.

Use a fresh results directory for changed specifications. The workers resume existing fit files. No raw replay or individual-level predictions are committed.

### First development pass

[All first-pass scores](development/round1.csv) cover 180 tree settings and 20 three-seed neural checkpoints on the same eight folds. Lower Brier is better.

| Forecast | Reference | Best development score | Candidate |
|---|---:|---:|---|
| Round win | 0.153349 | 0.150784 | Snapshot, epoch 3 |
| Five-second outcome | 0.364079 | 0.355753 | Round-weighted recurrent, epoch 16 |
| Direction given a swing | 0.213477 | 0.209697 | Direction-supervised recurrent, epoch 10 |

The best snapshot scored 0.365157 on the five-second outcome. Adding recurrence with the same unweighted objective reached 0.358109. For eventual wins, training the snapshot longer hurt performance at every later checkpoint. These comparisons motivate separate stopping times and do not isolate the causal value of movement.

Run tune14.py after the first pass to vary the influence of short rounds, round-win loss and direction supervision. The seven recipes include two snapshot variants and five recurrent variants. Run rank14.py again to include completed seeds. Compare full three-seed averages for selection.

### Combining forecasts

Run blend14.py --first after creating the first-pass prediction caches. For each task it keeps the best checkpoint of each complete three-seed recipe and the three highest-ranked tree configurations. It averages probabilities in pairs with weights 25%, 50% and 75%. Direction is conditioned within each model before averaging. Omit --first to use the current development.csv.

All three [first-pass mixture searches](development/blends1.csv) favored equal weights. The snapshot plus all-feature tree (7 leaves, 50 iterations) reached 0.149954 for wins. The round-weighted recurrent model plus all-feature tree (7 leaves, 180 iterations) reached 0.350713 for five-second outcomes. Direction supervision plus the motion tree (15 leaves, 100 iterations) reached 0.206757 for conditional direction. These are exploratory estimates selected from 84 mixtures per task on the development folds.

### Confirmation preparation

Run acquire_holdout.py then prepare14.py. Preparation rechecks replay digests and scoreboard continuity, requires coverage of every round, checks endpoint counts against observed histories and verifies navigation hashes against Chimera 13. Integrity checks passed for all 17 maps with 354 rounds and 5,465 windows. The six team-pair exclusions leave 70 development maps and 24,466 training windows for refitting. No confirmation scores were computed during preparation.
