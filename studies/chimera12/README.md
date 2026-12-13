# Chimera 12 · Reading a round from ten player histories

## Locked first experiment

Predict the probability of a T-side round win from recorded spectator state. A change in that probability describes how the forecast evolved. It does not identify the causal effect of the last action. Only one outcome is observed per round. These inputs include both teams' private state and are for retrospective analysis.

Reuse the 35 maps from Chimera 10 and 11. This is a new task on known replays, without a fresh external test. No earlier reserved validation matches. Use the eight folds in build.py, each holding two entire tournament series. Keep repeated unordered team pairings together. No player IDs or team names in model inputs. Teams and maps can recur across folds.

Start ten seconds after freeze end, repeat every five seconds through second 120 while both teams have a living player. Require complete eight-second histories at 2 Hz. Exclude no windows based on future actions or remaining duration for win prediction. Evaluate mean Brier within round, then within series, then equally over series. Compare paired effects by resampling the eight held-out folds (20,000 draws, seed 1212). These intervals are descriptive.

Compare a game-state network using time, map, score, economy, objective status, player counts, health and armor with a current ten-player snapshot, an eight-second recurrent history model and a multitask history model. Primary comparison is multitask history against game state. Compare against snapshot to isolate the incremental value of history. Three fixed seeds (12, 42, 112), eight epochs, no checkpoint selection. Report negative results. The multitask model has separate per-player targets for net displacement over 200 units, a heading change over 45 degrees, area change, crouching and walking in the next five seconds. Score those only where the player lives through a complete horizon and observations are available. Those targets and availability masks never enter the forecast inputs.

## Session log

Started December 13 at 07:54 Pacific. Local WSL and RTX 4090. The two source manifests are studies/chimera10/series.json and studies/chimera11/series.json. Run .venv/bin/python studies/chimera12/build.py from the repository root with the cached demos. Logs and derived data stay under outputs/chimera12. No raw replay or individual tracks in Git.
