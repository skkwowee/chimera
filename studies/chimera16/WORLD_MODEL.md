# Ten-player postplant model

The first experiment asks whether the winner forecast benefits from explicit player forecasts. It uses 17,176 scheduled observations of 679 planted rounds in 61 development series before the first defuse, with both sides alive. The ten roster slots include dead players, whose tokens are masked. These scores are specific to this postplant sample.

## What the network sees

Each player has health, bomb-relative geometry, view, crouch and estimated flash, plus two quarter-second blocks of movement, view change, health loss, gunfire and step events. Two attention heads mix tokens over directed pairs using team relation, relative position, distance, reciprocal aim, static rays and smoke. The model also sees aggregate resources, clock, access, sight and cue counts. This is a spectator forecast. It cannot establish who noticed a cue or what would have happened after a different decision.

Two shared transition steps each take the previous latent state and predicted event probabilities. The second step receives the first predictions without teacher forcing. At each step the network predicts gunfire, footsteps and defuse onset in the next half-second bin, cumulative death and health loss since the initial read, and displacement from the original position divided by 240 and capped at one. Movement is scored only for observed survivors. Event windows stop at round end. Death labels come from recorded events. Defuse starts use rising edges of the live defusing flag because the cached begin-event channel had zero positives. This model keeps the observed geometry and live mask fixed during rollout. It does not simulate a new map state or choose actions.

## Comparisons

- Direct predicts wins from team sums of initial embeddings and global context.
- Aux also learns future targets through the shared encoder, with no transition outputs connected to win prediction.
- Latent has the same connected architecture as World and trains only on wins.
- World feeds team sums of predicted transitions to the winner head and trains both objectives.
- Swap rotates the movement, view-change, damage and cue histories within living teammates before refitting World. Current pose, pair features and global context stay fixed.
- Silent removes gunfire and step flags and aggregate cue counts while retaining motion and damage.

All models receive identical sampled training indices per fold and seed, balanced by round. Each fold has independent parameters and context scaling. The objective adds eight times mean squared transition error over valid entries to binary winner log loss where applicable. Scores average the two seeds before evaluation. The paired intervals use 2,500 series resamples of round means with fixed forecasts. They omit training and selection uncertainty. Displacement uses squared error and the binary outcomes use Brier. Scores average valid slots within each read.

## Reproduction

From the repository root with the existing development grid, roster, ray and full-tick caches and Chimera Python environment, run sequentially after checking GPU capacity.

```bash
timeout 45 .venv/bin/python -B studies/chimera16/worldcheck16.py
for split in maps strict teams
do
    timeout 490 nice -n 15 .venv/bin/python -B studies/chimera16/worldscore16.py --split "$split"
done
```

The synthetic checks exercise within-team permutation symmetry, inactive players, fold isolation and whether winner gradients reach the transition layer. The loader checks temporal alignment, source events, nonempty targets and disjoint folds. No validation or confirmation results were opened.

## Winner results

| Split | Direct | Aux | Latent | World | Swap | Silent |
|---|---:|---:|---:|---:|---:|---:|
| Strict | .081620 | .080472 | .081553 | .080460 | .080580 | .080640 |
| Teams | .086001 | .085551 | .085988 | .085028 | .084748 | .085316 |
| Maps | .083287 | .083176 | .083136 | .082719 | .082946 | .083289 |

World improved point estimates against Direct on all three splits, but each interval included zero. Strict World versus Direct was −.001160 [−.002395, +.000013]. World beat Aux on team and map refits, while strict was nearly tied. Swapping player histories actually lowered team-split winner loss. At 32 ticks on strict, true versus swapped histories improved gunfire Brier from .05756 to .05128 and footstep Brier from .14787 to .12163. Predicting personal behavior benefits from aligned histories. This experiment cannot establish that the win head uses those histories to value coordinated actions. Test explicit attacker-victim predictions and a stronger existing postplant reference next.
