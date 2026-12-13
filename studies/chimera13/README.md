# Chimera 13 · Does navigable distance help?

## Protocol recorded before training

Reuse the [Chimera 12](../chimera12/README.md) expanded eight-fold split, keeping tournament series and unordered team pairings disjoint. Score the same 12,396 held-out windows from 774 rounds and 16 series, with 48 extra training maps filtered by pairing. These are exploratory comparisons on familiar data. Do not mix the full-data refits into held-out predictions.

Change only four player features. Replace nearest and mean straight-line teammate and opponent distances with approximate path distances at every frame. Keep player coordinates, centroid offsets, counts, model size, seed order (12, 42, 112), eight training epochs and loss functions fixed. Compare two tasks against archived state and straight-line predictions. The primary outcome is T-side round-win Brier. The secondary outcome is five-second summed Brier over balance down, unchanged, up, CT round win and T round win. Also check the five conditional player behaviors. Average within round, then series, then equally across series. Resample the eight paired folds 20,000 times with seed 1212. Report all effects. Require a positive lower bound versus both controls before recommending a replacement on that task.

The local AWPy navigation files are fingerprinted in geometry.json. Use nearest 3D area centers and undirected shortest paths weighted by center distance. Floor path length at straight-line distance. Fall back to straight-line distance when either player is 180 or more units from the nearest center or when no path connects the areas. Mesh versions may differ from replay geometry. Center paths are approximate and do not encode visibility, traversal time, directional drops or intent. Coverage counts overlapping pairs at 2 Hz and should not be read as independent observations.

## Reproduction

From the repository root use the Chimera 12 environment with SciPy. First reproduce the expanded, behavior and five-outcome results in Chimera 12. The navigation files are local AWPy JSON exports under ~/.awpy/navs. Their hashes and pair counts are checked on every rebuild. Use an empty outputs/chimera13 folder for a new specification, because run.py resumes completed fits.

    python studies/chimera13/geometry.py
    python studies/chimera13/run.py
    python studies/chimera13/evaluate_routes.py
    python studies/chimera13/diagnostics.py
    python -m pytest -q studies/chimera12 studies/chimera13

The two geometry builds produced byte-identical feature arrays. The mesh covered 15,665,332 of 15,685,944 live player-pair observations across training and evaluation, with the remainder reverting to direct distance. These are repeated observations from overlapping histories. The nearest opposing pair's estimated separation exceeded the direct distance by at least 500 units in 7,143 evaluation windows. This exploratory cutoff is used only for the diagnostic table. Both nearest distances are capped at 4,500 units to match the existing feature scale.

## Findings

**Use route distances for the five-second forecast. Keep the Chimera 12 state model for round wins.** All 48 matched fits completed. The archived controls reproduced within 1e-12. Positive gain means lower Brier for the new model.

| Task | Game state | Straight-line history | Route history |
| --- | ---: | ---: | ---: |
| Round winner | 0.153349 | 0.154280 | 0.154826 |
| Five-second outcome | 0.444024 | 0.386176 | 0.364079 |
| Round ends within five seconds | 0.050610 | 0.043021 | 0.040887 |
| Any balance change if play continues | 0.182173 | 0.151015 | 0.138275 |
| Direction given a change and continuing play | 0.221772 | 0.213806 | 0.213477 |

The primary round-win test failed. The secondary five-outcome test passed against both controls in all 16 series. Relative loss decreased 5.72% versus straight-line history and 18.00% versus game state. The paired gain over straight-line history was 0.022097 [0.017124, 0.028093]. All three seeds and all eight map groups showed positive gains, though Vertigo had only one series. The gain was larger for gaps below 500 units (+0.036831) than for larger gaps (+0.010978). That difference cannot isolate the effect of detour size because the windows have different contexts.

The last three table rows are follow-up diagnostics derived from the five probabilities. Among continuing rounds, the model improved predictions of whether living-player balance changed in all 16 series. Given an actual change, directional gain was only 0.000329 [−0.000966, 0.001721]. No reliable evidence identifies which side will benefit more accurately. These are forecast comparisons, not estimates of the causal value of an action.

Displacement, area change and crouch forecasts improved modestly. Turn prediction worsened by 0.000945, and the walking result was inconclusive. Keep the previous behavior interface for now. See [paired results](metrics.json), [every series](series.csv) and [map and seed checks](diagnostics.csv).

## Offline predictor

The [three packaged weights](weights) were refit after evaluation on all 29,258 histories. They require the matching AWPy navigation files, which are not redistributed. With studies/chimera13 on the Python path and the sibling Chimera 12 directory available, use the [same recorded history inputs](../chimera12/README.md#offline-replay-interface).

    from route_predict import predict
    probabilities = predict(history, seconds, map_names)

Columns represent T minus CT living count decreasing, staying level or increasing if play continues, then a CT or T win before or at the horizon. Use raw map names without de_ and the specified 17-frame histories. Predictions use both teams' spectator data. For a fresh refit run refit_routes.py. The packaged CPU predictor agreed with saved GPU outputs on 160 histories from eight maps within 0.00000054. This is an implementation check. Held-out metrics use fold-specific models exclusively.
