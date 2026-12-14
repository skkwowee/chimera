# From player movement to a change in advantage

## What the replay can establish

A five-second change label compresses ten trajectories into one outcome. Two teams can each lose a player and leave the label unchanged. To check that a better score reflects better player modeling, ask three separate questions.

1. Can the network distinguish the next states of two currently active teammates in the same window?
2. Does assigning future labels to the right player improve the team forecast compared with assigning them randomly within a team?
3. Do improvements persist on other maps and after matching the baseline calibration?

Even a positive result on all three is predictive evidence. Spectator replays do not reveal each player's beliefs or what would have happened under another decision.

## Research behind the experiments

* [Durst et al., Learning to Move Like Professional Counter-Strike Players](https://arxiv.org/html/2408.13934v1) use a token per player and mask unavailable players. Their short-horizon imitation problem and Dust2 retake evaluation differ substantially from our five-second multi-map forecasting task. Keep a shared encoder and attach the action prediction to the player who generated the label. Test within-team permutations.
* [Ngiam et al., Scene Transformer](https://arxiv.org/pdf/2106.08417) alternate attention across time and agents and use masks to express different prediction problems. The distinction between joint and marginal futures matters here. Ten separate forecasts can each look plausible while the combined forecast is inconsistent. Our trajectory experiment learns a separate attention adjustment for every ordered pair from five observations. It tests historical interaction features, without claiming to learn a joint future distribution.
* [Capellera et al., TranSPORTmer](https://arxiv.org/pdf/2410.17785) combine trajectory modeling with state classification and explicitly represent missing observations. In transitions15.py, player state prediction shares the encoder with a team outcome. Missing future samples receive no auxiliary loss. A player becoming inactive in an otherwise observed sample has an explicit class. A further control should model joint outcomes with a shared latent variable across all players.
* [Xenopoulos et al., Valuing Player Actions in Counter-Strike](https://arxiv.org/pdf/2011.01324) use changes in estimated round win probability to value events and discuss the difficulty of distributing credit. A surviving-count advantage is a narrower target. Evaluate changes in predicted round value separately, using fold-local forecasts, checking whether calibration and clock effects explain them. Avoid assigning individual causal credit from the difference.

## Experimental decisions

The pair network in trajectory15.py starts with zero attention adjustments. The comparison holds the number of parameters fixed. Test the same model with no pair inputs, current pair state only, motion and orientation history, and full history.

The second experiment uses a five-second shift within series, replay and round. For 27,443 of 29,258 development and extra training windows the current observation exactly matches all ten player records at the corresponding point of the next history. The future portion supplies labels only. For players active now, classify each of two and five seconds ahead as inactive, displacement below 100 game units, displacement at least 100 with the nearest opposing route shrinking by more than 100, the corresponding increase, or other movement. The nearest player can change, and the route measure is an approximation. Thresholds are exploratory. The shuffled control preserves each team's complete set of two-horizon outcomes, including the association between horizons. No availability mask from the future enters inference.
