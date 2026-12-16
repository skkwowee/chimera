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

## Shared futures and the score difference

[SceneMotion](https://arxiv.org/pdf/2408.01537) represents alternative futures at scene level, with a prediction for each participating agent in each alternative. [AgentFormer](https://arxiv.org/pdf/2103.14023) instead introduces latent variables for individual agents and models interaction during decoding. Both motivate testing whether plausible individual outcomes also fit together. Neither study establishes that the approach transfers to replay data.

Our adaptation uses four discrete alternatives for the whole window. Within each alternative, convolve the five probabilities of becoming inactive on each side into two distributions over counts. Comparing the two counts yields three possible directions of change, including no change when both sides lose the same number. Average the three probabilities over the alternatives. This gives a direct path from every currently active player's predicted state to team advantage.

Compare training with the joint likelihood of all observed player states against averaging per-player log likelihoods after mixing. Both arms use the same shared mixture for the team loss. A one-component control tests conditional independence and a status-only control removes the movement part of the auxiliary labels. These are coarse representations of possible futures. No component carries an externally verified meaning such as player intent.

## Learning from the past when follow-up is missing

[Chen et al., Traj-MAE](https://arxiv.org/pdf/2303.06697) study masking entire agents, time intervals and combinations of both to reconstruct trajectories. For our replays, earlier observations can provide supervision even when the next five-second window is missing. Test truncating player histories before the observation and predicting later movement within the eight-second history. Remove all trailing summaries and aggregate context computed after the truncation from that auxiliary input. Compare with the same optimizer budget on the original task. Test whether any improvement extends beyond the subset of windows with linked labels.

[Cheng et al., Forecast-MAE](https://arxiv.org/pdf/2308.09882) use complementary masking across agents to reconstruct past and future motion during pretraining. Our prefix experiment masks the final five seconds for everyone simultaneously. This avoids giving the auxiliary head another player's later observation. A duplicated forward pass controls the optimizer budget and yields a second dropout sample. The experiment uses a shared supervised loss during training and evaluates the ordinary full observation at inference.

## Separating supervision from dropout

[Liang et al., R-Drop](https://arxiv.org/pdf/2106.14448) penalize disagreement between outputs of two dropout samples with a symmetric KL term. Our duplicated ordinary scene batch slightly exceeded the masked-history approach. Test the effect of agreement separately for the three count outcomes and for each active player's marginal state. The second control matters because movements could disagree across passes even when the aggregate score agrees. Both passes use identical observations and labels. The test uses one deterministic evaluation pass.

[Action valuation of on- and off-ball soccer players](https://arxiv.org/pdf/2305.17886) models actions of players away from the ball alongside the ball carrier. This suggests measuring whether a model learns contributions beyond the players nearest a change. One possible test groups players by current opposing route distance, permutes movement summaries within those groups during training, and measures the change in predictive loss. Such a comparison measures reliance on information about a group. It cannot assign causal credit.

## Separating individual movement from relative position

[Graph Neural Networks to Predict Sports Outcomes](https://arxiv.org/pdf/2207.14124) discusses distances to anchor objects and graph representations of relationships between players. In the replay, a strong assignment result could come from proximity alone. Use the shortest current route to any opponent as a matching variable. Then match recent displacement as well. Check whether the model can still assign the two different observed outcomes to their respective players. The matched population is smaller and has different difficulty, so the difference in assignment rates cannot be interpreted as a causal effect of position.

## Ranking the right teammate

[Burges et al., Learning to Rank using Gradient Descent](https://www.cse.iitb.ac.in/~soumen/readings/papers/BurgesSRLDHH2005RankNet.pdf) use a logistic preference model on score differences. We apply the same loss to two assignments of future states to teammates. Sum the two log marginal probabilities under each assignment, then encourage the observed assignment to score higher. Players in a pair share the same score, clock and team context. A separate status-only arm checks whether the movement distinction adds value. The team outcome remains supervised for windows without eligible pairs. Assess both team loss and assignment accuracy because one can improve while the other worsens.

## Direction as a conditional probability

[Ma et al., Entire Space Multi-Task Model](https://arxiv.org/pdf/1804.07931) estimate a conditional event through probabilities of the first event and the joint event, supervised on a wider sample. The analogous replay question is which side benefits, conditional on a change. Both directional event probabilities are defined on every continuing window. Compare extra log loss on changed windows with two binary event losses on all continuing windows. The base three-class likelihood already includes stable windows. This is a test of loss weighting, and the externally observed team outcomes remain available when player labels are missing.

## How much depends on familiar maps?

[Huang et al., Towards Single Source Domain Generalisation in Trajectory Prediction](https://proceedings.mlr.press/v232/huang23a/huang23a.pdf) use a motion prior and learn corrections from scene and social context. The relevant question here is whether local movement and relative context transfer better than absolute coordinates when a map disappears from training. Our experiment keeps relational features and approximate map routes while removing XYZ, then compares a direct change forecast to one derived from ten player states. It does not implement the paper's trajectory prior. Excluding a map also reduces training volume.

## When do team and player objectives disagree?

[Yu et al., Gradient Surgery for Multi-Task Learning](https://arxiv.org/pdf/2001.06782) measure gradient conflict by a negative inner product and remove the component of each conflicting task gradient along the other. In dual15.py the shared parameters are the player embedding, recurrent encoder and attention layer. Compare ordinary joint updates to symmetric projection, one-sided protection of the three-outcome forecast, and stopping the direction gradient at the shared representation. Record gradient cosine before projection. A negative cosine measures local disagreement during optimization. It does not imply worse forecasts without an evaluation on excluded teams.

## Model disagreement on new maps

[Ovadia et al., Can You Trust Your Model's Uncertainty?](https://arxiv.org/pdf/1906.02530) examine the quality of predictive probabilities under distribution shifts, including deep ensembles. Compare Brier loss, calibration and standard deviation across training seeds separately. A high disagreement signal might distinguish difficult replay windows even if it fails to flag an unfamiliar map. As an exploratory check, group windows by predicted probability in tenths and compare the upper versus lower halves of disagreement within each bin. The groups can still differ in event frequency and map composition. This is a retrospective diagnostic and does not validate a confidence cutoff.

## Transfer from scene outcomes to the direction task

[Kumar et al., Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/pdf/2202.10054) examine fitting a linear predictor before fine-tuning the encoder. A smaller direction sample may make a similar staged schedule useful. Our direction model has a nonlinear team comparison head. Train it on frozen scene embeddings for four epochs, then unfreeze for four. Compare against immediate adaptation, a tenfold smaller encoder learning rate, permanently frozen features, and training from scratch. Each pretraining run must exclude the same teams as its downstream evaluation. Test gain on the final blended probabilities separately from standalone direction loss.

## Connecting short windows to round value

[Liu and Schulte, Deep Reinforcement Learning in Ice Hockey for Context-Aware Player Evaluation](https://ijcai.org/proceedings/2018/0478.pdf) estimate team scoring probabilities from play histories and study how those estimates move between successive states. For replays, track changes in the estimated probability of winning the round. Compare training against the round result alone with targets partly supplied by a frozen model at a later state of that same training round. A same-state teacher controls for smoothing. Equal player losses can leave the count difference unchanged while estimated round value moves. Split that label and measure both fine and coarse outcomes. These observational forecasts cannot isolate the causal contribution of any player.

## Distinguishing activity on both sides

[Decroos et al., VAEP](https://ijcai.org/proceedings/2020/0648.pdf) model short-term scoring and conceding separately and use their difference to value a soccer state. In a replay window, events on both sides may cancel in the net count. Compare increasingly detailed labels. First distinguish equal losses from no losses, then split each outcome according to whether both teams lost players, then predict the exact pair of counts. Marginalize the fine categories back to the original three outcomes for a matched comparison. This tests whether modeling both sides helps predict the net change.

## Testing whether the scene captures coordination

[Sun et al., M2I](https://arxiv.org/pdf/2202.11884) factor an interacting pair's future into a marginal forecast and a conditional response. In a replay we do not know who initiates a movement. Use a symmetric comparison. For each observed pair, compare the product of marginal state probabilities with a joint prediction that averages products over the same four shared situations. Both models see the same histories, player labels and conditional count objective. Equalize the pair loss per player. A gain would support modeling dependence, without identifying a causal direction. Restrict the pairs to teammates or opposing players in separate exploratory runs.

[Alcorn and Nguyen, baller2vec](https://arxiv.org/pdf/2102.03291) use attention over multiple entities through time and discuss permutation equivariance. To distinguish player-specific learning from recognizing a team pattern, retain each team's set of observed player outcomes but permute their assignments among active teammates in training. Evaluate assignment against swaps of teammates with comparable recent movement and route distance. Separately measure the impact on team forecasts.

## From teammate swaps to full rosters

[Le et al., Coordinated Multi-Agent Imitation Learning](https://arxiv.org/pdf/1703.03121) treat the assignment of trajectories to roles as a structured prediction problem. Adapt the assignment question to a diagnostic where the evaluator supplies the unordered set of five future states for each team. Can the model match every label to the right player simultaneously? Enumerating all 120 permutations per side is cheap. Correct for repeated labels, score ties fractionally, and compare with training on shuffled player labels. The diagnostic measures identity information given the two sets of outcomes. It cannot measure the ability to forecast those sets from scratch.

## Do improvements in motion forecasts carry through?

[Ivanovic and Pavone, Rethinking Trajectory Forecasting Evaluation](https://arxiv.org/pdf/2107.10297) discuss why the same geometric error can have different downstream consequences. Measure how per-player movement scores and the team change score respond to the same training intervention. Exclude the inactivity category when measuring movement among continuing players to avoid counting an element of the team label as movement accuracy. Group by the dispersion of predicted movement among teammates and separately inspect retrospective movement gains. The latter group cannot be used to select forecasts at inference.

[Mena et al., Learning Latent Permutations with Gumbel-Sinkhorn Networks](https://arxiv.org/pdf/1802.08665) explore differentiable approximations to permutation learning. Here each team has just five slots, so we can normalize the likelihood of the observed player assignment over every permutation exactly. Discount repeated labels, exclude swaps between eligible and unavailable players and test a movement-only objective. Evaluate direct forecasts alongside assignment accuracy in case optimizing the conditional task hurts the overall forecast.

## Connecting short and longer player transitions

[Capellera et al., TranSPORTmer](https://arxiv.org/pdf/2410.17785) combine trajectory tasks and state classification using a shared representation of the agents over time. Test whether a second state forecast at two seconds helps explain the five-second outcome. Compare an extra head with no loss, a within-team shuffled target, the actual shorter state, and the shorter state scored conditionally under the same latent situation as the longer state. The conditional term uses the training label to compute the joint likelihood. All test forecasts use history alone.

## Keeping player and team estimates consistent

[Efficient probabilistic reconciliation of forecasts for real-valued and count time series](https://arxiv.org/pdf/2210.02286) uses conditioning to reconcile related forecasts with aggregation constraints. Our ten binary activity indicators permit exact enumeration of 1,024 patterns. Start with independent player probabilities and rescale the patterns in each change direction to sum to that direction's forecast probability. Preserve the relative movement probabilities for each player given continued activity. This lets a separate assignment model specialize in individual forecasts without changing the selected advantage probabilities. Only model estimates supply the constraints.

## Confidence by predicted movement

[Gupta and Ramdas, Top-label calibration and multiclass-to-binary reductions](https://arxiv.org/pdf/2107.08353) distinguish overall confidence calibration from calibration conditional on the predicted class. A model could predict common player movements with reliable confidence and have poor calibration for infrequent predictions. Compare the weighted absolute calibration gap across confidence bins before and after splitting by predicted state. Report class frequency, recall and average precision alongside these gaps. Vary the temperature of the conditional movement distribution while keeping each inactivity probability fixed so the team model is unaffected.

## Splitting ambiguous movement labels

[Yan et al., HD-CNN](https://arxiv.org/pdf/1410.0736) use separate levels of classification to distinguish broad groups and fine categories. A replay movement label can combine small and large displacements with little change in route distance. Test an auxiliary classification loss for three-dimensional displacement within that residual class. Compare against a separate classifier per movement class and a single shared classifier. This borrows the idea of a category hierarchy. The auxiliary classifier is discarded at inference.

## How movement relates to a team outcome

[Rhinehart et al., PRECOG](https://arxiv.org/pdf/1905.01296) explore how a joint model changes forecasts for other agents when conditioning on one agent's goal. For this replay study, condition a training loss on the three-way count outcome instead. For a given surviving player, integrate over the other nine players to estimate how much probability each latent situation assigns to the observed outcome. Use these weights to score that player's movement. Test whether the connection improves unconditioned predictions at evaluation time. Conditioning on an observed outcome is an association test and cannot identify the effect of a player's choice.

## Timing of player transitions

[Gensheimer and Narasimhan, A Scalable Discrete-Time Survival Model for Neural Networks](https://arxiv.org/pdf/1805.00917) use interval-specific conditional probabilities to represent the timing of events. For continuing replay windows with linked states, inactivity is monotone between the two sampled future times. Preserve the five-second activity marginal and learn the fraction of five-second transitions already observed at two seconds. Compare an individual timing loss with the probability of the team count outcome at two seconds. This reverse factorization guarantees the earlier inactivity probability cannot exceed the later one. It makes no assumption about the exact time within an interval.

## Joint changes at two and five seconds

[Tarlow et al., Fast Exact Inference for Recursive Cardinality Models](https://arxiv.org/pdf/1210.4899) show how discrete convolution can combine distributions over counts. Extend the count bookkeeping to a pair of signed differences. Each player contributes one of three possible transitions across the two horizons. Summing over the resulting grid gives nine probabilities for the two signs jointly. Test the conditional likelihood of the earlier sign given the final sign, while keeping the original final forecast loss. Check that each marginal agrees with its separate forecast.

## Does timing improve ranking or just shift probabilities?

[Dimitriadis et al., Evaluating probabilistic classifiers](https://arxiv.org/pdf/2008.03033) use isotonic regression to decompose forecast scores into miscalibration, discrimination and outcome uncertainty. Compare these components for the timing model and its matched control with the same series and round weights. As a second diagnostic, retain each model's ordering while interpolating onto the other model's weighted probability distribution. The isotonic fit uses the evaluation labels retrospectively. Neither adjustment enters the selected forecasts.

## Late changes at comparable false-positive rates

[Large-scale Optimization of Partial AUC in a Range of False Positive Rates](https://arxiv.org/pdf/2203.01505) considers ranking over part of the ROC curve. Compare the average recall from zero to 10% false positives and the recall at the existing control's false-positive rate. For an exploratory training test, contrast all changes with stable windows, then restrict positive pairs to late changes, then prioritize the highest-scoring tenth of negatives in each training batch. These are simple pairwise surrogates and do not implement the paper's optimizer.

## Uncertainty at a common false-positive rate

[Bootstrap estimation of diagnostic accuracy with patient-clustered data](https://pubmed.ncbi.nlm.nih.gov/10845400/) studies sensitivity and specificity under dependence within a sampling unit. Here adjacent replay windows are correlated. Draw entire series with replacement and recompute the ROC operating points in each draw, using the same draws for both models. Report paired percentile intervals at several fixed false-positive rates. Repeated teams and selection on the same development series limit the interpretation.

## Removing position while preserving motion

[Zhou et al., HiVT](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhou_HiVT_Hierarchical_Vector_Transformer_for_Multi-Agent_Motion_Prediction_CVPR_2022_paper.pdf) represent motion by vectors and encode relative position separately. In replay histories, zeroing XYZ removes both absolute coordinates and the displacement sequence in those channels. Instead subtract the player's current position from each of the preceding positions, leaving the other input channels unchanged. Check that offsets cancel for each player, adjacent displacements are unchanged, and the latest XYZ is zero. This only establishes invariance of the transformed XYZ channels. Other inputs can encode map position.

## Why mixed forecasts can improve

[Krogh and Vedelsby, Neural Network Ensembles, Cross Validation, and Active Learning](https://papers.neurips.cc/paper/1994/file/b8c37e33defde51cf91e1e03e51657da-Paper.pdf) relate ensemble squared error to average member error and disagreement. For two probability forecasts with equal weight, the reduction from their mean squared error equals one quarter of the mean squared difference between their forecasts. Check the identity under series and round weights and separately hold the number of fitted models constant. Differences between training recipes can change the mean loss as well as disagreement.

### Sampling times in replay training

[Random Temporal Skipping for Multirate Video Analysis](https://arxiv.org/abs/1810.12522) varies frame spacing during training to handle differing action speeds. Our question concerns the origin of the forecast. Keep the half-second clock and the five-second horizon fixed, shift the observed history, then recompute the future labels. A successful transfer should improve held-out development series on the original clock at fixed training cost. Evaluate movement and late changes separately because shifting can also change which events fall within the horizon.

### Partial outcomes as auxiliary labels

[Jaderberg et al., Reinforcement Learning with Unsupervised Auxiliary Tasks](https://arxiv.org/abs/1611.05397) train an additional short-horizon reward predictor on replay to shape shared representations. For this offline forecast, a player can experience a measurable health change even when the team count stays fixed. Test that signal with the original sampling distribution and a matched teammate permutation. A gain over the ordinary control alone could reflect the extra loss or the changed initialization. The permutation is the closer control for player specificity.

### Timing the assignment loss

[Lee et al., Deeply-Supervised Nets](https://arxiv.org/abs/1409.5185) discuss decaying the influence of companion objectives over training. We test whether early within-team assignment supervision can teach player distinctions while leaving the last epochs free to refine the team forecast. Late, alternating and constant schedules separate timing from the sum of the coefficients.

### Testing complementary objectives

[Guo et al., AutoSeM](https://aclanthology.org/N19-1355/) separate selection of auxiliary tasks from learning their mixing ratios. Here we keep coefficients fixed and test the combination of two objectives against each alone. Assignment helps movement, while transition timing showed a small overall team gain but improved both movement and change in zero of sixteen linked series in the six-seed comparison. The combination needs to preserve both skills to address this tradeoff.

### What the movement normalizer contributes

[Liu et al., Energy-based Out-of-distribution Detection](https://arxiv.org/abs/2010.03759) relate categorical softmax normalization to a scalar energy computed from logits. Here the normalizer for four movement classes also influences the odds of staying active within each scene. We test the contribution of the log-sum-exp above the mean plus log(4) by changing its forward value or stopping its gradient. This is a test of the player probability model. No distribution shift detector is trained.

### Interactions between predicted movement distributions

[Kim et al., Bilinear Attention Networks](https://arxiv.org/abs/1805.07932) use bilinear pooling to learn interactions across two groups of inputs. Here each input has only four movement classes, so full tables are small. We average over active peers and opponents separately with uniform weights. The table entry is a learned score for a pair of predicted movement categories. This experiment tests predictive value and cannot establish that a pair of actions caused an advantage change.

### Repeatability across seeds and window weights

[Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) examine the effects of data sampling, initialization and hyperparameter choices. We separate paired seed blocks from changes in how evaluation windows are weighted. Repeating a training run on the same games provides no new independent match evidence. Giving all windows equal weight also changes how much influence each round and series has.

### Learning to recognize joint continuations

[Van den Oord, Li and Vinyals, Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) train a context encoder to distinguish an observed future from alternatives. Their experiments vary where the alternatives come from. We compare unrestricted full-roster training batches with alternatives sharing the final advantage category. A separate within-demo comparison tests whether the learned score identifies more than timing and match identity. The persistence control measures how far recent movement alone gets.

### Controlling the difficulty of teammate comparisons

[Robinson et al., Contrastive Learning with Hard Negative Samples](https://arxiv.org/abs/2010.04592) discuss selecting difficult alternatives and the risk of comparing examples with the same underlying semantics. Our choices come from the same team and moment, with a second comparison restricted to similar recent displacement. Two players can make indistinguishable movements, so matching their recorded identities is a noisy proxy for understanding their roles.

### Measuring whether the forecast uses the correct player assignment

[Fisher, Rudin and Dominici on model reliance](https://arxiv.org/abs/1801.01489) compare predictions with variables reassigned to quantify how much a model uses them. We restrict reassignment to teammates in one observation, preserving both teams' observed behavior distributions. Comparing a trained model with its own rotated inputs tests sensitivity. A separate model trained with reassignment checks whether correct pairings improve learning. Neither test identifies a causal effect.

### Separating calibration from discrimination

[Dimitriadis, Gneiting and Jordan](https://arxiv.org/abs/2008.03033) use isotonic regression to decompose forecast error into miscalibration, discrimination and uncertainty. We apply that decomposition retrospectively to each model's unblended probabilities on the same ten-player windows. A reassignment can move the average probability closer to the observed rate while making the ordering of examples worse. These fitted curves are diagnostics and never enter the forecast.

### Evaluating auxiliary tasks separately

[Sener and Koltun, Multi-Task Learning as Multi-Objective Optimization](https://arxiv.org/abs/1810.04650) formalize tradeoffs between competing training objectives. We measure the effect of player supervision separately on direction, change and signed outcomes under matched seeds. A lower overall loss can coexist with worse conditional direction. The direction comparison to the fixed specialist measures the remaining gap to the current model.

### Learning context-dependent scores for team direction

[Alvarez-Melis and Jaakkola](https://arxiv.org/abs/1806.07538) explore models with coefficients that depend on the observed context and discuss the importance of their stability. We use a bounded linear adjustment to the direction specialist for each player and compare the result with disabling and rotating the added inputs. The coefficients depend on the history and we do not enforce local stability. They describe a term in the prediction and cannot establish player credit.

### Retraining after removing information

[Hooker et al., A Benchmark for Interpretability Methods in Deep Neural Networks](https://arxiv.org/abs/1806.10758) discuss distribution changes caused by removing features only at evaluation. We train with the same modified inputs used at evaluation, then separately test the sensitivity of the fitted network to removing or reassigning its extra channels. The two comparisons answer different questions because retraining lets the model adapt to the intervention.

### Matching the number of fits in reassignment controls

[Henderson et al., Deep Reinforcement Learning That Matters](https://arxiv.org/abs/1709.06560) examine how different seed groups can change conclusions about a model. Here we evaluate the same six fresh seeds across all cyclic assignments, report two three-seed blocks and average the four control losses. Choosing the best rotation would bias that comparison. The number of seeds cannot compensate for testing on only sixteen series.

### Alternative training labels for intervals without a count change

[Ratner et al., Data Programming](https://arxiv.org/abs/1605.07723) formalize using imperfect labeling rules for training. We test a single proxy for team direction, the sign of the difference in observed health loss when counts stay level. Its value depends on whether this distinct task helps the original direction objective. [Du et al., Adapting Auxiliary Losses Using Gradient Similarity](https://arxiv.org/abs/1812.02224) discuss how auxiliary gradients can conflict with the main objective. The first screen compares unrestricted and early-only supervision against neutral and shuffled labels. It does not estimate causal effects.

[Standley et al., Which Tasks Should Be Learned Together in Multi-task Learning?](https://arxiv.org/pdf/1905.07553) found that transfer results were weak predictors of joint training results in their visual tasks. In these replays the association between health loss and a later count change motivates an experiment. Test the auxiliary label directly against equal training budgets with shuffled labels and measure whether correct teammate assignment becomes more valuable.

[Arjona-Medina et al., RUDDER](https://arxiv.org/pdf/1806.07857) studies how to redistribute delayed returns across a sequence while preserving expected return. The replay experiment asks a narrower question about when the auxiliary outcome appears. It compares fixed summaries of an observed trajectory, without learning a return decomposition or assuming policy equivalence.

[Burges et al., Learning to Rank using Gradient Descent](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/) compare scores in pairs within a query. For the replay analogue, group by series and demo, then compare different rounds with the same roster size and objective status at similar elapsed times. A second control keeps the identical sampled rows but shifts one column of scores before computing the loss. This tests whether matching itself adds information beyond repeated exposure to full-roster examples.

[Misra, Zitnick and Hebert, Shuffle and Learn](https://arxiv.org/pdf/1603.08561) use temporal order verification to train visual representations. Here we perturb order to measure its value for the downstream forecast. All players share the same permutation within a window to preserve simultaneous observations. Holding the current snapshot fixed separates access to past behavior from access to each player's present posture and orientation.

[Nagy et al., Hierarchical group dynamics in pigeon flocks](https://pubmed.ncbi.nlm.nih.gov/20376149/) compared delays between directional choices in group motion. Here the test uses fixed delays and a separate opponent group. Similar motion can arise from shared constraints. The dot products measure alignment without identifying leaders or causal influence.

[Tarlow et al., Fast Exact Inference for Recursive Cardinality Models](https://proceedings.mlr.press/r10/tarlow12a.html) describe inference for models with constraints on the number of active variables. In the replay model five teammates allow explicit enumeration of all 32 subsets. This lets us verify the probabilities for all 36 pairs of team counts and preserve the team forecast when updating individual probabilities.

[Gail, Lubin and Rubinstein, Likelihood calculations for matched case-control studies and survival studies with tied death times](https://doi.org/10.1093/biomet/68.3.703) describe conditional likelihood calculations for matched sets with multiple cases. For reduced replay rosters, the feasible set includes only teammates active at prediction time. We enumerate subsets at each count and exclude impossible assignments.

## Research leads from the 100-agent review

Each numbered link is a literature lead returned by one agent. These short searches vary in depth and include abstracts, papers and a thesis. The experiments below are proposed adaptations. The searches do not establish that a method works on this dataset. Some overlap with earlier Chimera studies.

### Player interaction and trajectory models

Compare sum pooling with attention over players and timestamps. Test whether simultaneous observations beat matched histories shifted in time. Add event-triggered training examples while keeping evaluation on the original grid.

[1](https://arxiv.org/abs/2410.24210) · [2](https://arxiv.org/abs/2404.01909) · [3](https://vskp.vse.cz/100656) · [4](https://arxiv.org/abs/1703.06114) · [5](https://arxiv.org/abs/1810.00825) · [6](https://arxiv.org/abs/2103.14023) · [7](https://arxiv.org/abs/2207.05844) · [8](https://arxiv.org/abs/2001.03093) · [9](https://arxiv.org/abs/1803.10892) · [10](https://arxiv.org/abs/2209.13508)

### Map context and spatial roles

Estimate relative arrival times to shared regions and how they change during spatial role swaps. Compare against the existing route summaries and a control preserving direct distances.

[11](https://arxiv.org/abs/2005.04259) · [12](https://arxiv.org/abs/2007.13732) · [13](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhou_HiVT_Hierarchical_Vector_Transformer_for_Multi-Agent_Motion_Prediction_CVPR_2022_paper.pdf) · [14](https://openaccess.thecvf.com/content/CVPR2023/papers/Zhou_Query-Centric_Trajectory_Prediction_CVPR_2023_paper.pdf) · [15](https://arxiv.org/abs/1408.0777) · [16](https://arxiv.org/abs/1802.07127) · [17](https://pubmed.ncbi.nlm.nih.gov/34337401/) · [18](https://arxiv.org/abs/2112.01044) · [19](https://www.iainm.com/assets/pdf/Lucey-2014.pdf) · [20](https://arxiv.org/abs/2610.05961)

### Temporal graphs and tabular prediction

Represent elapsed time since player interactions and route lengths on graph edges. Benchmark the same information with piecewise linear distance features in a small tabular model.

[21](https://arxiv.org/abs/2006.10637) · [22](https://arxiv.org/abs/2002.07962) · [23](https://arxiv.org/abs/2102.09844) · [24](https://arxiv.org/abs/2106.05234) · [25](https://arxiv.org/abs/1802.04687) · [26](https://arxiv.org/abs/2207.01848) · [27](https://arxiv.org/abs/1706.09516) · [28](https://arxiv.org/abs/2106.11959) · [29](https://arxiv.org/abs/2407.04491) · [30](https://arxiv.org/abs/2203.05556)

### Sequence representations

Separate slow movement trends from short bursts. We screened one-second summaries and an interaction with elapsed round time. Learned sequence embeddings and random temporal convolutions remain separate proposals.

[31](https://arxiv.org/abs/2106.10466) · [32](https://arxiv.org/abs/2211.14730) · [33](https://arxiv.org/abs/2310.06625) · [34](https://arxiv.org/abs/2205.13504) · [35](https://arxiv.org/abs/1912.09363) · [36](https://arxiv.org/abs/1910.13051) · [37](https://arxiv.org/abs/2012.08791) · [38](https://arxiv.org/abs/2210.02186) · [39](https://arxiv.org/abs/2312.00752) · [40](https://arxiv.org/abs/2111.00396)

### Event timing and competing risks

Predict the first observable change, any reversal and the final outcome separately. Include endings as competing outcomes. A matched endpoint score checks whether intermediate timing information transfers.

[41](https://mlanthology.org/aaai/2018/lee2018aaai-deephit/) · [42](https://arxiv.org/abs/1606.00931) · [43](https://arxiv.org/abs/1612.09328) · [44](https://arxiv.org/abs/2002.09291) · [45](https://pubmed.ncbi.nlm.nih.gov/30951460/) · [46](https://arxiv.org/abs/1907.00825) · [47](https://arxiv.org/abs/1907.03907) · [48](https://arxiv.org/abs/2005.08926) · [49](https://arxiv.org/abs/1909.12127) · [50](https://doi.org/10.1145/2939672.2939875)

### Credit assignment

Compare additive and context-dependent combinations of player scores. Average prediction changes across plausible replacements for a single history. Treat the result as sensitivity because observational replays cannot establish causal action values.

[51](https://arxiv.org/abs/1705.08926) · [52](https://arxiv.org/abs/1803.11485) · [53](https://arxiv.org/abs/1706.05296) · [54](https://arxiv.org/abs/1806.07857) · [55](https://arxiv.org/abs/1907.05707) · [56](https://arxiv.org/abs/1905.05408) · [57](https://arxiv.org/abs/2008.01062) · [58](https://arxiv.org/abs/2205.14953) · [59](https://arxiv.org/abs/2103.01955) · [60](https://arxiv.org/abs/2106.01345)

### Calibration and robustness

Fit calibration on inner training folds only. Compare overall gains with worst-map performance and test whether model disagreement identifies unreliable forecasts.

[61](https://arxiv.org/abs/1706.04599) · [62](https://arxiv.org/abs/1910.12656) · [63](https://proceedings.mlr.press/v54/kull17a.html) · [64](https://arxiv.org/abs/1211.0025) · [65](https://arxiv.org/abs/2002.09437) · [66](https://arxiv.org/abs/1911.00068) · [67](https://arxiv.org/abs/1911.08731) · [68](https://arxiv.org/abs/1907.02893) · [69](https://arxiv.org/abs/1511.05547) · [70](https://arxiv.org/abs/1807.07356)

### Sharing information across tasks

Measure conflicts between player and team gradients. Compare partial feature sharing, gated experts and separate heads with a fixed training budget. Test pretraining by masking whole player histories.

[71](https://arxiv.org/abs/2001.06782) · [72](https://arxiv.org/abs/1711.02257) · [73](https://arxiv.org/abs/2110.14048) · [74](https://arxiv.org/abs/1705.07115) · [75](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) · [76](https://arxiv.org/abs/1604.03539) · [77](https://arxiv.org/abs/2002.05709) · [78](https://arxiv.org/abs/2103.03230) · [79](https://arxiv.org/abs/2105.04906) · [80](https://arxiv.org/abs/2111.06377)

### Representation learning and retrieval

Predict missing player embeddings from the other nine histories. Retrieve similar scenes strictly from the training set. Compare with retrieval using only present state and with shuffled neighbor outcomes.

[81](https://arxiv.org/abs/2301.08243) · [82](https://arxiv.org/abs/2404.08471) · [83](https://arxiv.org/abs/2006.07733) · [84](https://arxiv.org/abs/1807.03748) · [85](https://arxiv.org/abs/2104.14294) · [86](https://arxiv.org/abs/1908.07442) · [87](https://arxiv.org/abs/2106.01342) · [88](https://arxiv.org/abs/2307.14338) · [89](https://arxiv.org/abs/1710.09412) · [90](https://arxiv.org/abs/1905.04899)

### Generalization and replay valuation

Compare successive changes in predicted round value with measured short-term advantage. Audit where the two disagree. Check team identity leakage and compare prediction averaging with weight averaging.

[91](https://arxiv.org/abs/1505.07818) · [92](https://arxiv.org/abs/1612.01474) · [93](https://arxiv.org/abs/1803.05407) · [94](https://arxiv.org/abs/2010.01412) · [95](https://arxiv.org/abs/2606.06393) · [96](https://arxiv.org/abs/2208.02814) · [97](https://arxiv.org/abs/2511.17733) · [98](https://arxiv.org/abs/2106.01782) · [99](https://pmc.ncbi.nlm.nih.gov/articles/PMC8893650/) · [100](https://arxiv.org/abs/2011.01324)

### Order within short histories

[Chevyrev and Kormilitzin](https://arxiv.org/abs/1603.03788) describe path signatures and the signed area interpretation of second-order terms. [Graham](https://arxiv.org/abs/1308.0371) uses signatures to encode online pen trajectories. We test the antisymmetric second-order terms on cumulative behavior channels with a joint timestamp shuffle to isolate order from totals and synchronous correlations.

### Forecasting departures from simple motion

[Styles, Ross and Sanchez](https://arxiv.org/abs/1905.03681) study short pedestrian forecasts. The [constant-velocity correction discussion in chapter 4](https://wrap.warwick.ac.uk/id/eprint/171477/1/WRAP_Theses_Styles_2021.pdf#page=88) motivates a separate correction target. Here we use a decaying displacement over five seconds and train three shared scene hypotheses on residuals. Decay was chosen on development folds, so the comparison is exploratory.

### How much does an individual history change the forecast?

[Tonekaboni et al.](https://arxiv.org/abs/2003.02821) measure the influence of observations on a predictive distribution over time. For an inexpensive sensitivity check we replace earlier inputs for one player at a time and measure both probability shifts and held-out development loss. These deterministic substitutions may create combinations absent from real replays. They do not implement FIT's conditional sampling or estimate a causal effect.

### Contrast between intact and altered inputs

[Leng et al.](https://arxiv.org/abs/2311.16922) contrast predictions from intact and distorted visual inputs in a language model. Our follow-up compares probability differences with log-odds differences for a binary change forecast. It also checks whether the single most influential player accounts for the result. The paper motivates a comparison and provides no evidence about replay forecasting.

### A good position can matter somewhere else

In [MOUZ versus Spirit, Vertigo round 10](https://www.hltv.org/news/39040/meta-monday-a-late-call-that-kept-momentum-on-mouzs-side), siuhy describes a late switch to B while he stayed near A and tried to delay the response. Judging the separated player only by teammate distance could miss the value of that separation. In [NIP versus The MongolZ on Ancient](https://www.hltv.org/news/39208/meta-monday-when-interpreting-information-well-creates-a-beautiful-round), the analysis reconstructs how several observations changed the team's reading of the defense. [HLTV's role guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) explains why a player may remain separate while teammates move together.

For the first test we measure how many sampled regions one team could reach first, how much of that access depends on one player and how it changes over eight seconds. Predict the winner even when there was no recent roster change. Compare the same model with straight-line distances, frozen access, reversed order and teammate substitution. Map access is a geometric proxy. The replays in this study do not establish what was communicated or what each player believed.

### Who responds when information changes?

[HLTV's analysis of supportive rotators](https://www.hltv.org/news/38747/why-more-and-more-igls-are-taking-up-the-supportive-rotator-role) describes how timing, delay and local decisions can matter even without an immediate score change. It motivates separating the player's own movement from the response of other teammates. A recording of an information flag alone does not identify the caller or prove anyone acted on that information.

### Does information change the value of movement?

The [2024 DiGRA Japan frame study](https://www.jstage.jst.go.jp/article/digrajprocsummer/2024/0/2024_47/_article/-char/en) reports that the importance of round prediction features varied by map. The [HLTV role guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes how a separated player may preserve options while a group moves. Together these suggest measuring how other players move relative to a prior observation, checking whether its location matters by shifting it to a teammate, and repeating the fit without the evaluation map. Distance to a past replay observation is only a proxy for a response. Players may also move because of the clock, their role or a plan made earlier.

### Does another player inherit space?

[HLTV's account of early Train matches](https://www.hltv.org/news/40852/meta-monday-how-trains-early-adopters-are-shaping-the-meta) describes different jobs for a player creating space and teammates who can use it. [Durst et al.](https://arxiv.org/html/2408.13934v1) evaluate coordinated movement and human-like behavior. For replay forecasting we can ask a different question. When a player moves away, does another teammate finishing near that player's earlier position tell us more about the eventual winner than the same paths read backwards? A location alone cannot distinguish a deliberate exchange from passing through a shared corridor.

### Separate a role from the value of the outcome

In [SunPayus's interview](https://www.hltv.org/news/46025/sunpayus-opens-up-about-early-struggles-in-cs2-what-didnt-work-in-g2-and-signing-with-fut), he discusses individual statistics in light of assigned roles. [Xenopoulos et al.](https://arxiv.org/abs/2011.01324) assess player actions through estimated changes in the chance of winning. We can test the two ideas separately. First forecast whether a teammate will occupy the position a player leaves. Then ask whether an observed exchange of positions changes what we can predict about the winner. An exchange may reflect routine movement through the map.

### How much detail does a team trajectory need?

[Yamada's 2025 study](https://doi.org/10.57518/digrajprocsummer.2025.0_79) clustered team movements using time-indexed centroids. [HLTV's explanation of defaults](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes a group moving together while other players retain space elsewhere. A team average could miss this division of work. We tested whether separating the closest trio from its two teammates adds anything beyond a random trio and ordinary travel distance. We infer the trio from geometry because the replays lack role annotations.

### What has the other team seen in previous rounds?

In [HLTV's analysis of GamerLegion versus Heroic on Mirage](https://www.hltv.org/news/36573/meta-monday-siuhys-confidence-calls-on-mirage-that-broke-heroics-back), siuhy explains how two previous rounds influenced his thinking about whether to repeat a call or change pace. [Rating Player Actions in Soccer](https://pmc.ncbi.nlm.nih.gov/articles/PMC8319236/) separates movement prediction from outcome prediction. A testable replay question is whether deviations from earlier paths in the same half help predict an advantage change and which side benefits. A spectator can compare all ten paths. Each side has only partial information, so this experiment cannot measure what the opponent actually expected.

### Starting position and path distance

In [FalleN's discussion of changing roles](https://www.hltv.org/news/28217/fallen-new-teammates-sometimes-lose-a-bit-of-their-own-identity-and-we-recognized-this-was-happening-to-lucas1), he mentions how starting positions and match context can influence a call. The earliest frame in this dataset usually occurs two seconds into play, so it already includes movement. We compare that frame with the entire first recorded window and with earlier rounds. [Xenopoulos et al., figures 2 and 3](https://arxiv.org/pdf/2011.01324#page=4) explain how directed paths can differ from straight-line distance and from the same route in reverse. We test both directions separately.

### From early space to the next call

[Staehr's account of playing under device](https://www.hltv.org/news/39211/staehr-on-semi-final-curse-the-mongolz-game-was-kind-of-a-choke) describes securing space before a subsequent team decision. We can rank players at the midpoint of an eight-second history, then measure how the other nine players moved relative to a player's earlier position. A replay does not reveal who made the call or whether it caused a movement.

[Gulrajani and Lopez-Paz](https://arxiv.org/abs/2007.01434) emphasize that model selection affects comparisons across domains. We test whether an apparent benefit from excluding a map could also arise from reducing the number of training rows. These are development controls. The repeated searches on the same games make the best observed scores optimistic estimates of performance on new games.

[HLTV on watching CS2](https://www.hltv.org/news/38480/how-to-watch-counter-strike) separates early control from subsequent reactions as information arrives. [Lucey et al. on basketball tracking](https://la.disneyresearch.com/publication/how-to-get-an-open-shot-analyzing-team-movement-in-basketball-using-tracking-data/) examine formation changes under exchanges of player roles. The balance experiments use a different, permutation-invariant summary to ask whether a concentration of players across opposing positions has changed since the opening. CS2 walls and incomplete information limit the interpretation of distances.

[Su et al. on group behavior](https://openaccess.thecvf.com/content_cvpr_2017/papers/Su_Predicting_Behaviors_of_CVPR_2017_paper.pdf) combine individual context with group attention to predict basketball movement. [HLTV describes different responsibilities during rotations](https://www.hltv.org/news/38480/how-to-watch-counter-strike). A narrower question for CS2 replay data is whether movement by the other five players can be forecast relative to a specific player's location, even when that player stays still. Proximity alone does not identify attention or the reason for movement.

[Mercat et al.](https://arxiv.org/abs/1908.11472) present reproducible motion baselines using relative positions. We used simple extrapolation of recent movement as an explicit check on learned proximity forecasts. [Sycrone discussing Cache](https://www.hltv.org/news/45542/sycrone-what-fans-will-respect-the-most-is-if-we-play-good-counter-strike) describes how different setups and rotation times can change expectations. The map transfer test asks whether the learned component adds value across different layouts. The analysis does not require Cache in the sample.

[Robberechts et al. on un-xPass](https://people.cs.kuleuven.be/~pieter.robberechts/repo/Robberechts2023_KDD_unxPass.pdf) distinguish unusual choices from useful ones in soccer. Our replay test is narrower. It measures whether an actual approach was unlikely given earlier motion, then checks whether that adds information about the winner. [TeSeS discussing an unfamiliar position](https://www.hltv.org/news/44621/teses-playing-with-karrigan-is-such-a-joy-in-these-close-games-he-takes-you-under-his-wing) illustrates a limitation. A statistical surprise could reflect unfamiliarity with a role. We lack labels for intentions and player expectations.

[HLTV on round economy filters](https://www.hltv.org/news/45946/economy-filters-added-to-stats-pages) motivates checking comparisons between rounds with similar resources. [Xenopoulos et al.](https://arxiv.org/abs/2011.01324) relate action value to win probability changes. Our paired-round audit separates probability accuracy from ranking, and tests whether a ranking can be explained by the way the rounds were selected.

[KSCERATO discussing slower rounds](https://www.hltv.org/news/36261/kscerato-on-furias-new-style-i-like-to-play-like-this-because-im-not-a-guy-who-goes-aggressive-so-much) describes the need to interpret mid-round developments as a team. [The Blown Lead Paradox](https://arxiv.org/abs/2601.18774) models conditional win probabilities as a martingale. This motivates checking whether successive estimates gain accuracy as they change. Our selection on observed events and round weighting affect those comparisons, so we use a direct loss decomposition without assuming a martingale within each subgroup.

[SunPayus on mid-round decision making](https://www.hltv.org/news/46025/sunpayus-opens-up-about-early-struggles-in-cs2-what-didnt-work-in-g2-and-signing-with-fut) describes teams planning what information to collect before choosing how to proceed. The [soccer possession value framework](https://link.springer.com/article/10.1007/s10994-021-05989-6) distinguishes continuous tracking states and discrete actions. We separate observed replay events when measuring the value of a forecast update. A sampled flag cannot tell us what information was shared.

[YEKINDAR discussing rotations](https://www.hltv.org/news/41659/yekindar-were-always-joking-that-fallen-was-playing-the-wrong-role-for-eight-years) emphasizes how new information can prompt a player to move. [Competing together](https://doi.org/10.1016/j.humov.2013.01.011) examines player-to-team and team-to-team synchrony in football. Our narrower test asks whether several players moving in similar directions makes a forecast revision more useful. Neither a shared direction nor a sampled flag identifies a team decision.

[SunPayus on space and roles](https://www.hltv.org/news/46025/sunpayus-opens-up-about-early-struggles-in-cs2-what-didnt-work-in-g2-and-signing-with-fut) points to the importance of which player takes space. [Hooker, Mentch and Zhou](https://arxiv.org/abs/1905.03151) warn that swapping dependent features can create implausible inputs. We compare retraining on reassigned motion summaries with changing their assignment after fitting. Neither operation simulates a genuine alternative round.

[XTQZZZ on Vitality](https://www.hltv.org/news/37734/xtqzzz-interview-death-of-the-french-scene-tough-period-in-g2-vitality-then-vs-now) discusses spacing and tempo as parts of a team's style. [Wang et al. on pass receiver selection](https://arxiv.org/abs/2609.04803) use a graph to represent interaction among available players alongside recent context. For the replay study, directed distances let us separate how one player's movement changed a gap from how the other player's movement changed it. This does not imply the players could see one another.

### Anticipating movement

[Coldzera on the VP match](https://www.hltv.org/news/21903/coldzera-vp-impressed-me-a-lot-playing-against-them-was-amazing) describes a late-round decision shaped by timing and expected rotations. [A trajectory forecasting study](https://arxiv.org/abs/2308.05194) examines constant velocity and history length. Together these suggest a control for replay analysis. How much of an apparent response to a teammate or opponent can we already forecast by extending a player's own movement? Proximity alone cannot establish what that player knew.

### Support that can move

[HLTV's analysis of supportive rotators](https://www.hltv.org/news/38747/why-more-and-more-igls-are-taking-up-the-supportive-rotator-role) describes how one player may be the first to help a teammate whose role keeps them in place. [Space and Control in Soccer](https://pmc.ncbi.nlm.nih.gov/articles/PMC8322620/) separates spatial influence from the value of the space. For the replay test we use each occupied location as a fixed reference, ask how much nearby support may arrive or leave and evaluate the winner separately. This is a proximity proxy. Obstructions, travel paths and the cost of leaving a different position can change the value of the same distance.

### Changing relationships

[Interactive sequential generative models for team sports](https://link.springer.com/article/10.1007/s10994-024-06648-2) models changing player roles and interaction graphs using basketball and soccer trajectories. [Ax1Le's Major interview](https://www.hltv.org/news/38602/ax1le-you-play-your-entire-career-in-one-style-now-i-had-to-adapt-and-it-wasnt-easy) describes adapting his individual style in CS2. One testable question is whether movement tells us who will be closest to each player after everyone moves. Predicting a change in nearest neighbour is a simple observable test of a changing relationship. Actual roles, coordination and knowledge remain unobserved.

### How long do relationships last?

[HLTV's viewing guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) distinguishes a team's opening setup from subsequent reactions as information arrives. [GenTac](https://arxiv.org/html/2604.11786v1) evaluates team structure alongside individual trajectory error at several forecast horizons in soccer. We borrowed two evaluation ideas. First, compare the same players across horizons so that different samples do not explain the apparent decay. Second, check how the team is connected as a group, even when no one changes status. We use only observed history at inference.

### Measuring distance on a map

[Xenopoulos, Doraiswamy and Silva](https://arxiv.org/abs/2011.01324) introduce graph distances for Counter-Strike action valuation. [HLTV's coverage of the July 2025 map changes](https://www.hltv.org/news/42341/map-and-animation-changes-headline-cs2-update) illustrates how paths between locations can change over time. We verify the navigation assets against the previous study and report results separately when graph and direct distances disagree. A matching file hash ensures reproducibility but cannot guarantee an exact match to every historical map version.

### Who changes status first?

[HLTV's opening statistics](https://www.hltv.org/stats/players/opening?csVersion=CS2) separate individual opening involvement from team outcomes. [DeepHit](https://ojs.aaai.org/index.php/AAAI/article/download/11842/11701) models competing causes and event times. We borrow the idea of competing outcomes at a fixed horizon. In each ten-second replay interval only one player can be first to leave active play, except when the sampling rate produces ties. We split target mass across tied players. This experiment requires complete follow-up and does not estimate a survival curve or account for censoring.

### Round endings and event selection

[HLTV's viewing guide](https://www.hltv.org/news/38480/how-to-watch-counter-strike) gives examples of players surviving unfavorable rounds. A roster can stay intact until the round ends, and the final seconds can also contain decisive changes. The [competing risks validation guide](https://www.bmj.com/content/377/bmj-2021-069249) distinguishes an observed competing outcome from missing follow-up. Here a recorded round ending prevents any further in-round change. We count the first roster exit if it occurs by the earlier of the horizon and the recorded end, including events on that final tick. Otherwise the outcome is no exit in that interval. Requiring ten seconds of ongoing play would exclude observed outcomes.

[Cervone et al.](https://arxiv.org/abs/1408.0777) combine player tracking with intermediate events to estimate basketball possession value. [HLTV on player impact](https://www.hltv.org/news/42763/finding-the-most-impactful-cs2-players) distinguishes individual output from round impact. The branch experiments ask whether accounting for multiple possible next events improves the winner forecast before any one event occurs.

[HLTV Singapore team profiles](https://www.hltv.org/news/46015/visualized-every-team-at-pgl-major-singapore-stage-1) include koala discussing how differences in opponent pace affect his team. The [landmarking approach to dynamic prediction](https://pubmed.ncbi.nlm.nih.gov/23086627/) suggests comparing teams still eligible at a common elapsed time. For Chimera this avoids choosing quiet windows based on how long play later stays quiet. It does not establish a causal effect of pace.

[HLTV on player roles](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes how players away from the main group affect rotations. [Fernández and Bornn](https://www.lukebornn.com/papers/fernandez_ssac_2018.pdf) distinguish occupying space from generating it for a teammate in soccer. The footprint study measures proximity to places teammates previously occupied. It cannot infer intent or assign credit for creating space.

[Marshall et al.](https://doi.org/10.1145/3555858.3555859) study short-horizon individual event prediction using CS:GO telemetry. [HLTV on opening involvement and roles](https://www.hltv.org/news/35286/is-the-entry-fragging-role-dead) explains why participating in an opening event alone gives an incomplete account of a player's role. The exit curves test whether predicted probabilities belong to particular teammates, then separately evaluate the count difference and eventual winner.

[HLTV on role definitions and resources](https://www.hltv.org/news/45980/support-of-the-year-replaces-anchor-at-hltv-awards-2026) highlights the difficulty of fitting changing responsibilities into fixed roles. The within-team comparison separately tests current player resources, prior behavior from the same half and current relative spacing.

[Rangapuram et al.](https://proceedings.mlr.press/v139/rangapuram21a) study forecasts that agree across levels of aggregation. Here the expected team counts are sums of player probabilities by construction. The net-count study asks whether explicitly scoring their difference helps.

[HLTV on players operating apart from the group](https://www.hltv.org/news/38480/how-to-watch-counter-strike) describes several possible purposes for similar positioning. [About Latent Roles in Forecasting Players in Team Sports](https://link.springer.com/article/10.1007/s11063-024-11532-0) uses roles in trajectory prediction. The widest-player study tests a narrower observable question about future separation without assigning a fixed role.

[Fine-grained expected possession value in soccer](https://link.springer.com/article/10.1007/s10994-021-05989-6) decomposes a forecast into interpretable components using tracking data. Here we estimate future separation and feed a probability-weighted summary of the players into a separate outcome estimator. Rotating the weights tests how much the correct assignment contributes beyond a richer set of team features.

[HLTV on position-adjusted ratings](https://www.hltv.org/news/38785/target-rating-identifying-over-and-under-performers-on-ct-side) puts individual performance in the context of position and map. [Hooker, Mentch and Zhou](https://arxiv.org/abs/1905.03151) explain how permutations can create unrealistic combinations of correlated features. The separation experiments therefore distinguish retraining with altered assignments from sensitivity tests on a frozen model. Neither design recreates a different choice by the actual player.

[NBK on mid-round calls](https://www.hltv.org/news/29052/nbk-every-time-we-took-a-timeout-it-was-just-to-say-stay-calm-stay-calm-just-do-what-we-do-in-practice-dont-complicate-things) describes teammates coordinating around a shared decision. That decision is unobserved in these tracking features. For the final side comparison, [work on blockwise permutation and maximum statistics](https://pmc.ncbi.nlm.nih.gov/articles/PMC4131278/) motivates keeping related contrasts together when checking the strongest result in a family. We change signs by series and preserve all observations within each series.
