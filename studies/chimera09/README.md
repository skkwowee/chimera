# Chimera 09 — Team movement forecasting

Read [the findings](morning.md), [offline usage](portable_readme.md) and [the next test protocol](protocol.md). Run `python studies/chimera09/portable.py studies/chimera09/example.npz` from the repository root with NumPy. The checked-in model and the experimental challenger need no training data. The training and audit scripts use local caches described in [the reproduction guide](reproduce.md). Raw replays and generated run directories are excluded from Git.

## Research log

## Design

The primary comparison is map-specific versus shared heads at equal updates. The encoder is the same Deep Sets architecture. Local heads are initialized from the shared head and both losses receive equal weight. For unseen maps the shared head is used. Controls include a per-map logit offset and a 50% blend of local and shared predictions. Checkpoints at 240, 480 and 960 steps share the same optimization trajectory. Training samples series equally. Brier averages windows within series, then series within event, then events equally.

overnight.py runs five blocks of three seeds. Per block, 10 outer folds hold out one event each. Another 45 two-event exclusions allow selecting a method and checkpoint on nine inner events while keeping the outer event unseen. Final fits evaluate the previously examined Budapest and StarSeries datasets. They are development checks. report.py writes per-block predictions, choices and summaries on completion. summary.csv averages metrics across three-seed ensembles. verify.py compares the first shared checkpoint against Chimera 08.

matched.py tests 4, 8 and 12 series, sampling Mirage only, half Mirage, or other maps only. Series containing a Mirage demo are excluded from the other pool. Each series contributes one demo. Compare 112 windows per demo against all available windows for the same draws. Each of 16 draws has 10 held-out events, 3 seeds, 120/240/480 updates. Pool composition and tournament mix remain confounded. The draw-level CSV files record actual sampled demo IDs. Only compare complete draws across both sampling budgets.

## First results at 01:43

The first seed block reproduced all 30,158 archive cross-fit baseline probabilities within 1.2e-7. At 960 steps the shared and specialized models respectively scored .149318 and .147436 on the archive, .165117 and .163831 on Budapest, .158725 and .158184 on StarSeries. Preliminary, before inner selection or independent seed replication. Do not infer strategy understanding or fresh external validation. Check outputs/chimera09/verify.log, run.log, err.log, matched.log and matched.err for progress.

Follow up on whether longer training alone explains the improvement by keeping step counts equal and comparing Mirage-only training at 960 steps. Check calibration, map-specific failure cases, early-window exclusion and low-overlap temporal subsampling. Preserve unused tournament splits.

## 02:13 Pacific checkpoint

Two full blocks completed. robust.py verified all 55 held-out fold index sets per block and 110 matched draw files, including map composition, series disjointness and sample counts. An independent 240-step replay check against Chimera 08 passed (see verify.log). The first two block means at 960 steps were .149161 shared versus .147427 specialized on the archive, .165079 versus .163380 on Budapest and .158549 versus .157811 on StarSeries. The archive nested score was .147545. Ten-bin calibration error decreased from .013386 to .009819 on the archive. In sparse windows at 4, 14 and 24 seconds the StarSeries result reversed (.124246 shared versus .124675 specialized). On maps absent from training, improvements were under .00011 in both secondary datasets. Treat these as interim and exploratory. Re-run robust.py after all blocks and matched draws finish. It writes robust.csv for the full set of completed blocks.

Started mirage_control.py for the missing equal-budget Mirage-only comparison. It saves scores and predictions in outputs/chimera09/mirage_control, and checks 240 steps against cycle 08. The original and matched runs continue concurrently.

## 02:44 Pacific — primary study completed

All 2,520 fits finished at 02:39. robust.py verified inner and outer held-out IDs in all five blocks, complete row alignment, and fallback behavior on maps absent from training. The Mirage-only control completed 165 fits including a successful cycle 08 240-step replay. Each entry below is the mean of five three-seed ensemble Brier scores.

| Model | Archive | Budapest | StarSeries |
|---|---:|---:|---:|
| Mirage-only 480 | .152278 | .166766 | .158942 |
| Mirage-only 960 | .153427 | .167362 | .159425 |
| Multi-map shared 960 | .149337 | .164950 | .158603 |
| Multi-map offset 960 | .149158 | .164817 | .158694 |
| Multi-map heads 960 | .147548 | .163084 | .157816 |
| Nested selection | .147667 | .163084 | .157816 |

At equal updates, map-specific heads reduced archive Brier by .001789 (1.20%) and won nine of ten events, losing IEM Atlanta. The descriptive 95% interval was .000884 to .002675 from 20,000 paired event resamples of seed-block mean differences using seed 909. Events share training data and teams, and the research direction was chosen on these cohorts. This is exploratory. Archive log loss improved from .459706 to .453564, ten-bin absolute calibration error from .013786 to .010035. Removing early openings preserved the gain (.156540 to .155345). Sparse sampling favored heads on the archive and Budapest but favored shared on StarSeries (.123919 versus .124511). On maps absent from training, Budapest improved just .000027 and StarSeries .000225. Existing event results support specializing on known maps more strongly than extrapolating to new maps.

Two new controls are running. transfer.py simultaneously excludes the scored map and event, forcing fallback to the shared output. permutation.py uses the original three seeds and replays the real labels before 40 within-event shuffles of map IDs at demo level, holding architecture, training data and per-event map counts constant. Single-map events cannot change labels, and the permutation distribution is diagnostic. These are reanalyses of existing data, with no new validation data accessed. Outputs and logs have corresponding names under outputs/chimera09. Matched-size sampling continues.

## 03:14 Pacific — specialization boundary and matched sample sizes

When both the test event and the test map were excluded, the advantage disappeared. In 18 event-map cells across 10 events, the 960-step shared network scored .152872 versus .152936 for the shared fallback of the multi-head network (five blocks, 540 fits). The latter won only three events. Paired mean gain −.000064, descriptive 95% interval −.000133 to +.00000032. A map with no training examples cannot use a trained specialist. This isolates transfer through the common encoder. Prefer a shared baseline on genuinely new maps until tested further.

The matched study completed 8,640 fits across 16 draws. Demo selections matched between capped and uncapped samples. Across all 18 combinations of pool size, sample cap and update count, replacing half of the Mirage sample with non-Mirage demos improved overall event-average Brier. At 12 series with exactly 112 windows per demo and 240 updates, mixed training scored .154423 versus .156897 for Mirage alone (7/10 event wins). Mixed training lost on Mirage itself (.166035 vs .164196) but gained elsewhere (.150926 vs .155062). At 4 series and the same cap, extending training from 120 to 480 updates worsened the mixed score from .160131 to .205462. Overfitting is a risk in small samples. These are repeated selections from the same archive, and tournament mix still differs. Run controls_report.py for paired checks and again after all permutation fits finish.

Started motion.py to test map-independent motion features. Uses the same nine historical frames, adding the average and difference of player speeds, relative speed and speed of the pair midpoint over eight steps. Distances alone with zero padding control for network size. Separate speed and relative-motion variants measure feature contributions. All use identical batches and seeds, map heads when trained and the common fallback otherwise. The primary diagnostic is 960-step Brier with simultaneous map and event exclusion. Secondary checks use ordinary event exclusions and both previously studied tournament samples. No new raw data or reserved validation partitions are used.

## 03:44 Pacific — negative control and movement supervision

The first block's map-specific ensemble independently replayed at .147436. With identical training and architecture, none of 40 within-event label shuffles matched its Brier (shuffle mean .149289). The shuffled network's common head averaged .149468. These are retrospective controls using the same three seeds and event composition. All 320 matched sample files passed the final audit. See controls_report.py and robust.py.

Motion is still running. motion_report.py aggregates complete blocks and verifies row alignment. Early results suggest a larger benefit for previously observed maps and a possible disadvantage in opening windows on excluded maps. Inspect all five blocks before concluding. Separate opening seconds 4–10 and the later period 12–30 in any additional strict analysis.

The new joint.py experiment jointly estimates expansion, contraction and a neutral outcome using either three independent binary fits, a common model with three sigmoid outputs, or one categorical model. Expansion and contraction mean changes strictly above +100 or below −100 units in five seconds, using the same active pairs. Cached archive hashes and expansion labels were checked. The other local tournament datasets retain their previous definitions. All three arms use the same distance input, initial network, training batches, and map-aware heads. The three independent fits together cost three times as many optimization steps. Compare per-outcome Brier and the sum of all three, tracking probability coherence separately. Do not interpret the three related labels as independent evidence of strategic reasoning. This experiment reuses existing partitions. Outputs under outputs/chimera09/joint use axes window, model (independent, multilabel, categorical), checkpoint (240,480,960), outcome (expanded, contracted, neutral).

## 04:15 Pacific — frozen replication on 23 additional series

**The motion model passed its prewritten replication check.** These matches had previously been used in a separate post-plant study. They were new to this expansion experiment. The replication included the 16 already evaluated Action 010 matches and seven Action 011 training matches after excluding overlapping IDs, raw hashes and reserved validation IDs. No Action 011 confirmation examples were used. Tournament independence is unknown. Teams recur. Do not train or tune on these 23 series during this run.

I fixed the comparison in replication_plan.md before scoring, then checked all 90 saved checkpoints against earlier Budapest and StarSeries predictions. Every replay passed within 0.000002. One round had an unusable freeze time. One match included two extra zero-health records throughout, so when more than five records appeared per team at freeze end I selected the five living players. No match was dropped.

| Matched 960-step comparison | Distance-only, padded | Additional motion | Series wins |
|---|---:|---:|---:|
| 14,086 windows | .161483 | .159875 | 19/23 |
| Four familiar maps | .159392 | .157845 | 13/15 |
| Anubis, Nuke and Overpass | .165403 | .163680 | 6/8 |
| Seconds 12–30 | .172742 | .171087 | 19/23 |
| Sparse at seconds 4, 14, 24 | .134251 | .133661 | 16/23 |
| Complete horizons | .161571 | .159963 | 19/23 |

The relative reduction in mean Brier was 1.00%. The absolute reduction was .001608 (95% paired series resampling range .001066 to .002147). Sparse sampling reduced the gain to .000590 and its interval included zero (−.000239 to .001384). These intervals condition on the trained models. The original unpadded distance-only multi-head network scored .161163 compared with .162370 for a shared head. Its advantage was concentrated in openings and familiar maps. Speed only scored .160131 and relative motion only .160126.

All 1,740 motion fits are complete. Compare the secondary new-map result with the less encouraging archive stress test. Simultaneous event and map exclusion scored .153235 with motion versus .152867 padded, with motion better in only four of ten events. At seconds 12–30 motion won seven events (.158629 vs .159205). Ordinary event exclusion favored motion (.147092 vs .147692, 8/10). Budapest (.161713 vs .163318) and StarSeries (.157454 vs .158106) improved in aggregate but both reversed on sparse samples. Treat motion as the leading research candidate for these distribution mixtures. There is no uniform new-map guarantee.

Reproduce using replication_extract.py for local inputs, or use the cached windows and history under outputs/chimera09/replication. Then run replication.py, which calls frozen.py and performs no fitting. Per-series scores and intervals are in replication/results.csv and replication/all.csv. Audit results from motion_report.py are in motion/ablation_summary.csv.

## 04:44 Pacific — independent inference and connectivity study

The NumPy-only offline implementation in portable.py recomputes pair features, masked pooling and prediction directly from raw history arrays. portable_check.py exports 15 trained motion checkpoints and verifies all 70,430 three-seed group probabilities in the replication set. Maximum absolute discrepancy from the PyTorch run was 2.07e-7 or less. A player shuffle and axis reflection check passed on 100 windows. The packaged command printed 0.91920567 for the example. The ZIP is outputs/chimera09/Chimera-09-predictor.zip.

A secondary comparison averaging all 15 probabilities before scoring yielded .159397 versus .161122 for 15 distance-only models and won 19/23 series. This deployment calculation differs from the preplanned five-block accuracy comparison. Neither variant was fitted to these 23 series. Pure NumPy inference still needs the provided weights and the documented input conventions.

graph.py is now testing whether the network benefits from knowing which pairs share a teammate. See graph_plan.md for the fixed comparison. It runs solely on the development data, and its results should not replace the independently checked model without another test. joint.py is in its last block.

## 05:14 Pacific — joint prediction and calibration

All 2,175 joint fits completed. joint_report.py reconstructed each reported score and checked the class sums. The three separate binary models missed a total probability of one by 3.83 percentage points on average across the development archive. A categorical network is coherent by construction and uses one fit instead of three. Its 960-step total Brier across three outcomes was .494780 compared with .495094 after renormalizing the three independent forecasts. That small advantage reversed under simultaneous map and event exclusion (.506683 vs .506349). For expansion alone the categorical network scored .147803 versus .147508 for the standalone binary fit. There is no clear reason to change the expansion-only predictor.

calibration.py fit logit scaling, affine and opening-specific adjustments to 960-step distance heads using only inner predictions excluding the evaluation event. No method improved overall held-out archive Brier (.147548 unadjusted, .147549 scaled, .147602 affine, .147613 phase). Phase adjustment improved Budapest by .000276 and StarSeries by .000264. Keep raw probabilities. The calibration study averages ten-bin calibration errors separately per event (.029100 unadjusted), while robust.py computes error after pooling equally weighted events (.010035). These are different estimands.

phase.py is running the opening robustness controls in phase_plan.md on development data. The graph study also continues. For the next audit compare each completed 960-step study against its own matched block from motion/event_* and motion/strict_*. Aggregate within series then events then seed blocks. Leave the additional 23 matches untouched.

## 05:44 Pacific — raw-label audit and pair connectivity

A second implementation in label_audit.py read the original 64 Hz tracks for all 23 replication matches. It independently checked the active roster and nine XY frames used by each forecast. Rebuilding spread with explicit player combinations and double precision reproduced every expansion and contraction label for all 14,086 windows. Carrying forward the last live position at native resolution instead of two samples per second changed ten expansion labels. The matched motion gain remained .001592 with 19/23 series wins (paired 95% interval .001060 to .002118). On the 12,717 windows with all forecast players continuously observed alive through five seconds, the gain was .001630 with 21/23 wins. That last check conditions on the future and is only a sensitivity analysis. All comparisons used existing predictions with no refitting or tuning.

The graph study finished all 1,305 fits. Local pooling among pairs sharing a teammate lost to the equal-size global update on the primary joint exclusion test (.152923 vs .152774, 3/10 wins). The endpoint contrast scored .153196. Under event exclusion alone the global update scored .146727, local .146829 and endpoint contrast .146949, compared with .147092 for the standard motion model. Extra depth may help on these samples. There is no evidence favoring the explicit connectivity mechanism. Keep the replicated model.

The phase study was still running at this checkpoint. Rerun followups.py after all five blocks complete. history.py is running a fixed-width ablation using the same development cohorts. See history_plan.md. This study uses only cached inputs from 07 and 08. It is separate from the label audit above.

## 06:14 Pacific — phase control and replication sensitivity

The final phase comparison covered 1,305 fits. In the simultaneous exclusion test, randomly masking movement features during training made the 960-step result worse (.153634 vs .153235, 3/10 wins). Using only distances during openings on unknown maps and the motion model elsewhere scored .152459. This exploratory rule was devised after finding the early-phase weakness, and it needs a new external test. Reducing opening weight on the common head helped a little in ordinary event holdout (.146918 vs .147092). No new model is promoted.

sensitivity.py reaggregated the frozen 23-match predictions without tuning. The motion gain stayed positive when each of 17 team names was omitted in turn (.001434 to .001748), when any of seven maps was omitted (.001443 to .001729), and for every seed block (.001391 to .001914). All five possible ten-second sampling offsets gave positive mean gains, but the range was wide (.000164 to .003309). The preselected offset at seconds 4, 14 and 24 remains the main sparse check. These leave-out analyses remove matches only during scoring. They do not prove generalization to teams absent from training.

A separate training loop, refit.py, recreated the full 15 motion and 15 padded control networks using only the 52 training demos. Every model parameter was identical to its saved value. package_replication.py generated outputs/chimera09/Chimera-09-replication.zip (about 35 MB) and verified its manifest and scripts in an isolated temporary directory. The replay reproduced results.csv, all.csv, sensitivity.csv and deployed.csv byte for byte and ran the example with the standalone predictor. This package covers the main frozen replication study, while the full research bundle will cover exploratory follow-ups.

Started linear.py as a simpler baseline on the existing development folds only. It uses equal-series logistic regression with ridge regularization, side, count, time indicators and their side interactions, plus per-pair feature means, maxima and minima. It compares a shared linear rule against map-specific coefficients with a shared fallback, including a stronger-penalty sensitivity check. Standardization uses training rows only. The main comparison uses map interactions and penalty .001. No model is selected on the 23-match replication cohort.

## 06:44 Pacific — linear controls and reproducibility

The simple .001 ridge logistic model with map interactions scored .148024 on event holdout, .153405 with joint event and map exclusion, .161099 on Budapest and .159696 on StarSeries. With the stronger .01 penalty, event holdout reached .147094, virtually equal to full motion's .147092, and Budapest improved to .160693. Strict transfer worsened to .154483. This result argues for keeping a regularized linear baseline. The feature-based neural predictor has no demonstrated universal advantage over simple methods.

ridge.py now chooses between shared and map-interaction linear models at four penalties using nine inner events. It tests a fixed equal mixture with the motion network as a development diagnostic. timing.py checks a potential confound, the richer time indicators used in the linear model. See clock_plan.md. Both exclude the replication set. Training scripts now accept a CHIMERA_DEADLINE environment override for future deliberate reruns. The overnight default remains 08:46 Pacific. The compact reproduction notes are in reproduce.md.

## 07:15 Pacific — history, ensembling and split checks

All 2,175 history fits completed. Event-held-out Brier was .172790 using context only, .166446 with a snapshot, .148211 with one second, .147549 with two seconds, .147092 with four seconds and .147218 with four seconds plus the elapsed clock removed. When both event and map were held out the full model (.153235) beat one second (.153511) in 7/10 event groups, but two seconds scored .153138. Most of the measurable gain came from observing any movement.

The nested linear selection in ridge.py chose map interactions with .01 penalty for every outer fold. The fixed 50/50 blend improved on the original motion model by .000977 in ordinary event holdout (9/10 wins, better than both in 7/10). Simultaneous exclusion with that same fixed penalty yielded .152484, better than either component in eight events. The sparse version was slightly worse than neural alone in each setting. See ridge/blend_summary.csv. The ensemble is an exploratory candidate, excluded from replication scoring.

overlap.py found zero cross-cohort collisions among 4,185 early movement signatures covering all 80 series at one and 32 game unit resolution. It uses unordered inter-player distances and cannot rule out differently parsed or resampled duplicates. No new validation inputs were accessed.

## 07:44 Pacific — final timing results and frozen candidate

The last 1,305-fit timing study finished at 07:20:42 Pacific. At 960 steps, the side-specific time indicators beat the width-matched control in seven of ten event groups (.146616 vs .147039) and eight when excluding both map and event (.152716 vs .153136). The ordinary sparse-window comparison reversed (.113271 vs .112997). This is a diagnostic, not a validated replacement.

The challenger for a prospective test now has frozen weights and a written protocol. freeze.py retrained the selected .01 map-interaction logistic regression on the 52-demo development archive and verified prior outputs. The NumPy candidate reproduced probabilities for each component on 13,626 development windows within .00000014. The motion and logistic probabilities receive equal weight. No challenger test was performed on the 23 additional series. Leave those series out of future promotion decisions. The portable incumbent remains separate.

All planned studies have finished and no training workers remain. The final interpretation is in morning.md. The compact archive is built and checked with package_research.py. The dedicated predictor and replication ZIPs remain available separately.
