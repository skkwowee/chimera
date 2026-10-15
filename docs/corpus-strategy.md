# Corpus Strategy (2026-07-19)

> **Historical plan — parked by the 2026-10-14 research/design reset.**
> Do not launch its scrape, patch or rebuild sequence automatically. Recorded
> defects and provenance still matter; see the [cleanup record](parsed-archive.md)
> and [current work](execution-checklist.md) before changing data.

This is the canonical home for the corpus's future: what happens to it now, what waits behind armed triggers, and what has been rejected. Read it before any scrape, bake, storage, or split decision. It synthesizes six red-teamed dimensions (source, cadence-representation, schema, scale, storage-provenance, split-ood) and the owner's decisions of 2026-07-19.

---

## 1. Runbook [1]: patch-in-place stands — three amendments, one corrected justification

Every dimension independently re-confirms patch-in-place as the correct immediate move. Nothing below blocks, reorders, or moots it. What changed is *why* it is right and *how* it must run.

**The corrected justification.** The claim "full re-bake impossible: ~65/92 matches HF-only" is false, verified live. 224 raw `.dem` (109.7 GB) persist on `skkwowee/chimera-cs2/demos/`, covering 171/171 stems for the 70 pipeline matches; all 81 local stems also exist on HF by name (76 byte-identical, 5 same-name-different-content). All 92 matches are re-bakeable, and the split is 70 HF + 22 local, not ~65/27. Patch-in-place is right because it is ~100× cheaper (~1h CPU versus ~110 GB download plus 20–40 CPU-h of parsing — parse intermediates were not archived) and reopens no knobs — not because there is no alternative. That one false fact was mis-pricing every downstream corpus decision; §2 row 2 propagates the correction.

**Amendments to [1]** (all cheap, none reorder it):

1. **Hard precondition — pre-patch snapshot.** The merged train/val v2m+v3m blobs (~28 GB) plus `split_manifest_v2.json` are the *actual* single-copy irreversible asset (WSL disk only, nothing on HF) — and [1] mutates them in place. Snapshot before patching (local copy minimum; HF/B2 preferred); archive the patched blobs and manifest after.
2. **Patch lineage stamping.** `patch_corpus.py` must write {script sha, transforms, blob sha256 pre/post, date} into the blobs and the new corpus manifest — otherwise the exact tensors R1 trains on become provenance orphans.
3. **Widened validation plus a join-key assertion.** Validate against at least one HF-era match (download, re-bake with the v2.1 builder, diff) in addition to at least one local-era match — the 143 HF-era stems have never been locally verified. Add the two-line check that every blob meta carries `match_id` and the set equals the 92 split-manifest keys. This diff doubles as the v2.1 builder's correctness certificate, so no stage-2 baking of anything new happens until [1] validates.

[1]'s validation reads the same local 64-tick parquets the aliasing audit needs — run both in one session.

---

## 2. Decisions now (this week; all CPU/bandwidth; none block [1]–[7])

| # | Action | Cost | Protects |
|---|--------|------|----------|
| 1 | **Pre-patch blob snapshot** (precondition of [1], see §1). Per owner decision 2026-07-19 it also carries — replacing a standalone upload — the 5 content-distinct local demos (~2.9 GB) under collision-safe event-qualified names (never overwrite existing `demos/` paths), and deletes the 4 `Zone.Identifier` junk files. | ~28 GB copy + ~2.9 GB upload, hours | The only truly irreversible corpus asset; completes 92/92 demo redundancy without corrupting it |
| 2 | **Correct the record everywhere** (claude-progress.txt, datasheet §1, MEMORY.md): re-bake is feasible, not impossible; the split is 70+22; filename is not a unique match key (5 proven cross-event collisions; key on sha256 + HLTV id) | ~1h docs | Removes a reviewer-falsifiable false claim from the datasheet; re-prices all triggers |
| 3 | **Split-integrity audit of the 5 divergent stems** (e.g. spirit-vs-vitality-m1-mirage: 945 MB local vs 654 MB HF) — the same game re-encoded would defeat the dedup key and put rounds on both sides of the split | 30 min | Datasheet §3 dedup/split PASS |
| 4 | **Aliasing audit (weak-link #10)** — no re-parse needed: 81 local matches already have full 64-tick parquets. Measure % direction reversals invisible at 8Hz, sub-sample displacement energy, peek onset-to-apex vs 125 ms; map-stratified. **Commit metric definitions and both trigger thresholds before computing.** Write the result into datasheet §6. **Status 2026-07-26: OPEN** — not run; no metric definitions/thresholds committed; datasheet §6 sampling-rate checkbox still TODO. | Hours, $0 | Closes the open TODO with a number; arms the 16Hz trigger with evidence |
| 5 | **Fix `build_tick_sequences.py:918`** — derive `tickrate_hz` from 64/downsample, not hardcoded 8 (plus the line-846 print). **Status 2026-07-26: DONE** — both lines landed (`64 // args.downsample` at the schema write and the bake-header print); tests green. | Minutes | Any future 16Hz bake would stamp false provenance |
| 6 | **S-tier archival scrape** — owner-approved 2026-07-19 and launched the same day: `chimera-demo run --stars 4` (S-tier only), stage-1 only — demos to HF, nothing baked, nothing merged. Runs via `scripts_stier_loop.sh` in the demo-pipeline repo: 8 matches/pass, 90-min pacing, 40-pass cap, `STOP_SCRAPE` to halt. Honest EV: ~14 effective epochs per [H9] makes trigger-fire plausible, not certain. | ~$0, background | Insures the fragile scrape channel (Cloudflare/JA3); pre-positions plausible scale-out |
| 7 | **Write the scale band into the T-SCALE trigger**: one documented step to 300–400 matches (800 = ceiling); Knob 6's 25k steps fixed at every size; map-mix pinned, overpass held out; the anubis/MAP_VOCAB fix is explicitly **excluded** from the scale re-bake (separate defect-fix event) | 30 min | Makes the future scale event pre-registered, single-variable |
| 8 | **Pre-register the tier-OOD eval spec in datasheet §6**: FACEIT via own pipeline, same v2.1 builder; ~30–50 lvl-10 + ~30–50 lvl-4–6; 5 training maps; eval-only; Knob 7 probe protocol; plus a contemporaneous HLTV pro control slice (separates tier from patch/meta drift), a defined tier statistic (lobby-median level + in-band fraction), the predicted direction written before R1 (degradation is expected and thesis-consistent), and FACEIT tensors staying private (redistribution terms unpublished) | 45 min | Pre-registration vs post-hoc rescue |
| 9 | **Write the v5 pre-registration stub** (renamed — "v4" is already pre-registered as the velocity add): smoke/molly volumes (~20 global dims), flash_duration, active-weapon+reload, bomb_z; TTL-noise caveat; per-channel gates; a **masked-equivalence gate** (masked-v5 must reproduce patched-v2m or the ablation is within-bake only, +$15–30 masked-baseline arm); persist parse intermediates to HF during the bake. **Status 2026-07-26: OPEN** — no v5 pre-registration stub exists anywhere in docs/. | ~1h doc | Kills "post-hoc schema fishing"; retires the re-parse cost class permanently |
| 10 | **Land the corpus_manifest v1 spec** (see §4) plus the pipeline change: upload per-match parquet + event JSON going forward (~12–50 MB/match); explicitly decide props-v2 (grenade + velocity props in archive parse) rather than drift | 1–2h code | NeurIPS reproducibility contract |
| 11 | **Build `exam_manifest.json`** (92 matches → teams/event/event_date/stars/source; hand-enter ~12 event dates — `date_unix` is empty 0/70; ~2–3h for the 22 local pseudo-matches via HLTV lookup; flag possible merged-series pseudo-matches) and pre-register the exam rows and numeric triggers (see §5) | ~0.5–1 day, $0 | Team/temporal defensibility at manifest-only cost |
| 12 | **Record negative-source rationales in the datasheet**: PureSkill csds (parser-provenance confound), ESTA/CS:GO-era (wrong game/parser/schema). **Status 2026-07-26: OPEN** — datasheet.md contains no PureSkill/ESTA mention. | 15 min | Stops future "time-saving" shortcuts |
| 13 | **Absorb into runbook [4]**: a pre-registered secondary 64Hz-truth-scored column for decision-frame predictions (local val rounds; the primary 8Hz metric is unchanged and never replaced) | Near-zero | Kills "your metric is aliased too" |

The training-source strategy itself is unchanged: pro HLTV only. The bedrock argument — every downstream stage samples futures from the behavioral prior, so demonstrator quality is load-bearing — survived two rounds of attack intact.

---

## 3. Armed triggers (deferred; none execute now)

| Change | Trigger | Cost class | Knob impact |
|---|---|---|---|
| **Tier-OOD eval bake** (FACEIT lvl-10 + lvl-4–6, eval-only) | Paper assembly or first reviewer-risk assessment; gated on Downloads approval OR HLTV tier-2/3 fallback | New-scrape + bake, eval-only; ~3–6 days + <$10 CPU | None — pre-sanctioned by datasheet §6; tier lives in eval manifest, not tensor |
| **T-SCALE pro scale-out** (→300–400 matches) | Runbook [6] dense curve still improving at 100% of matches | Re-scrape (already pre-positioned by the running S-tier scrape) + full re-bake of both schemas | Reopens **Knob 4 counts + Knob 7 ceiling** (written re-lock, ceiling retrained on 4090); Knob 6 budget stays fixed; anubis excluded |
| **T-SATURATE** | Curve flat 50%→100% | $0 | Stop scraping, certify 92, retire weak-link #6 |
| **16Hz matched-subset ablation** | Audit shows >20% turn-bucket reversals invisible at 8Hz, OR R1 turn-frame fails baselines AND audit >10% (both thresholds committed pre-compute) | Subset re-bake (local parquets, downsample-4) + 2 runs, ~$20–40 or local 4090 | None as side-by-side; a **canonical** 16Hz switch, if earned (beats R1 3-seed noise band), reopens Knobs 1/5-binding/6 |
| **v5 superset bake** (smoke/molly, flash, weapon, bomb_z + 16Hz sidecar) | Utility-gap diagnostic (post-R1, pre-registered margin) OR the 16Hz ablation trigger — either runs the bake; **which channels get reported is per-channel gated** | One batched re-bake: ~110 GB streamed + 3–6 CPU-days (v3 raycast, --workers 1) + $20–55 pod | Extends Knob 2 via the masked-equivalence gate; velocity stays OUT (Knob 3, blob-derivable, needs no bake ever) |
| **Parquet backfill, 70 HF matches** | 16Hz ablation or velocity gate firing | ~110 GB download + ~1 CPU-day (streamable) | None. Cannot serve weak-link #12 (props-v1 has no grenade props — that needs the demo re-parse above) |
| **Team-holdout retrain arm** | LOTO probe drop CI-separated for ≥3 of top-8 teams, OR frequency slope p<0.01 after win-rate covariate | 1 pod run ~$8–15 | Written, dated **amendment** to Knob 4's ~$20 budget clause (not "executing the lock"); 6-map ID-ceiling stays pinned as rebuttal contingency |
| **Temporal-cutoff retrain arm** | Future-event eval pack (Option F) degrades CI-separated vs ID val row | 1–2 pod runs (size-matched control mandatory — era confounds source) | Same amendment route; canonical split never re-cut |
| **T3: mixed-tier TRAINING** | Scaling curve demands data beyond HLTV supply AND C1 already answered on pro corpus | Full pivot: new ingest, full re-bake, all arms re-run | Formal paper-pivot: reopens Knobs 2/4/7 in writing + fresh ceiling |
| **Synthetic bot data** | Reviewer disputes physics-vs-tactics attribution AND CHANGE B baseline insufficient | ~1–2 days server setup | Never trains. Diagnostic only |
| **Cold-mirror escalation** | Any HF storage/moderation email | $0.66/mo B2 | None |

---

## 4. corpus_manifest v1 — the reproducibility contract

Sidecar to the blobs; written by the bake pipeline and by `patch_corpus.py`. Required fields:

- **`corpus_version`** — semver, e.g. `2.1.0+patch1`
- **Per-match source inventory** — `{match_id, HLTV match id/URL, event, demo filenames + sha256}` (sha256 free from HF LFS OIDs; sha256 + HLTV id are the match key — filename is proven non-unique)
- **Parser record** — demoparser2 version (≥0.41.3 pinned), awpy version, exact `player_props` list
- **Builder record** — `schema_version, builder_commit, builder_dirty, pipeline_commit, downsample, baked_at` (tickrate derived, per the line-918 fix)
- **Patch lineage** — ordered list of `{script, script_sha, transforms, blob sha256 pre/post, date}`
- **Split record** — seed=0, val_frac=0.15, unit=match, dedup key, split_manifest hash
- **Exclusion record** — D1/D2 mask version, clean_blob version, per-map round counts
- **Dist-edges version** + fit-script hash (after runbook [2])
- **Archive-substrate schema version** — parquet tier props-v1 = X/Y/Z/health/armor/helmet/defuser/inventory/equip/balance/yaw/pitch (no grenade, no velocity); props-v2, if adopted, recorded here to prevent a silent heterogeneous substrate
- **Pointer** to the datasheet defect registry

---

## 5. Exam rows to pre-register now (manifest-only cost, all non-gating, frozen Knob-7 probe protocol — no protocol fork)

1. **Leave-one-team-out outcome probe** (top-8 teams) — defends the keystone (C1) against "probe memorizes team priors"; the strongest no-retrain memorization instrument.
2. **Team-ID linear probe on frozen latents** (chance = 1/23, permutation control) — memorization meter.
3. **Probe-correctness vs team-train-frequency regression** — with team win-rate as covariate (the raw slope is strength-confounded).
4. **Leave-one-event-out probe row** (11 HF events) — better-powered and more exogenous than any team slice; near-free from the same manifest.
5. **Era-composition disclosure table** — disclosure only; the "newest-era val row" is dead as a trigger (2 val matches cannot CI-separate anything).
6. **Option F — future-event eval pack**: pre-register now; 5–10 matches from events strictly after the corpus freeze (Cologne playoffs land on HLTV within weeks), scraped with the existing pipeline, baked v2.1, never trains, non-gating. A true temporal holdout with 3–6× the power of any val slice, ~$0. **This is the temporal-axis carrier**, replacing the confounded temporal-cutoff design as the first line.

Plus the **cannot-say scope lines** in the datasheet: the probe-level exam does not test pretraining-level team leakage (the world model saw every team); the paper must not imply team-invariance regardless of exam outcomes. Disclose top-team concentration (Vitality 20/92, NaVi 19/92; val = 14 matches, not 12; G2 = 9).

---

## 6. Explicitly rejected

| Rejected | One-line reason |
|---|---|
| FACEIT Downloads application (the tier-OOD measurement) | Owner 2026-07-19: tier-OOD parked permanently — the paper answers the pro-only objection via scope wording; the HLTV tier-2/3 (stars-0/qualifiers) fallback is likewise declined, since the quality bar is S-tier only. |
| Paid storage — HF PRO ($9/mo) and/or B2 mirror | Owner 2026-07-19: no recurring spend. Free HF stays primary despite its official best-effort status (~150 GB rides on it); the cold-mirror trigger stays armed solely on a storage-warning email. |
| Standalone upload of the 5 unique local demos | Owner 2026-07-19: not as its own event — folded into the pre-patch snapshot (§2 row 1). |
| Mixed-tier **training** corpus (FACEIT) as an increment | Corrupts the behavioral prior every downstream stage samples from, and silently invalidates Knobs 2/4/7 — it is a different paper (survives only as the T3 pivot). |
| Scrims / community servers | No access channel exists for a solo researcher; worst-in-class labels; killed, not deferred. |
| Synthetic bot rollouts as training data | Anti-thesis: prediction of bots teaches bot-ness; physics content already densely supervised. |
| 16Hz-now full re-bake | Reopens Knobs 1/5/6 with zero evidence in hand, doubles blobs past the 22 GB workflow, delays R1 1–2 weeks — feasible ≠ justified. |
| Adaptive/event-triggered corpus cadence | Circular (dataset depends on the model) and destroys Knob 1's fixed-dt semantics; the surprise clock stays an eval instrument. |
| Event-tokens as model inputs | Contradicts first-principles Step 2 — presupposes exactly the abstractions C1 needs to emerge, and leaks outcome-timed probe targets. |
| Folding v5 channels into the current patch (pre-R1) | Breaks [1]'s dim-preservation, unlocks Knob 2 with no gate fired, delays the existential C1 test. |
| Pre-emptive scrape+bake+**merge** (b-full) | Silently changes pre-registered counts and Knob 2's bit-identical clause before evidence; bakes with an uncertified builder. |
| By-name backfill of "53 missing" local demos | The files aren't missing (81/81 on HF), and by-name upload would overwrite 5 load-bearing same-name-different-content demos. |
| PureSkill csds as the lower-tier set | Parsed-only, raw .dem deleted — a tier shift would be confounded with feature-pipeline provenance. |
| ESTA / CS:GO-era datasets | Wrong game, parser, and schema. |
| LAN-vs-online exam axis | Not constructible — the corpus is 100% LAN/studio-LAN. |
| Newest-era val row as a temporal trigger | Dead trigger: 2 val matches; superseded by the future-event pack (Option F). |
| Door/breakable entity states | No awpy support; nuke-niche tactical surface. |
| Bundling anubis/MAP_VOCAB into the scale re-bake | Confounds the pre-registered data-scaling claim with a map-set change; ships as its own defect-fix event. |

---

**The organizing asymmetry:** HLTV is a permanent, backfillable archive — every expensive pro-data decision can wait behind measured triggers. FACEIT is a rolling 30-day window (prospective-only, no backfill) behind a discretionary application; the one time-sensitive corpus action was that free application, and the owner declined it. The one genuinely irreversible asset was never the demos: it is the merged training blobs on a single WSL disk, which runbook [1] is about to mutate — snapshot first.
