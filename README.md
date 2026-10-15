# Chimera

CS2 research using professional-match demos.

## Starting point — 2026-10-14

Research and design are reset to the October 3 data-cleanup checkpoint, merged
on October 5. The demos, cleanup fixes, working tools and research history stay.
The earlier world-model → language bridge → GRPO plan is parked, not mandatory.
Player-view rendering is also parked; no recorder was installed or run.

The next step is a short study proposal, not another implementation sprint:

- Pick one concrete CS2 question and the answer the system should produce.
- Specify whose perspective it uses and what information is available then.
- Inspect a few real examples to check that inputs and targets are obtainable.
- Agree on a simple baseline and success criterion before choosing a model.

[Current work](docs/execution-checklist.md) is the active checklist.
No architecture, feature set or training run is selected for the next study.

## What we have — and what it does not prove

- Original CS2 demos are retained. The pilot's parsed game-state/event bundles
  include source identities, hashes and parser provenance.
- Repaired source-path collisions in the HF archive. This fixes future rebuild
  inputs; it does not certify the already-baked historical tensors.
- A fresh `feature_schema_v2.3` builder with exact tick-grid checks and recorded
  trimming of pre-live pause prefixes. Missing gameplay samples still reject
  a round; they are not interpolated.
- A staged development sample of **41 fresh + 14 historical rounds**. This is
  an integration check, not a full training corpus or held-out benchmark.
- Historical training/evaluation tools and checkpoints. Smoke runs show that
  parts connect, not that a model understands tactics.

The legacy P2 corpus remains incomplete. Existing splits and artifacts are
unchanged. Spectator state, sight cones and sound events do **not** establish
what a player actually saw, heard or knew. No verified player-view dataset exists.
See the [cleanup record](docs/parsed-archive.md) for evidence and limitations.

## Where to start

- [Session state](claude-progress.txt) — read the current top section.
- [Current work](docs/execution-checklist.md) — active design task; old phases are historical.
- [Data cleanup](docs/parsed-archive.md) — archive schema, checks and staged examples.
- [Decisions ledger](docs/decisions-ledger.md) — reset rationale and earlier experiments.
- [Forecast diagnostic](docs/evaluation-system.md) — an existing tool, not the new study's chosen evaluation.
- [Working guardrails](CLAUDE.md) — data preservation, memory and compute limits.

Earlier recipes and designs remain in `docs/` for reference and replication.
Their original results and criteria are preserved; unfinished gates have not
passed. A new study needs its own dated specification.

The companion [demo pipeline](https://github.com/skkwowee/chimera-demo-pipeline)
handles collection and archival. This repo contains parsing, sequence-building,
modeling and evaluation tools; reusing any of them is a design choice.

## Setup

```bash
git clone https://github.com/skkwowee/chimera.git
cd chimera
uv sync

cp .env.example .env
# Edit .env with your HF_TOKEN
```

## License

MIT
