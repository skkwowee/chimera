# Chimera

CS2 research, restarted from the data-cleanup checkpoint on **2026-10-14**.
Keep the demos, provenance, parser/builder fixes and historical experiments.
The world-model → language bridge → GRPO plan is parked, not the required path.
No task, model, feature set or training schedule is selected for the next study.

## Read first (in this order)

- `claude-progress.txt` top section — current state, not the historical runbook below.
- `docs/execution-checklist.md` current section — the small active design task.
- `docs/parsed-archive.md` — cleanup evidence, staged data and limitations.
- `docs/decisions-ledger.md` — reset rationale and historical results.

Old recipes, plans and audit checklists are reference material, not an active
backlog. Preserve their measurements and registered criteria; a new study needs
a separately dated specification. The reset does not make old failed or
unfinished gates pass. Consult `docs/datasheet.md` before reusing legacy data.

## Working guardrails

- Define the question, allowed information, examples, baseline and success
  criterion before choosing architecture or launching training.
- Spectator state and geometric visibility are not verified player perception.
  Rendering is parked; do not install or launch a recorder as the next step.
- Do not overwrite raw demos, parsed archives, frozen splits or old tensors.
  P2 is incomplete; the 55-round staged sample is not a canonical corpus.
- **Do not load the old 3–10 GB training blobs.** Inspect validation blobs only,
  one at a time, with `torch.load(mmap=True)`.
- Use `.venv/bin/python`; keep parsing/building at `--workers 1` on this WSL host.
- No paid compute without explicit approval. Before approved pod work, read
  `docs/pod-runbook.md`; stop pods afterward and verify `desiredStatus == EXITED`.
