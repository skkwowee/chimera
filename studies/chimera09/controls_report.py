"""Validate matched budgets, simultaneous exclusion and paired uncertainty."""

import numpy as np
import pandas as pd
from report import blocks, events, root, rows


def interval(delta):
    draws = np.random.default_rng(909).choice(delta, (20000, len(delta))).mean(1)
    return [delta.mean(), (delta > 0).sum(), *np.quantile(draws, [0.025, 0.975])]


match = root / "matched"
f = pd.concat([pd.read_csv(file, dtype={"cap": str}) for file in sorted(match.glob("fit_*.csv"))])
q = f.query('subset=="all"')
keys = ["draw", "event", "size", "pool", "step"]
assert len(q) == 16 * 10 * 3 * 3 * 3 * 2
assert not q.duplicated(keys + ["cap"]).any() and q.groupby(keys).demos.nunique().max() == 1
paired = q.groupby(["cap", "size", "step", "event", "pool"]).brier.mean().unstack("pool")
gain = paired.mirage - paired.half
print("Mirage minus half by fixed-budget group")
print(gain.groupby(level=[0, 1, 2]).agg(["mean", lambda s: (s > 0).sum()]))
paired.to_csv(match / "paired.csv")
ref = rows[rows.event.isin(events)]
comparison = []
for b in range(len(blocks)):
    t = pd.read_csv(root / f"transfer/prediction_{b}.csv.gz")
    assert len(t) == len(ref)
    for col in ["event", "map", "seconds", "expanded"]:
        np.testing.assert_array_equal(t[col], ref[col])
    a = pd.read_csv(root / f"scores_{b}.csv", index_col=0).loc[events]
    s = pd.read_csv(root / f"transfer/scores_{b}.csv", index_col=0).loc[events]
    for e in events:
        for k, m in [("event", a), ("strict", s)]:
            comparison.append([b, e, k, m.at[e, "shared_960"], m.at[e, "heads_960"]])
res = pd.DataFrame(comparison, columns=["block", "event", "holdout", "shared", "heads"])
res.to_csv(root / "paired_transfer.csv", index=False)
for name, z in res.groupby("holdout"):
    means = z.groupby("event")[["shared", "heads"]].mean()
    print(name, means.mean().to_dict(), interval(means.shared - means.heads))
print("Event-map cells", ref.groupby(["event", "map"]).ngroups)
perms = sorted((root / "permutation").glob("scores_*.csv"))
if len(perms) == 41:
    v = pd.DataFrame([pd.read_csv(root / f"permutation/scores_{i}.csv", index_col=0).mean() for i in range(41)])
    v.to_csv(root / "permutation/summary.csv")
    print(
        "Original",
        v.iloc[0].to_dict(),
        "shuffle mean",
        v.iloc[1:].mean().to_dict(),
        "at least as good",
        sum(v.local.iloc[1:] <= v.local.iloc[0]),
    )
