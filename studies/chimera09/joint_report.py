"""Joint movement scores and probability coherence. Normalize as an additional diagnostic."""

import numpy as np
import pandas as pd
from report import blocks, events, root, rows

out = root / "joint"
d = rows.copy()
d["contracted"] = np.load(out / "contracted.npy")
d["neutral"] = 1 - d.expanded - d.contracted
tasks = ["expanded", "contracted", "neutral"]
results = []
for mode in ["event", "strict"]:
    for b in range(len(blocks)):
        z = np.load(out / f"{mode}_{b}.npz")
        ix = z["ids"]
        np.testing.assert_array_equal(
            ix, np.arange(len(d)) if mode == "event" else np.flatnonzero(d.event.isin(events))
        )
        y = d.iloc[ix][tasks].to_numpy()
        pred = z["p"]
        assert pred.shape == (len(ix), 3, 3, 3) and np.isfinite(pred).all()
        assert np.all((pred >= 0) & (pred <= 1))
        np.testing.assert_allclose(pred[:, 2].sum(-1), 1, atol=2e-6)
        reference = pd.read_csv(out / f"{mode}_{b}.csv")
        for j, step in enumerate([240, 480, 960]):
            for k, name in enumerate(["independent", "multilabel", "categorical"]):
                q = pred[:, k, j]
                for normalize in [False, True]:
                    if normalize and name == "categorical":
                        continue
                    p = q / q.sum(1, keepdims=True) if normalize else q
                    f = pd.DataFrame((p - y) ** 2, columns=tasks, index=ix)
                    f["total"] = f.sum(axis=1)
                    f["deviation"] = abs(p.sum(1) - 1)
                    f["logloss"] = (
                        -(y * np.log(np.clip(p, 1e-8, 1))).sum(1) if normalize or name == "categorical" else np.nan
                    )
                    t = f.groupby([d.event, d.series]).mean().groupby(level=0).mean()
                    if not normalize:
                        ref = reference[(reference.steps == step) & (reference.model == name)].set_index("event")
                        np.testing.assert_allclose(t[tasks], ref.loc[t.index, tasks], atol=1e-7)
                    t["model"] = name + ("_normalized" if normalize else "")
                    t["mode"] = mode
                    t["steps"] = step
                    t["block"] = b
                    results.append(t.reset_index())
r = pd.concat(results)
r.to_csv(out / "metrics.csv", index=False)
r["cohort"] = r.event.where(~r.event.isin(events), "archive")
tab = r.groupby(["mode", "cohort", "steps", "model"])[tasks + ["total", "deviation", "logloss"]].mean()
tab.to_csv(out / "summary.csv")
print(tab.xs(960, level="steps").round(6).to_string())
