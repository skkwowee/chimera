"""Replay the saved models and summarize paired errors by event and map."""

from pathlib import Path

import numpy as np
import pandas as pd
import temporal
import torch

torch.set_num_threads(1)
root = Path("outputs/chimera08")
d = pd.read_csv(root / "predictions.csv")
h = np.load(root / "history.npy").astype(np.float32)
h[..., :2] /= 1000
meta = d[["freeze_end", "tick", "side"]].values
assert not d.duplicated(["demo", "tick", "side"]).any()
assert (d.tick - d.freeze_end == d.seconds * 64).all()
assert np.isfinite(h).all()
for model in ["original", "mirage", "multi"]:
    name = "learned" if model == "original" else model
    p = temporal.ensemble(root, h[:, :, ::-1], meta, name)
    np.testing.assert_allclose(p, d[model], atol=2e-6)
    assert np.all((p >= 0) & (p <= 1))
    for seed in temporal.SEEDS:
        loss = (d[f"{model}_{seed}"] - d.expanded) ** 2
        print(model, seed, loss.groupby(d.series).mean().mean())
loss = d[["original", "mirage", "multi"]].sub(d.expanded, axis=0) ** 2
by_map = loss.groupby([d["map"], d.series]).mean().groupby(level=0).mean()
print(by_map)
by_map.to_csv(root / "maps.csv")
events = pd.read_csv(root / "events.csv")
diff = (events.mirage - events.multi).values
boot = np.random.default_rng(808).choice(diff, (20000, len(diff))).mean(1)
print("Event mean gain and descriptive 95% range", diff.mean(), np.quantile(boot, [0.025, 0.975]))
print("One event removed at a time", (diff.sum() - diff) / (len(diff) - 1))

# Post hoc diagnostic. Do not use these scores as independent validation.
for label, data in [("archive", pd.read_csv(root / "crossfit.csv")), ("starseries", d)]:
    data["routed"] = np.where(data["map"].isin(["de_inferno", "de_dust2", "de_ancient"]), data.multi, data.mirage)
    err = data[["mirage", "multi", "routed"]].sub(data.expanded, axis=0).pow(2)
    group = err.groupby(data.series).mean()
    if label == "archive":
        group = group.groupby(data.groupby("series").event.first()).mean()
    print(label, group.mean().round(7).to_dict())
    group.to_csv(root / f"routed_{label}.csv")
