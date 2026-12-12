"""Equal-series ridge logistic benchmarks using no reserved data or downloaded packages."""

import hashlib
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from challenger import compare
from frozen import features, maps
from report import events, root, rows

torch.set_num_threads(1)
out = root / "challenger"
out.mkdir(exist_ok=True)
p = Path("outputs/chimera08")
h = np.concatenate(
    [np.load(f) for f in (p / "archive.npy", Path("outputs/chimera07/history.npy"), p / "history.npy")]
).astype(np.float32)
h[..., :2] /= 1000
e, m, c = features(h, rows[["freeze_end", "tick", "side"]].values)
avg = (e * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
mx = e.masked_fill(~m.bool()[:, :, None], -torch.inf).amax(1)
mn = e.masked_fill(~m.bool()[:, :, None], torch.inf).amin(1)
clock = torch.tensor(pd.get_dummies(rows.seconds, dtype=float).values, dtype=torch.float32)
ctx = torch.cat([c[:, :2], clock, clock * c[:, :1]], 1)
all_features = torch.cat([ctx, avg, mx, mn], 1).double()
assert torch.isfinite(all_features).all()
y = torch.tensor(rows.expanded.values, dtype=torch.float64)
arc = rows.event.isin(events)


def fit(tr, te, columns, local, reg):
    x = all_features[:, columns]
    a = x[tr]
    center = a.mean(0)
    scale = a.std(0).clamp_min(0.0001)
    z = ((x - center) / scale).clamp(-8, 8)
    z = torch.cat([torch.ones_like(z[:, :1]), z], 1)
    if local:
        z = torch.cat([z] + [z * torch.tensor((rows["map"] == mp).values[:, None]) for mp in maps], 1)
    design = z[tr]
    w = 1 / rows.iloc[tr].groupby("series").series.transform("size").to_numpy()
    w = torch.tensor(w / w.sum(), dtype=torch.float64)
    beta = torch.zeros(design.size(1), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [beta], lr=1, max_iter=350, tolerance_grad=1e-7, tolerance_change=1e-11, line_search_fn="strong_wolfe"
    )

    def objective():
        if time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
            raise SystemExit("cutoff")
        optimizer.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(design @ beta, y[tr], weight=w, reduction="sum")
            + reg * beta[1:].square().sum() / 2
        )
        loss.backward()
        return loss

    optimizer.step(objective)
    objective()
    assert beta.grad.abs().max() < 1e-4
    np.savez(out / "ridge.npz", center=center.numpy(), scale=scale.numpy(), beta=beta.detach().numpy())
    return (z[te] @ beta.detach()).sigmoid().numpy()


tr = np.flatnonzero(arc)
te = np.flatnonzero(~arc)
prob = fit(tr, te, slice(None), True, 0.01)
old = pd.read_csv(root / "ridge/predictions.csv.gz")
np.testing.assert_allclose(prob, old.selected.iloc[te], atol=1e-9)
for f in ["motion_weights.npz", "portable.py"]:
    shutil.copyfile(root / "portable" / f, out / f)
text = (root / "portable/README.md").read_text()
(out / "README.md").write_text(
    """# Chimera 09 · Frozen development candidate

Read protocol.md before use. Only NumPy is required. The following notes refer to the incumbent neural network.

"""
    + text[text.index("Supply these NumPy arrays") :]
)
for f in ["challenger.py", "protocol.md"]:
    shutil.copyfile(Path(__file__).with_name(f), out / f)
original = np.concatenate([np.load(Path("outputs") / cycle / "history.npy") for cycle in ["chimera07", "chimera08"]])
pred = []
for ix in np.array_split(np.arange(len(te)), 28):
    frame = rows.iloc[te[ix]]
    neural, blend = compare(
        original[ix], frame.side.values, frame.seconds.values, frame["map"].to_numpy(dtype=str), out
    )
    pred.append(np.column_stack([neural, blend * 2 - neural]))
replayed = np.concatenate(pred)
np.testing.assert_allclose(replayed[:, 1], prob, rtol=0, atol=3e-6)
reference = np.mean(
    [pd.read_csv(root / "motion" / f"event_{i}.csv.gz").motion_960.values[te] for i in range(5)], axis=0
)
np.testing.assert_allclose(replayed[:, 0], reference, rtol=0, atol=3e-6)
print(
    "Replayed both predictors on",
    len(te),
    "development windows. Maximum errors",
    abs(replayed[:, 0] - reference).max(),
    abs(replayed[:, 1] - prob).max(),
)
(out / "manifest.sha256").write_text(
    "".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
        for f in sorted(out.iterdir())
        if f.name != "manifest.sha256"
    )
)
