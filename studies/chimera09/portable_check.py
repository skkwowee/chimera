"""Export the 15 frozen motion models and replay without PyTorch inference."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from portable import forecast
from report import blocks, root

dest = root / "portable"
dest.mkdir(exist_ok=True)
weights = dest / "motion_weights.npz"
states = [
    torch.load(root / "motion" / f"event_10_motion_{s}.pt", map_location="cpu", weights_only=True)
    for block in blocks
    for s in block
]
np.savez_compressed(weights, **{k: np.stack([st[k].numpy() for st in states]) for k in states[0]})
d = pd.read_csv(root / "replication/windows.csv")
h = np.load(root / "replication/history.npy")
ref = pd.read_csv(root / "replication/predictions.csv.gz")
args = (d.side.values, d.seconds.values, d["map"].to_numpy(dtype=str))
out = np.concatenate(
    [forecast(h[j], *(a[j] for a in args), weights, True) for j in np.array_split(np.arange(len(h)), 28)], axis=1
)
expected = ref.motion.values.reshape(5, -1)
print("maximum absolute probability error", np.abs(out - expected).max())
np.testing.assert_allclose(out, expected, rtol=0, atol=3e-6)
idx = np.arange(100)
alt = h[idx][:, :, [4, 1, 0, 3, 2]].copy()
alt[..., :2] = alt[..., [1, 0]]
alt[..., 1] *= -1
np.testing.assert_allclose(forecast(alt, *(a[idx] for a in args), weights, True), out[:, idx], atol=3e-6, rtol=0)
p = out.mean(0)
print("15-model deployment Brier", ((d.expanded - p) ** 2).groupby(d.series).mean().mean())
print("three-seed block Brier", np.mean([((d.expanded - q) ** 2).groupby(d.series).mean().mean() for q in out]))
np.savez_compressed(dest / "example.npz", history=h[:1], side=args[0][:1], seconds=args[1][:1], map_name=args[2][:1])
print("example probability", p[0])
(dest / "portable.py").write_bytes(Path(__file__).with_name("portable.py").read_bytes())
