"""Rebuild all final motion and padded checkpoints from the 52-demo training cache alone."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from frozen import Forecaster, features, maps

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--deadline", type=int, default=None, help="Unix time after which to stop training")
args = parser.parse_args()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
source = Path("outputs/chimera08")
saved = Path("outputs/chimera09/motion")
d = pd.read_csv(source / "archive.csv")
assert d.series.nunique() == 48 and len(d) == 30158 and d.demo_index.nunique() == 52
h = np.load(source / "archive.npy").astype(np.float32)
h[..., :2] /= 1000
e, v, c = features(h, d[["freeze_end", "tick", "side"]].values)
m = torch.tensor([maps.index(name) for name in d["map"]])
y = torch.tensor(d.expanded.values, dtype=torch.float32)
p = 1 / d.groupby("series").series.transform("size").to_numpy()
p /= p.sum()
for kind in ["padded", "motion"]:
    x = e.clone()
    if kind == "padded":
        x[:, :, 17:] = 0
    for seed in (17, 41, 83, 109, 137, 173, 191, 223, 251, 269, 307, 347, 379, 401, 433):
        gen = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = Forecaster()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for step in range(960):
            if step % 80 == 0 and args.deadline is not None and time.time() >= args.deadline:
                raise SystemExit("Reached supplied deadline")
            idx = gen.choice(len(d), size=192, p=p)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx], v[idx], c[idx], m[idx])
            error = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[idx, None].expand_as(logits))
            error.backward()
            optimizer.step()
        frozen = torch.load(saved / f"event_10_{kind}_{seed}.pt", map_location="cpu", weights_only=True)
        rebuilt = model.state_dict()
        assert frozen.keys() == rebuilt.keys()
        for key in frozen:
            torch.testing.assert_close(rebuilt[key], frozen[key], atol=0, rtol=0)
        print(kind, seed, "all parameters identical", flush=True)
print("All 30 checkpoints reproduced exactly")
