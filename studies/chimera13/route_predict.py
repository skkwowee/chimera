"""Offline inference. Returns five probabilities in the Chimera 12 endpoint order."""

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera12"))
from expand import relations
from geometry import distances, graph
from model import MAPS, tensors
from run import OUT, ROOT, SEEDS, make_net, replace

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=2)
def mesh(name):
    path = Path.home() / ".awpy/navs" / f"de_{name}.json"
    hashes = json.loads((HERE / "geometry.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]["sha256"]:
        raise ValueError("Map version mismatch")
    return graph(path)


@lru_cache(maxsize=3)
def model(seed):
    m = make_net("relational")
    m.head[-1] = torch.nn.Linear(48, 5)
    with np.load(HERE / "weights" / f"route-{seed}.npz", allow_pickle=False) as z:
        m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return m.eval()


@torch.inference_mode()
def predict(history, seconds, map_names):
    h = np.asarray(history, dtype=np.float32)
    if h.ndim != 4 or h.shape[1:] != (17, 10, 14) or not len(h) or not np.isfinite(h).all():
        raise ValueError("Expected finite [N,17,10,14]")
    d = pd.DataFrame(dict(seconds=np.broadcast_to(seconds, len(h)), map=np.broadcast_to(map_names, len(h))))
    if not d["map"].isin(MAPS).all() or not d.seconds.isin(range(10, 121, 5)).all():
        raise ValueError("Unknown map or offset")
    if np.any(np.diff((h[..., 5] > 0).astype(int), axis=1) > 0):
        raise ValueError("History crosses a roster reset")
    c, x, delta, live = tensors(d, h, "cpu")
    if not live.reshape(-1, 2, 5).any(-1).all():
        raise ValueError("Both teams need a living player")
    route = np.empty((*h.shape[:3], 4), dtype=np.float32)
    for name, g in d.groupby("map"):
        f, _ = distances(h[g.index].reshape(-1, 10, 14), *mesh(name))
        route[g.index] = f.reshape(-1, 17, 10, 4)
    full = replace((c, torch.cat([x, relations(h)], -1), delta, live), torch.from_numpy(route))
    return np.mean([model(s)(*full)[0].softmax(1).numpy() for s in SEEDS], axis=0)


if __name__ == "__main__":
    with np.load(OUT / "equivalence.npz") as z:
        ix = z["idx"]
        h = np.load(ROOT / "history.npy", mmap_mode="r")[ix]
        d = pd.read_csv(ROOT / "rows.csv").iloc[ix]
        p = predict(h, d.seconds.values, d["map"].values)
        np.testing.assert_allclose(p, z["p"], atol=2e-6, rtol=0)
        print("max discrepancy", abs(p - z["p"]).max())
