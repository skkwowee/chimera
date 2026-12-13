"""Local recorded-replay inference from anonymized eight-second player histories."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from expand import SEEDS, make_net, relations
from model import MAPS, features

DEFAULT = Path(__file__).resolve().parent / "weights"


@lru_cache(maxsize=12)
def load_model(folder, kind, seed):
    model = make_net("relational" if kind in ("balance", "endpoint") else kind)
    if kind in ("balance", "endpoint"):
        model.head[-1] = torch.nn.Linear(48, 3 if kind == "balance" else 5)
    with np.load(Path(folder) / f"{kind}-{seed}.npz", allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files}, strict=True)
    return model.eval()


@torch.inference_mode()
def predict(history, seconds, map_names, folder=DEFAULT):
    """Return T round win, five behaviors per live player, conditional balance, and five-class endpoint."""
    h = np.asarray(history, dtype=np.float32)
    if h.ndim != 4 or h.shape[1:] != (17, 10, 14) or not len(h) or not np.isfinite(h).all():
        raise ValueError("Expected finite history [N,17,10,14]")
    times = np.broadcast_to(seconds, (len(h),))
    maps = np.broadcast_to(map_names, (len(h),))
    if not np.isin(times, np.arange(10, 121, 5)).all() or not np.isin(maps, MAPS).all():
        raise ValueError("Unsupported map or offset")
    if np.any(np.diff((h[..., 5] > 0).astype(int), axis=1) > 0):
        raise ValueError("History crosses a roster reset")
    c, x, delta, live = features(
        torch.tensor(h), torch.tensor(times.copy()), torch.tensor(maps[:, None] == np.array(MAPS), dtype=torch.float32)
    )
    if not live.reshape(-1, 2, 5).any(-1).all():
        raise ValueError("Both sides need a living player")
    full = (c, torch.cat([x, relations(h)], -1), delta, live)
    wins = []
    actions = []
    balance = []
    endpoint = []
    for seed in SEEDS:
        wins.append(load_model(folder, "state", seed)(c, x, delta, live)[0].sigmoid().numpy())
        actions.append(load_model(folder, "relational", seed)(*full)[1].sigmoid().numpy())
        balance.append(load_model(folder, "balance", seed)(*full)[0].softmax(-1).numpy())
        endpoint.append(load_model(folder, "endpoint", seed)(*full)[0].softmax(-1).numpy())
    return dict(
        endpoint=np.mean(endpoint, axis=0),
        win=np.mean(wins, axis=0),
        behavior=np.where(live.numpy()[..., None], np.mean(actions, axis=0), np.nan),
        balance=np.mean(balance, axis=0),
    )
