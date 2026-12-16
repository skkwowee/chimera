"""Compare individual access to an observed objective against elapsed time alone."""

import numpy as np
import torch
from phasevalue15 import distances
from sequence15 import train
from swing15 import DEST, load_forecasts, partition, round_weights

MODES = ("ordinary", "clock", "route", "direct", "current", "peer", "reversed")
SEEDS = (113015, 114015, 115015, 116015, 117015, 118015)


def auxiliary(dist, obs, h, mode):
    age = obs[:, 0, None] - np.arange(4, -1, -1) * 2
    known = (age >= 0) & (h[:, ::4, 0, 13] > 0)
    live = h[:, ::4, :, 5] > 0
    z = dist[..., int(mode != "direct")].clip(0, 4)
    if mode == "current":
        z = np.broadcast_to(z[:, [-1]], z.shape)
    if mode == "peer":
        z = np.roll(z.reshape(len(z), 5, 2, 5), 1, axis=3).reshape(z.shape)
    if mode == "reversed":
        start = known.argmax(1)
        order = np.arange(5)[None, :]
        rev = np.where(known & (order < 4), start[:, None] + 3 - order, order)
        z = z[np.arange(len(z))[:, None], rev]
    if mode in ("ordinary", "clock"):
        z = np.zeros_like(z)
    elapsed = np.broadcast_to(age[:, :, None] / 20, z.shape)
    if mode == "ordinary":
        elapsed = np.zeros_like(elapsed)
    extra = np.stack([elapsed, z, z * elapsed], 3)
    return (extra * (live & known[:, :, None])[..., None]).astype(np.float32)


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    obs = np.load(DEST / "clock_local.npy")
    take = np.flatnonzero(h[:, -1, 0, 13] > 0)
    assert np.array_equal(take, np.flatnonzero((obs[:, 1:] != 0).any(1)))
    sub = d.iloc[take].reset_index(drop=True)
    dist = distances(sub, h[take], obs[take])
    c, x, alive = no_map(d, h, r, "cuda")
    c, x, alive = (v[take] for v in (c, x, alive))
    y = torch.tensor(sub.win.to_numpy(copy=True), device="cuda", dtype=torch.float32)
    w = torch.tensor(round_weights(sub), device="cuda", dtype=torch.float32)
    n = (take < len(dev)).sum()
    splits = []
    for fold in range(8):
        train_idx, test = partition(d, fold)
        splits.append((np.flatnonzero(np.isin(take, train_idx)), np.flatnonzero(np.isin(take, test))))
    for mode in MODES:
        aux = auxiliary(dist, obs[take], h[take], mode)
        z = torch.cat([x, torch.tensor(aux, device="cuda")[:, torch.arange(17, device="cuda") // 4]], 3)
        pred = np.full((len(SEEDS), 3, n), np.nan)
        for fold, (tr, te) in enumerate(splits):
            for i, seed in enumerate(SEEDS):
                pred[i][:, te] = train((c, z, alive), y, w, tr, te, 17, True, seed, checkpoints=(5, 8, 12))
            print(mode, fold, flush=True)
        assert np.isfinite(pred).all()
        np.save(DEST / f"phasegru-{mode}.npy", pred)


if __name__ == "__main__":
    main()
