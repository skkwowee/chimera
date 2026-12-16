"""Forecast round winner with competing map access at five historical observations."""

import numpy as np
import torch
from sequence15 import train
from swing15 import DEST, load_forecasts, partition, round_weights

MODES = ("zero", "route", "direct", "snapshot", "peer", "noindividual", "reverse")
SEEDS = (110015, 111015, 112015)


def features(cache, mode):
    tag = "direct" if mode == "direct" else "route"
    f = cache[tag + "_scene"]
    p = cache[tag + "_person"]
    flow = cache[tag + "_flow"].reshape(len(p), 4, 4)
    # At each frame use only the most recent sampled region observation.
    flow = np.concatenate([np.zeros_like(flow[:, :1]), flow], 1)
    if mode == "peer":
        p = np.roll(p.reshape(len(p), 5, 2, 5), 1, axis=3).reshape(p.shape)
    if mode == "noindividual":
        p = np.zeros_like(p)
    scene = np.concatenate([f, flow], 2)
    if mode == "snapshot":
        scene = scene[:, [-1] * 5].copy()
        scene[:, :, 14:] = 0
        p = p[:, [-1] * 5]
    if mode == "reverse":
        scene = scene[:, [3, 2, 1, 0, 4]]
        p = p[:, [3, 2, 1, 0, 4]]
    if mode == "zero":
        scene = np.zeros_like(scene)
        p = np.zeros_like(p)
    return scene, p


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    c, x, alive = no_map(d, h, r, "cuda")
    y = torch.as_tensor(d.win.to_numpy(copy=True), dtype=torch.float32, device="cuda")
    w = torch.as_tensor(round_weights(d), dtype=torch.float32, device="cuda")
    cache = dict(np.load(DEST / "territory.npz"))
    for mode in MODES:
        f, p = features(cache, mode)
        aux = torch.as_tensor(f * 3, device="cuda")[:, torch.arange(17, device="cuda") // 4]
        individual = torch.as_tensor(p * 10, device="cuda")[:, torch.arange(17, device="cuda") // 4]
        z = torch.cat([x, aux[:, :, None].expand(-1, -1, 10, -1), individual[..., None]], 3)
        pred = np.full((len(SEEDS), 3, len(dev)), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            for j, seed in enumerate(SEEDS):
                pred[j][:, te] = train((c, z, alive), y, w, tr, te, 17, True, seed, checkpoints=(5, 8, 12))
            print(mode, fold, flush=True)
        assert np.isfinite(pred).all()
        np.save(DEST / f"territorywin-{mode}.npy", pred)


if __name__ == "__main__":
    main()
