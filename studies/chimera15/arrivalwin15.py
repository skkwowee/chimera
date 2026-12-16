"""Compare two-player access, single-player proximity and approach histories."""

import numpy as np
import torch
from sequence15 import train
from swing15 import DEST, load_forecasts, partition, round_weights
from territorywin15 import SEEDS

MODES = ("zero", "route", "direct", "snapshot", "single", "peer", "reverse")


def make(dist, active, mode):
    x = dist[..., int(mode == "direct")].clip(0, 4)
    available = x.any((1, 2, 3))
    near = np.where(active[..., None], x, 4).reshape(len(x), 5, 2, 5, 2)
    first, second = np.sort(near, axis=3)[:, :, :, :2].transpose(3, 0, 1, 2, 4)
    if mode == "single":
        second = first
    margin = first[:, :, ::-1] - second
    # First region is the one currently closer to the second arriving T player.
    flip = second[:, -1, 0, 0] > second[:, -1, 0, 1]
    summary = np.concatenate([first, second, margin], axis=2)
    summary[flip] = summary[flip, ..., ::-1]
    x[flip] = x[flip, ..., ::-1]
    individual = x * active[..., None]
    if mode == "peer":
        individual = np.roll(individual.reshape(len(x), 5, 2, 5, 2), 1, axis=3).reshape(individual.shape)
    summary = summary.reshape(len(x), 5, 12)
    valid = np.broadcast_to(available[:, None, None], (len(x), 5, 1))
    shared = np.concatenate([summary, valid, np.zeros((len(x), 5, 4), np.float32)], 2)
    result = np.concatenate([np.broadcast_to(shared[:, :, None], (len(x), 5, 10, 17)), individual], 3)
    result[~available] = 0
    if mode == "snapshot":
        result = result[:, [-1] * 5]
    if mode == "reverse":
        result = result[:, [3, 2, 1, 0, 4]]
    if mode == "zero":
        result.fill(0)
    assert np.isfinite(result).all()
    return result


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    c, x, alive = no_map(d, h, r, "cuda")
    target = torch.tensor(d.win.to_numpy(copy=True), dtype=torch.float32, device="cuda")
    w = torch.tensor(round_weights(d), dtype=torch.float32, device="cuda")
    dist = np.load(DEST / "arrival.npy", mmap_mode="r")
    active = h[:, ::4, :, 5] > 0
    for mode in MODES:
        pred = np.full((len(SEEDS), 3, len(dev)), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            aux = make(dist[fold], active, mode)
            extra = torch.as_tensor(aux, device="cuda")[:, torch.arange(17, device="cuda") // 4]
            z = torch.cat([x, extra], 3)
            for j, seed in enumerate(SEEDS):
                pred[j][:, te] = train((c, z, alive), target, w, tr, te, 17, True, seed, checkpoints=(5, 8, 12))
            print(mode, fold, flush=True)
        assert np.isfinite(pred).all()
        if mode == "zero":
            np.testing.assert_allclose(pred, np.load(DEST / "territorywin-zero.npy"), atol=1e-6, rtol=0)
        np.save(DEST / f"arrivalwin-{mode}.npy", pred)


if __name__ == "__main__":
    main()
