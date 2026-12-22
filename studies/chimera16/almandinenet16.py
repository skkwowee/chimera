"""Almandine. Refit Yarrow on one-second updates.

Use the +64 pause with unchanged roster. Forecast the next two
seconds of each survivor's first damage race and its subsequent
outcome. The turn is measured at decision +32, gated by no earlier
unique first damage exchange. Same models, ordering, loss and
marginalization as Yarrow. All features end at the decision.
Run main comparisons for all development refits before controls.
"""

import time

import numpy as np
import torch
from almandinebank16 import load
from yarrownet16 import MAIN, OUT, SEEDS, SPLITS, TEST, K, Pivot, V, fit, inputs, labels, targets, tensor


def path(s, key):
    return OUT / f"almandinenet-{s}-{key}-local.npz"


def run(models, tests, dest, model, build=inputs, make_task=labels):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in choices:
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 2831) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :2830].reshape(-1, 10, 283)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            events = p[:, :, :70] + p[:, :, 70:].reshape(-1, 10, 3, 71)[:, :, :, :70].sum(2)
            edges = events.reshape(-1, 10, 2, 5, 7).sum((2, 4)).reshape(-1, 50)
            assert not edges[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Pivot)
