"""Beryl. A quiet half second with a newly exposed opponent.

Reuse Yarrow's screen-conditioned hazard at +64 and integrate the
first new estimated screen within the next half second. Require
both players to refrain from firing and taking or dealing opposing
firearm damage through that half second. No event, tie or other
early damage rules follow Almandine. Window makes later exchange
odds depend on the orientation and identity of the new screen.
Separate disconnects the shift while keeping identical supervision.
Primary is the joint summed Brier over ten oriented openings leading
to a later exchange with the same opponent and null. Development only.

Run a separate strict Pivot control reversing only route projection,
preserving present partner inputs. It uses Almandine's output layout.
"""

import time

import numpy as np
import torch
from almandinenet16 import OUT, SEEDS, SPLITS, K, Pivot, V, fit, inputs, labels, load, targets, tensor
from berylnet16 import build, rays
from berylopen16 import BANK
from dahliabank16 import REV
from yarrowwindow16 import Window

MAIN = ("window", "separate")


def path(s, key):
    return OUT / f"berylwindow-{s}-{key}-local.npz"


class Opening(Window):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de - 1, dz, key)

    def forward(self, x, e, z, live, op, offset):
        # Last channel is binary before centering. Its training
        # prevalence is strictly between zero and one in every fold.
        mask = e[..., -1].view(*live.shape, 1, 5) > 0
        early, base, change, eye, fate, value = super().forward(x, e[..., :-1], z, live, op, offset)
        current = mask.expand(*live.shape, 2, 5).flatten(-2)
        eye = eye.masked_fill(torch.nn.functional.pad(current, (0, 1)), -1.0e4).log_softmax(-1)
        return early, base, change, eye, fate, value


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    old = labels(z, v, t)
    with np.load(BANK) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        look = f["clean"]
    y = (old[0], tensor(look), old[2])
    at = z["geom"][:, 1, V, K, 3].astype(bool)
    mask = at | at[:, REV]
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in MAIN + (("reverse",) if s == "strict" else ()):
            now = time.monotonic()
            rev = key == "reverse"
            if rev:
                args = inputs(dict(z, rays=rays(z)[:, :, [0, 5, 6, 7, 8]]), "pivot")
            else:
                a, e, b, live, op = build(z, "pivot")
                for h in tr:
                    assert mask[h].any() and (z["live"][h][:, V] & z["live"][h][:, K] & ~mask[h]).any()
                args = a, torch.cat([e, tensor(mask[:, :, None].astype("f"))], -1), b, live, op
            pred = (
                torch.stack(
                    [
                        fit(args, old if rev else y, prior, (tr, te), key, seed, model_type=Pivot if rev else Opening)
                        for seed in SEEDS
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.min() >= 0 and np.isfinite(pred).all()
            if rev:
                assert pred.shape == (len(i), 2831)
                np.testing.assert_allclose(pred[:, :2830].reshape(-1, 10, 283).sum(2), 1, atol=2.0e-6)
            else:
                assert pred.shape == (len(i), 1621)
                q = pred[:, :1620].reshape(-1, 10, 162)
                p = q[:, :, :141]
                np.testing.assert_allclose(q[:, :, 141:152].sum(2), p[:, :, 70:].sum(2), atol=2.0e-6)
                np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
                edges = p[:, :, :140].reshape(-1, 10, 2, 2, 5, 7).sum((2, 3, 5)).reshape(-1, 50)
                eye = q[:, :, 141:151].reshape(-1, 10, 2, 5).sum(2).reshape(-1, 50)
                assert not eye[mask[i]].any()
                assert not (edges + eye)[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(path(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
