"""Anatase. Separate pair and shooter logits and test active threats.

The direct pair model reused the shooter's direct hit logit. Free gives
the pair model an independently optimized copy with equal initialization.
Active adds recent firing and stepping by opponent, including interactions
with movement and sight. Never infer what the players actually heard.
Rotate this activity among living opponents as a diagnostic. Reproduce
the original strict observer before drawing comparisons. Development only.
"""

import time

import numpy as np
from anatasenet16 import OUT, SEEDS, SPLIT, Listener, fit, load, objective, prediction, tensor, torch
from anatasenet16 import design as parent
from anatasenet16 import path as old

TEST = ("observer", "peer", "nogun", "nostep", "plain")
MAIN = ("free", "active")


def path(s, k):
    return OUT / f"anataseactive-{s}-{k}-local.npz"


class Separate(Listener):
    def __init__(self, *args):
        super().__init__(*args)
        self.extra = torch.nn.Parameter(self.head[..., 9:10].detach().clone())
        self.shift = torch.nn.Parameter(torch.zeros_like(self.bias[..., 9:10]))

    def origin(self, representation, unit):
        return (representation @ self.extra).reshape(*unit.shape[:3], 1) + self.shift + self.offset[9]


def activity(z):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, i, _, gun, kind, _ = f["events"].astype("i8").T
    query = (z["r"][:, None].astype("i8") * 10 + z["order"][:, 5:]) * 10**7 + z["tick"][:, None]
    channels = []
    for use in ((kind == 3), (kind == 2) & (gun == 1)):
        ix = use & (i >= 0)
        stamp = np.sort((10 * r[ix] + i[ix]) * 10**7 + t[ix])
        num = np.searchsorted(stamp, query[..., None] + np.array([-31, -15, 1]))
        channels.append(np.diff(num, axis=-1).clip(0, 4))
    return np.concatenate(channels, -1).astype("f")


def design(z, k):
    x, e = parent(z, "nodir" if k == "plain" else "observer")
    if k in ("observer", "free"):
        return x, e
    a = z["reports"].copy()
    live = z["pos"][:, 2, 5:, 5] > 0
    if k == "peer":
        grid = np.arange(5)
        idx = np.where(live[:, None, :], (grid - grid[:, None] - 1) % 5, 10).argmin(-1)
        a = a[np.arange(len(a))[:, None], idx]
    if k == "nostep":
        a[..., :2] = 0
    if k == "nogun":
        a[..., 2:] = 0
    a = tensor(a * live[..., None])[:, None].expand(-1, 2, -1, -1)
    near = e[..., :1]
    focus = e[..., 2:3]
    light = e[..., 30:36].amax(3, keepdim=True)
    add = torch.cat([a, a * near, a * focus, a * light], -1)
    return torch.cat([x, add.amax(2)], -1), torch.cat([e[..., :-1], add, e[..., -1:]], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    z["reports"] = activity(z)
    y = tensor(np.concatenate([z["label"], z["weights"]], -1).astype("f"))
    valid = z["pos"][:, 2, 5:, 5] > 0
    for s in SPLIT:
        for k in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            x, e = design(z, k)
            share = z[s][0].astype(float) @ valid / z[s][0].sum(1, keepdims=True)
            assert (share > 0.01).all() and (share < 0.99).all()
            preds = [
                fit((x, e, y), z[s], k, seed, Listener if k == "observer" else Separate, objective, prediction)
                for seed in SEEDS
            ]
            q = torch.stack(preds).mean(0).cpu().numpy()
            assert q.shape == (*y.shape[:2], 29) and np.isfinite(q).all() and q.min() >= 0
            assert (q[..., :14].sum(1) <= 1.00001).all()
            assert not (q[..., 14:19] * ~valid[:, None]).any()
            np.testing.assert_allclose(q[..., 14:19].sum(2), q[..., 1], atol=2e-7)
            np.testing.assert_allclose(q[..., 24:29].sum(2), q[..., 3], atol=2e-7)
            if k == "observer":
                with np.load(old(s, k)) as f:
                    np.testing.assert_array_equal(q, f["pred"])
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
