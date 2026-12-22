"""Brookite. Can alternative movements improve longer-range forecasts?

Use the same through-clock information as Screen with hypothetical
lateral strides, stops or momentum plus a side step. Forecast which
listener and rival first appear at ticks 64 to 96, keeping earlier and
absent appearances as the null outcome. Compare against identical input
width with all probe channels zero, refitted with the same random draws.
Also compare the new joint event to a separate direct head. Explicit
probability of a tight sequence requires a first sampled exposure
strictly before either listener fires or takes damage, and then the same
shooter-target pair qualifying on first fire. Development only.
"""

import time

import numpy as np
from brookitenet16 import OUT, SEEDS, SPLIT, F, Window, fit, forecast, load, loss, target, tensor, torch
from brookitenet16 import design as original
from brookitenet16 import path as previous
from brookiteprobe16 import PROBE

MAIN = ("fan", "zero", "tight")
TEST = ("screen", "stride", "stop", "drift", "swap", "enemy", "noear", "early", "long")


def path(s, k):
    return OUT / f"brookitepaths-{s}-{k}-local.npz"


def design(z, k):
    x, e = original(z, "silent" if k == "noear" else "screen")
    if k == "screen":
        return x, e
    a = z["probe"].copy()
    if k == "swap":
        a = a[:, ::-1].copy()
    if k == "enemy":
        alive = z["pos"][:, 2, 5:, 5] > 0
        grid = np.arange(5)
        alt = np.where(alive[:, None, :], (grid - grid[:, None] - 1) % 5, 10).argmin(2)
        a = a[np.arange(len(a))[:, None, None], np.arange(2)[None, :, None], alt[:, None, :]]
        a *= alive[:, None, :, None, None, None, None]
    for j, name in enumerate(("stride", "stop", "drift")):
        if k == "zero" or (k in ("stride", "stop", "drift") and k != name):
            a[:, :, :, :, j] = 0
    if k == "early":
        a[:, :, :, 1:] = 0
    extra = tensor(a.reshape(len(a), 2, 5, -1).astype("f"))
    return torch.cat([x, extra.amax(2)], -1), torch.cat([e[..., :-1], extra, e[..., -1:]], -1)


class Compare(Window):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.action = torch.nn.Parameter(torch.zeros(n, 32, 1, device="cuda"))
        self.choice = torch.nn.Parameter(torch.zeros(n, 24, 1, device="cuda"))
        self.score = torch.nn.Parameter(torch.zeros(n, 1, 1, device="cuda"))

    def emit(self, out, h, msg, live):
        n, b = live.shape[:2]
        p = (h @ self.action).reshape(n, b, 2, 1) + (msg @ self.choice).reshape(n, b, 2, 5)
        raw = (p.flatten(-2) + self.score - 4.8).masked_fill(~live, -1e4)
        return out, F.pad(raw, (0, 1))


def joint_loss(out, y, k):
    main, p = out
    weight = y[..., 12:].reshape(*y.shape[:3], 5, 3).sum(-1) * y[..., 7:12]
    extra = p.logsumexp(-1) - (weight.flatten(-2) * p[..., :10]).sum(-1)
    return loss(main, y, k) + 0.5 * extra.mean(1).sum()


def decode(out):
    main, p = out
    a = forecast(main)
    return torch.cat([a, p.softmax(-1)[..., :10].reshape(*a.shape[:3], 5)], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    goals = target(z)
    with np.load(PROBE) as f:
        for c in ("r", "tick"):
            np.testing.assert_array_equal(f[c], z[c])
        z["probe"] = f["probe"]
    for s in SPLIT:
        for k in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            view = goals["before" if k == "tight" else "screen"].reshape(len(z["r"]), 2, 15)
            y = tensor(np.concatenate([z["label"], z["weights"], view], -1).astype("f"))
            args = (*design(z, k), y)
            hooks = (Window, loss, forecast) if k == "screen" else (Compare, joint_loss, decode)
            q = torch.stack([fit(args, z[s], k, seed, *hooks) for seed in SEEDS]).mean(0).cpu().numpy()
            if k == "screen":
                with np.load(previous(s, k)) as f:
                    np.testing.assert_array_equal(q, f["pred"])
                print("prior exact", flush=True)
                continue
            assert q.shape == (*y.shape[:2], 64) and np.isfinite(q).all() and q.min() >= 0
            for left, right in [(29, 44), (44, 49), (49, 54), (54, 59), (59, 64)]:
                assert q[:, :, left:right].sum((1, 2)).max() <= 1.00001
            assert (q[:, :, 49:54] <= q[:, :, 44:49] + 1e-6).all()
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
