"""Sapphire. Before an equalizer, predict the next two changes in margin.

Train at every active gun kill. The first net change must come in
five seconds. Predict both names, the warning available and the next
change within two seconds of the first. A lumped unnamed source
covers other deaths and simultaneous casualties. Take the low slot
if multiple victims on the losing side. End classes in order are
no reply, reversal killing the first shooter, other reversal and
extension. A first jump of two or more counts as immediate extension.
Carry the last roster at round end.

Three timing classes are under one second, later with new gunfire
in that first second, later with no new gunfire in that second.
The original gun kill is excluded from the new gunfire check.
Relay competes across all actors for an early resolution, then
jointly over both remaining bins and no change. Joint normalizes
all initial changes together. Direct normalizes complete paths.
Primary strict summed Brier at unique kills putting the shooter's
side one ahead. Predict no loss first, loss followed by no change,
recovery or further loss. All results development only.
"""

import time

import numpy as np
import torch
from rubynet16 import OUT, SEEDS, SPLITS, Race, fit, load, make, task, tensor
from torch.nn import functional as F

MAIN = ("relay", "direct", "joint")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "swap", "lane", "wrong")


def path(s, key):
    return OUT / f"sapphirenet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(z["i"])
    ahead = np.zeros(n, bool)
    lag = np.full(n, 321)
    reply = np.full(n, 449)
    victim = np.full(n, 10)
    source = victim.copy()
    second = victim.copy()
    end = np.full(n, 4)
    phase = np.full(n, 3)
    count = z["live"].reshape(n, 2, 5).sum(2)
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, x, k, gun, kind, _ = events[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        death = (k >= 0) & (kind == 1)
        side = z["i"][j] // 5
        ahead[j] = (death & (dt == 0)).sum() == 1 and count[j, side] == count[j, 1 - side] + 1
        gone = (dt > 0) & (dt <= 448) & death
        if not gone.any():
            continue
        age, dead = dt[gone], k[gone]
        assert (age <= z["remaining"][j]).all() and z["live"][j, dead].all()
        delta = np.bincount(age, weights=np.where(dead < 5, -1.0, 1.0), minlength=449)
        turns = np.flatnonzero(delta)
        if not len(turns) or turns[0] > 320:
            continue
        u = turns[0]
        losing = int(delta[u] > 0)
        hit = gone & (dt == u)
        v = k[hit & (k // 5 == losing)].min()
        if hit.sum() == 1:
            a = x[hit].item()
            if a >= 0 and a // 5 != losing and gun[hit].item() > 0:
                assert z["live"][j, a]
                source[j] = a
        lag[j], victim[j] = u, v
        fired = ((dt > 0) & (dt < 64) & (gun > 0) & (kind == 2)).any()
        phase[j] = 0 if u < 64 else 1 if fired else 2
        end[j] = 0
        if abs(delta[u]) > 1:
            end[j] = 3
            reply[j] = u
        elif len(turns) > 1 and turns[1] <= u + 128:
            w = turns[1]
            reply[j] = w
            hit = gone & (dt == w)
            second[j] = k[hit & (k // 5 == int(delta[w] > 0))].min()
            end[j] = 3 if delta[w] * delta[u] > 0 else (1 if (k[hit] == source[j]).any() else 2)
    valid = lag <= 320
    label = np.where(source == 10, 5, source % 5)
    code = np.where(valid, ((phase * 10 + victim) * 6 + label) * 4 + end, 720)
    print("timing, outcome, ahead", np.bincount(phase), np.bincount(end), ahead.sum(), flush=True)
    return dict(
        code=code[:, None],
        lag=lag,
        victim=victim,
        source=source,
        end=end,
        valid=valid,
        ahead=ahead,
        phase=phase,
        reply=reply,
        second=second,
    )


class Relay(Race):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.cost = tensor(np.array([-4.75, -4.35, -5.75], "f").reshape(3, 1))
        self.ending = tensor(np.tile([0.0, -1.45, -2.3, -1.65], (3, 1, 1)).astype("f"))

    def onset(self, start):
        if self.key == "joint":
            return super().onset(start)
        first = F.pad(start[..., 0, :], (0, 1)).log_softmax(-1)
        late = F.pad(start[..., 1:, :].flatten(-2), (0, 1)).log_softmax(-1)
        return torch.cat([first[..., :60], first[..., 60:] + late], -1)


def run(models, tests, dest, model, build=make, make_task=task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 722) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :721].reshape(-1, 1, 721)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :720].reshape(-1, 3, 2, 5, 6, 4).sum((1, 5))
            live = z["live"][i].reshape(-1, 2, 5)
            assert not edges[~live].any()
            assert not (edges[:, :, :, :5] * ~live[:, ::-1, None, :]).any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Relay)
