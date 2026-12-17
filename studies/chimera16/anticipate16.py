"""Train noMapPool to anticipate six player-level interaction outcomes."""

import sys

import numpy as np
import torch
from history16 import DEST, OUT, development, folds, load_forecasts, windows
from revise16 import events
from social16 import peer_index
from torch import nn
from value16 import future

# isort: split
import coordinate14
import joint14
from features14 import ROOT


class Extra(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head
        self.weight = nn.Parameter(torch.zeros(6, 32))
        self.bias = nn.Parameter(torch.zeros(6))

    def forward(self, x):
        v = self.head[:-1](x)
        return torch.cat([self.head[-1](v), nn.functional.linear(v, self.weight, self.bias)], -1)


def factory(kind, width, context_size, horizons):
    assert horizons
    model = joint14.Joint(kind, width, context_size, horizons=False)
    model.player = Extra(model.player)
    return model


def outcomes(d, h):
    nxt = future(windows(d, h)[0])[5]
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    live = h[:, -1, :, 5] > 0
    y = np.full((len(d), 10, 6), -1, np.float32)
    for ix in np.array_split(np.flatnonzero(nxt >= 0), 48):
        a = links[nxt[ix], -10:]
        follow = events(a)
        prev = np.concatenate([np.zeros_like(a[:, :1]), np.maximum.accumulate(a[:, :-1], axis=1)], 1)
        ret = a & prev.transpose(0, 1, 3, 2)
        shared = a & ((prev.sum(2, keepdims=True) - prev) > 0)
        y[ix] = np.stack(
            [a.any((1, 3)), a.any((1, 2)), follow.any((1, 3)), follow.any((1, 2)), ret.any((1, 3)), shared.any((1, 3))],
            -1,
        )
    y[~live] = -1
    assert np.array_equal(y[..., 0] >= 0, live & (nxt[:, None] >= 0))
    return nxt, y


PARENT = [0, 1, 0, 0]


def run(test, maps, conditional=False):
    profile = "conditional" if conditional else "anticipate"
    split = "maps" if maps else "teams"
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    inputs = coordinate14.no_map(d.assign(win=-1), h, r, device)
    nxt, truth = outcomes(d, h)
    if conditional:
        parent = truth[..., PARENT]
        assert (truth[..., 2:] <= parent).all()
        truth[..., 2:] = np.where(parent == 1, truth[..., 2:], -1)
    peer = peer_index(h[:, -1, :, 5] > 0)
    rotated = truth[np.arange(len(d))[:, None], peer]
    np.testing.assert_array_equal(rotated.reshape(-1, 2, 5, 6).sum(2), truth.reshape(-1, 2, 5, 6).sum(2))
    basic = truth.copy()
    basic[..., 2:] = -1
    modes = dict(person=truth, peer=rotated, event=basic, empty=np.full_like(truth, -1))
    result = {k: np.full((3, n), np.nan, np.float32) for k in modes}
    forecasts = {k: np.full((3, n, 10, 6), np.nan, np.float32) for k in modes}
    if conditional and not test:
        for key in ("event", "empty"):
            del modes[key]
            for suffix, bank in [("parts", result), ("events", forecasts)]:
                bank[key] = np.load(OUT / f"anticipate-{split}-{suffix}.npz")[key]
    for fold, name, tr, te in folds(d, maps):
        assert np.isin(nxt[tr], np.r_[tr, -1]).all()
        if test:
            tr, te = tr[:512], te[:64]
        train = d.assign(win=-1)
        train.loc[tr, "win"] = d.win.iloc[tr]
        labels = np.full(len(d), -1, np.int64)
        actions = np.full(acts.shape, -1, np.int8)
        labels[tr], actions[tr] = y[tr], acts[tr]
        targets = joint14.training_targets(train, labels, actions, device)
        a, b = [torch.tensor(ix.copy(), device=device) for ix in (tr, te)]
        for s, seed in enumerate(joint14.SEEDS):
            args = dict(
                seed=seed,
                tr=a,
                te=b,
                features=inputs,
                targets=targets,
                stages=(1 if test else 5,),
                **coordinate14.RECIPES["noMapPool"],
            )
            for k, v in modes.items():
                masked = np.full_like(v, -1)
                masked[tr] = v[tr]
                assert (masked[te] == -1).all()
                pred = []
                result[k][s, te] = joint14.fit(
                    **args,
                    model_factory=factory,
                    horizon_weight=0.35,
                    horizon_labels=torch.tensor(masked, device=device),
                    action_output=pred,
                )[-1, :, 0]
                q = np.concatenate(pred)[..., 5:]
                if conditional:
                    q[..., 2:] *= q[..., PARENT]
                    assert (q[..., 2:] <= q[..., PARENT]).all()
                forecasts[k][s, te] = q
            if test:
                baseline = joint14.fit(**args)[-1, :, 0]
                np.testing.assert_allclose(baseline, result["empty"][s, te], atol=1e-6)
                assert not np.array_equal(result["person"][s, te], baseline)
                print("Verified split isolation, label rotation, empty head and training")
                return
        print(fold, name, len(te), flush=True)
    split = "maps" if maps else "teams"
    for suffix, bank in [("parts", result), ("events", forecasts)]:
        assert all(np.isfinite(v).all() for v in bank.values())
        np.savez(OUT / f"{profile}-{split}-{suffix}.npz", **bank)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv, "--conditional" in sys.argv)
