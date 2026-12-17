"""Train noMapPool to anticipate directed cross-team damage."""

import sys
from functools import partial

import numpy as np
import torch
from history16 import DEST, OUT, development, folds, load_forecasts, windows
from social16 import peer_index
from torch import nn
from value16 import future

# isort: split
import coordinate14
import joint14
from features14 import ROOT


class Extra(nn.Module):
    def __init__(self, head, additive):
        super().__init__()
        self.head = head
        self.additive = additive
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(32, 34)

    def forward(self, x):
        v = self.head[:-1](x)
        a, b, q, k = self.linear(v).split([1, 1, 16, 16], -1)
        scores = a + b.transpose(1, 2) - 3.5
        if not self.additive:
            scores = scores + q @ k.transpose(1, 2) / 4
        return torch.cat([self.head[-1](v), scores], -1)


def factory(kind, width, context_size, horizons, additive):
    assert horizons
    model = joint14.Joint(kind, width, context_size, horizons=False)
    model.player = Extra(model.player, additive)
    return model


def outcomes(d, h):
    nxt = future(windows(d, h)[0])[5]
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    live = h[:, -1, :, 5] > 0
    y = np.full((len(d), 10, 10), -1, np.float32)
    for ix in np.array_split(np.flatnonzero(nxt >= 0), 48):
        y[ix] = links[nxt[ix], -10:].any(1)
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    y[~valid] = -1
    assert np.array_equal(y >= 0, valid & (nxt[:, None, None] >= 0))
    return nxt, y


def run(test, maps):
    profile = "edge"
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
    peer = peer_index(h[:, -1, :, 5] > 0)
    rotated = np.take_along_axis(truth, peer[:, None, :], axis=2)
    np.testing.assert_array_equal(rotated.sum(2), truth.sum(2))
    np.testing.assert_array_equal(rotated >= 0, truth >= 0)
    modes = dict(person=truth, peer=rotated, event=truth, empty=np.full_like(truth, -1))
    result = {k: np.full((3, n), np.nan, np.float32) for k in modes}
    forecasts = {k: np.full((3, n, 10, 10), np.nan, np.float32) for k in modes}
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
                    model_factory=partial(factory, additive=k == "event"),
                    horizon_weight=0.35,
                    horizon_labels=torch.tensor(masked, device=device),
                    action_output=pred,
                )[-1, :, 0]
                q = np.concatenate(pred)[..., 5:]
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
    run("--test" in sys.argv, "--maps" in sys.argv)
