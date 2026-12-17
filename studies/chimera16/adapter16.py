"""Add time-aligned damage reactions to noMapPool while preserving original initialization."""

import sys

import numpy as np
import torch
from history16 import OUT, development, folds, load_forecasts
from response16 import response
from social16 import peer_index
from torch import nn

# isort: split
import coordinate14
import joint14
from features14 import ROOT


class Adapter(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.weight = nn.Parameter(torch.zeros(32, 14))

    def forward(self, x):
        return self.original(x[..., :-14].contiguous()) + nn.functional.linear(x[..., -14:], self.weight)


def factory(kind, width, context_size, horizons=False):
    model = joint14.Joint(kind, width - 14, context_size, horizons)
    model.embed = Adapter(model.embed)
    return model


def run(test, maps, builder=None, profile=None):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, alive = coordinate14.no_map(d.assign(win=-1), h, r, device)
    x = x[:, -5:].contiguous()
    if builder is None:
        z = response(h)[:, :, -5:, :14].transpose(0, 2, 1, 3)
        peer = peer_index(h[:, -1, :, 5] > 0)
        swapped = np.take_along_axis(z, peer[:, None, :, None], axis=2)
        np.testing.assert_allclose(z.reshape(-1, 2, 5, 14).sum(2), swapped.reshape(-1, 2, 5, 14).sum(2), atol=1e-6)
        event = z.copy()
        event[..., [4, 5, 6, 11, 12, 13]] = 0
        extra = {
            k: torch.tensor(v, device=device) for k, v in dict(person=z, peer=swapped, event=event, empty=z * 0).items()
        }
    else:
        extra = {k: torch.tensor(v, device=device) for k, v in builder(h).items()}
    profile = profile or ("adapter" if builder is None else "relief")
    split = "maps" if maps else "teams"
    result = {k: np.full((3, len(dev)), np.nan, np.float32) for k in extra}
    for fold, name, tr, te in folds(d, maps):
        if test:
            tr, te = tr[:512], te[:64]
        train = d.assign(win=-1)
        train.loc[tr, "win"] = d.win.iloc[tr]
        labels = np.full(len(d), -1, np.int64)
        actions = np.full(acts.shape, -1, np.int8)
        labels[tr], actions[tr] = y[tr], acts[tr]
        targets = joint14.training_targets(train, labels, actions, device)
        a, b = [torch.tensor(ix.copy(), device=device) for ix in (tr, te)]
        assert all((v[b] < 0).all() for v in targets[:3])
        for s, seed in enumerate(joint14.SEEDS):
            args = dict(
                seed=seed, tr=a, te=b, targets=targets, stages=(1 if test else 5,), **coordinate14.RECIPES["noMapPool"]
            )
            for mode, v in extra.items():
                result[mode][s, te] = joint14.fit(
                    features=(c, torch.cat([x, v], -1), alive), model_factory=factory, **args
                )[-1, :, 0]
            if test:
                baseline = joint14.fit(features=(c, x, alive), **args)[-1, :, 0]
                np.testing.assert_allclose(baseline, result["empty"][s, te], atol=1e-6)
                assert not np.array_equal(baseline, result["person"][s, te])
                print("Verified zero adapter reproduces baseline and learns from responses")
                return
        print(fold, name, len(te), flush=True)
    assert all(np.isfinite(v).all() for v in result.values())
    np.savez(OUT / f"{profile}-{split}-parts.npz", **result)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv)
