"""Exchange trailing movement, health and route changes in the original noMapPool branch."""

import sys
from itertools import combinations

import numpy as np
import torch
from history16 import OUT, development, folds, load_forecasts

# isort: split
import coordinate14
import joint14
from features14 import ROOT

PAIRS = [(i, j) for i, j in combinations(range(10), 2) if i // 5 == j // 5]


# activity14.trailing has 11 features per span, repeated over two spans.
GROUPS = {"motion": list(range(8)), "health": [8], "route": [9, 10], "all": list(range(11))}


def channels(cols):
    return [j + offset for offset in (-22, -11) for j in cols]


@torch.no_grad()
def probe(model, c, x, live, a, b, groups, update=None):
    mean, sd = joint14.scale(c, a)
    ctx = ((c[b] - mean) / sd).clamp(-6, 6)
    z = x[b]
    mask = live[b]

    def predict(v):
        return model(ctx, v, mask)[0][:, 0].sigmoid()

    original = predict(z)
    result = []
    for name, indices in groups.items():
        values = [original]
        for i, j in PAIRS:
            ok = mask[:, i] & mask[:, j]
            v = z.clone()
            v[:, :, i, indices] = z[:, :, j, indices]
            v[:, :, j, indices] = z[:, :, i, indices]
            if update is not None:
                update(name, z, v, i, j)
            values.append(torch.where(ok, predict(v), original))
        result.append(torch.stack(values, 1))
    return torch.stack(result, 1).cpu().numpy()


def run(test, maps, profile="trail", groups=None, update=None):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, alive = coordinate14.no_map(d.assign(win=-1), h, r, device)
    assert x.shape[-1] >= 22
    if profile in ("bind", "replica", "linkedhp", "hpclock"):
        assert x.shape[-1] == 76
    if groups is None:
        groups = {k: channels(v) for k, v in GROUPS.items()}
    extra = x[:, -5:].cpu().numpy()
    assert sorted(j for g in list(GROUPS.values())[:3] for j in channels(g)) == list(range(-22, 0))
    split = "maps" if maps else "teams"
    ref = np.load(OUT / f"rebuild-{split}-parts.npz")["pool"]
    fitted = np.full((3, len(dev)), np.nan, np.float32)
    results = np.full((3, len(dev), len(groups), 21), np.nan, np.float32)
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
        seeds = (1714, 1814, 1914) if profile == "replica" else joint14.SEEDS
        for s, seed in enumerate(seeds):
            saved = []

            def factory(*args, saved=saved, **kwargs):
                model = joint14.Joint(*args, **kwargs)
                saved.append(model)
                return model

            p = joint14.fit(
                seed=seed,
                tr=a,
                te=b,
                features=(c, x, alive),
                targets=targets,
                stages=(5,),
                model_factory=factory,
                **coordinate14.RECIPES["noMapPool"],
            )[-1, :, 0]
            assert not saved[0].training
            fitted[s, te] = p
            if profile in ("bind", "replica", "linkedhp", "hpclock"):
                torch.set_float32_matmul_precision("highest")
            v = np.concatenate([probe(saved[0], c, x[:, -5:], alive, a, ix, groups, update) for ix in b.split(512)])
            torch.set_float32_matmul_precision("high")
            for g, cols in enumerate(groups.values()):
                np.testing.assert_allclose(
                    v[:, g, 0], p, atol=0.002 if profile in ("bind", "replica", "linkedhp", "hpclock") else 1e-6
                )
                for k, (i, j) in enumerate(PAIRS):
                    same = (extra[te, :, i][:, :, cols] == extra[te, :, j][:, :, cols]).all((1, 2))
                    np.testing.assert_allclose(v[same, g, 0], v[same, g, k + 1], atol=1e-6)
            if "identity" in groups:
                invariant = v[:, :, 0]
                index = list(groups).index("identity")
                np.testing.assert_allclose(
                    v[:, index, :], np.broadcast_to(invariant[:, index, None], v[:, index, :].shape), atol=2e-6, rtol=0
                )
            results[s, te] = v
            if test:
                assert (v[:, :, 1:] != v[:, :, :1]).any()
                print("Verified frozen predictions and identical-input controls")
                return
        print(fold, name, len(te), flush=True)
    assert np.isfinite(results).all()
    if profile == "replica":
        assert set(seeds).isdisjoint(joint14.SEEDS)
        np.save(OUT / f"replica-{split}-fitted.npy", fitted)
    else:
        np.testing.assert_allclose(fitted.mean(0), ref, atol=1e-6)
    print("Maximum inference precision shift", abs(results[:, :, 0, 0] - fitted).max())
    np.save(OUT / f"{profile}-{split}-local.npy", results)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv)
