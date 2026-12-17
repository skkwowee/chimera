"""Hold the fitted response branch fixed and exchange two active players' reaction summaries."""

import sys
from itertools import combinations

import numpy as np
import torch
from history16 import OUT, development, folds, load_forecasts
from response16 import response

# isort: split
import activity14
import joint14
from features14 import ROOT

PAIRS = [(i, j) for i, j in combinations(range(10), 2) if i // 5 == j // 5]


@torch.no_grad()
def probe(model, c, x, live, a, b):
    mean, sd = joint14.scale(c, a)
    ctx = ((c[b] - mean) / sd).clamp(-6, 6)
    z = x[b]
    mask = live[b]

    def predict(v):
        return model(ctx, v, mask)[0][:, 0].sigmoid()

    original = predict(z)
    result = [original]
    for i, j in PAIRS:
        ok = mask[:, i] & mask[:, j]
        v = z.clone()
        v[:, 0, [i, j], -14:] = z[:, 0, [j, i], -14:]
        result.append(torch.where(ok, predict(v), original))
    return torch.stack(result, 1).cpu().numpy()


def run(test, maps):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, alive = activity14.activity_inputs(d.assign(win=-1), h, r, device)
    extra = response(h)[..., :14].mean(2)
    x = torch.cat([x[:, -1:], torch.tensor(extra[:, None], device=device)], -1)
    split = "maps" if maps else "teams"
    ref = np.load(OUT / f"rebuild-{split}-parts.npz")["person"]
    results = np.full((3, len(dev), 21), np.nan, np.float32)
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
                stages=(2,),
                model_factory=factory,
                **activity14.RECIPES["activityNow"],
            )[-1, :, 0]
            assert not saved[0].training
            v = np.concatenate([probe(saved[0], c, x, alive, a, ix) for ix in b.split(512)])
            np.testing.assert_allclose(v[:, 0], p, atol=1e-6)
            for k, (i, j) in enumerate(PAIRS):
                same = (extra[te, i] == extra[te, j]).all(1)
                np.testing.assert_allclose(v[same, 0], v[same, k + 1], atol=1e-6)
            results[s, te] = v
            if test:
                assert (v[:, 1:] != v[:, :1]).any()
                print("Verified frozen predictions and identical-input controls")
                return
        print(fold, name, len(te), flush=True)
    assert np.isfinite(results).all()
    np.testing.assert_allclose(results[:, :, 0].mean(0), ref, atol=1e-6)
    np.save(OUT / f"interpret-{split}-local.npy", results)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv)
