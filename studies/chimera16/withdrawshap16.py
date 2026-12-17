"""Evaluate every subset of five defenders' withdrawal channels at fixed weights."""

import sys

import numpy as np
import torch
from adapter16 import ROOT, coordinate14, factory, joint14
from history16 import OUT, development, folds, load_forecasts
from withdraw16 import builder


def run(test, maps):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, _ = load_forecasts()
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, live = coordinate14.no_map(d.assign(win=-1), h, r, device)
    branch = builder(h)
    x = torch.cat([x[:, -5:], torch.tensor(branch["person"], device=device)], -1)
    peer = torch.tensor(branch["peer"], device=device)
    post = h[: len(dev), -1, 0, 13] > 0
    out = np.full((3, len(dev), 34), np.nan, np.float32)
    seeds = (314, 414, 514)
    for fold, name, tr, te in folds(d, maps):
        te = te[post[te]]
        if not len(te):
            continue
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
        mu, sd = joint14.scale(c, a)
        context = ((c[b] - mu) / sd).clamp(-6, 6)
        fitted = []

        def capture(*args, models=fitted, **kwargs):
            model = factory(*args, **kwargs)
            models.append(model)
            return model

        for s, seed in enumerate(seeds):
            fitted.clear()
            base = joint14.fit(
                seed=seed,
                tr=a,
                te=b,
                features=(c, x, live),
                targets=targets,
                stages=(1 if test else 5,),
                model_factory=capture,
                **coordinate14.RECIPES["noMapPool"],
            )[-1, :, 0]
            model = fitted[0]
            assert not model.training
            with torch.no_grad():
                for mask in range(34):
                    v = x[b].clone()
                    if mask < 32:
                        for k in range(5):
                            if not (mask >> k) & 1:
                                v[:, :, k + 5, -7:] = 0
                    elif mask == 32:
                        v[..., -2:] = peer[b, ..., -2:]
                    else:
                        v[..., -2:] = 0
                    out[s, te, mask] = model(context, v, live[b])[0][:, 0].sigmoid().cpu().numpy()
            np.testing.assert_allclose(out[s, te, 31], base, atol=1e-6)
            if test:
                assert (out[s, te, 31] != out[s, te, 0]).any()
                print("Verified full subset against original evaluation")
                return
        print(fold, name, len(te), flush=True)
    assert np.isfinite(out[:, post]).all() and np.isnan(out[:, ~post]).all()
    split = "maps" if maps else "teams"
    np.save(OUT / f"withdrawshap-{split}-local.npy", out)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv)
