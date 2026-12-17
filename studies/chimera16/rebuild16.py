"""Reconstruct the winning development pool, then replace its snapshot branch."""

import sys

import numpy as np
import torch
from history16 import OUT, development, folds, load_forecasts, make_blocks
from response16 import response
from social16 import peer_index

# isort: split
import activity14
import coordinate14
import early14
import joint14
import search14
from activity_trees14 import extend
from features14 import ROOT
from group_trees14 import social_block
from history14 import prior
from sync_trees14 import synchrony


def run(test, maps):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = "cpu" if test else "cuda"
    d, h, r, y = development()
    dev, _, models = load_forecasts()
    acts = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    blind = d.assign(win=-1)
    c, x, alive = activity14.activity_inputs(blind, h, r, device)
    nomap = c.clone()
    nomap[:, 20:28] = 0
    z = response(h)[..., :14].mean(2)
    peer = peer_index(h[:, -1, :, 5] > 0)
    swapped = z[np.arange(len(z))[:, None], peer]
    np.testing.assert_allclose(z.reshape(-1, 2, 5, 14).sum(2), swapped.reshape(-1, 2, 5, 14).sum(2), atol=1e-6)
    extras = {k: torch.tensor(v[:, None], device=device) for k, v in dict(person=z, peer=swapped, empty=z * 0).items()}
    blocks = make_blocks(blind, h, r)
    blocks.update(social=social_block(blind, h), prior=prior(blind, h), sync=synchrony(h))
    extend(blocks, blind, h, r)
    design = search14.design(blocks, "syncW")
    weights = search14.round_weights(blind)
    result = {k: np.full(len(dev), np.nan) for k in ("now", "pool", "early", "tree", *extras)}
    for fold, name, tr, te in folds(d, maps):
        if test:
            tr, te = tr[:512], te[:64]
        assert not np.intersect1d(tr, te).size
        if maps:
            assert not (d.iloc[tr]["map"] == name).any()
        train = blind.copy()
        train.loc[tr, "win"] = d.win.iloc[tr]
        labels = np.full_like(y, -1, dtype=np.int64)
        actions = np.full(acts.shape, -1, np.int8)
        labels[tr], actions[tr] = y[tr], acts[tr]
        targets = joint14.training_targets(train, labels, actions, device)
        assert all((v[te.copy()] < 0).all() for v in targets[:3])
        a, b = [torch.tensor(ix.copy(), device=device) for ix in (tr, te)]
        for mode in result:
            if mode == "tree":
                p = search14.fit(design, train.win.to_numpy(), tr, te, 4, [2 if test else 180], weights)[0, :, 1]
            else:
                config = activity14.RECIPES["activityNow"]
                features = (c, x, alive)
                epochs = 2
                if mode == "early":
                    config = early14.RECIPES["earlyFull"]
                elif mode == "pool":
                    features = (nomap, x, alive)
                    config = coordinate14.RECIPES["noMapPool"]
                    epochs = 5
                elif mode in extras:
                    features = (c, torch.cat([x[:, -1:], extras[mode]], -1), alive)
                p = np.mean(
                    [
                        joint14.fit(
                            seed=seed,
                            tr=a,
                            te=b,
                            features=features,
                            targets=targets,
                            stages=(1 if test else epochs,),
                            **config,
                        )[-1, :, 0]
                        for seed in (joint14.SEEDS[:1] if test else joint14.SEEDS)
                    ],
                    axis=0,
                )
            assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
            result[mode][te] = p
        print(fold, name, len(te), flush=True)
        if test:
            return
    for p in result.values():
        assert np.isfinite(p).all()
    raw = sum(result[k] for k in ("now", "pool", "early", "tree")) / 4
    pooled = raw**0.9 / (raw**0.9 + (1 - raw) ** 0.9)
    if not maps:
        print("max absolute difference", abs(pooled - models["candidate"]["win"][:, 1]).max())
    split = "maps" if maps else "teams"
    np.savez(OUT / f"rebuild-{split}-parts.npz", **result)


if __name__ == "__main__":
    run("--test" in sys.argv, "--maps" in sys.argv)
