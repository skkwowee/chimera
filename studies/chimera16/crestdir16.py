"""Learn which team loses more players when the counts are unequal.

Every training example with unequal five-second casualties and room for
both orientations contributes one outcome. Keep all tied outcomes at
inference and never use the actual loss count as an input. Score signs
conditional on informative realized branches only as a component check.
The main comparisons integrate over all count branches on every clock.
All controls share the first-gun model's probabilities of the unordered
counts and its conditional value of identities given the counts.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from crestcount16 import GAP, NUM, C, T
from crestcount16 import path as countpath
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from order16 import weights
from pressmatch16 import compare
from scipy.special import expit
from strandfit16 import SPLITS
from strandgrid16 import grid, targets
from volleyfirst16 import folds

SWAP = 6 * C + T
POS = C > T


def path(s):
    return OUT / f"crestdir-{s}-local.npz"


def features(g, r):
    live = g["live"][r]
    state = g["state"][r]
    aim = g["aim"][r]
    action = g["signals"][r]
    move = g["paths"][r]
    rev = g["reverse"][r]
    peer = rotate(live)
    base = state[:, :, [1, 2, 3, 4, 6, 7, 8, 9, 12, 19, 21, 22, 23, 24, 25]]
    idx = np.arange(len(r))[:, None]

    def pool(v):
        y = (v * live[:, :, None]).reshape(len(r), 2, 5, -1)
        return np.c_[y[:, 0].sum(1) - y[:, 1].sum(1), y[:, 0].max(1) - y[:, 1].max(1)]

    common = np.c_[pool(base), live[:, :5].sum(1) - live[:, 5:].sum(1)]

    def support(p, m):
        x = p[:, :, 8]
        y = p[:, :, 9]
        block = np.stack(
            [
                x * state[:, :, 1],
                y * state[:, :, 1],
                x * state[:, :, 3],
                y * state[:, :, 3],
                x * state[:, :, 21],
                y * state[:, :, 21],
                m[:, :, 2] * state[:, :, 1],
                m[:, :, 3] * state[:, :, 3],
                p[:, :, 5] * m[:, :, 0],
                p[:, :, 4] * m[:, :, 0],
                action[:, :, 0] * x,
                action[:, :, 0] * y,
            ],
            2,
        )
        return np.c_[pool(p), pool(m), pool(block)]

    pose = support(aim, move)
    return dict(
        material=common,
        pose=np.c_[common, pose],
        full=np.c_[common, pose, pool(action)],
        wrong=np.c_[common, support(aim[idx, peer], move), pool(action)],
        reverse=np.c_[common, support(aim, rev), pool(action)],
    )


def build(s):
    d = development()[0]
    g = grid()
    r = np.flatnonzero(~g["post"])
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    with np.load(countpath(s)) as f:
        np.testing.assert_array_equal(r[use], f["r"])
        p = f["gun"]
        price = f["price"]
        verify = f["estimate"][:, 0]
    lives = g["live"][r].reshape(-1, 2, 5).sum(2)
    y = (targets()[r] > 0).reshape(-1, 2, 5).sum(2)
    ids = y[:, 0] * 6 + y[:, 1]
    eligible = (GAP[ids] > 0) & (y.max(1) <= lives.min(1))
    both = (p + p[:, SWAP])[:, POS]
    pair_price = price[:, POS] - price[:, SWAP[POS]]
    shift = both * pair_price
    base = verify - (p[:, POS] * pair_price).sum(1)
    out = {}
    obs = np.flatnonzero(eligible[use])
    pos = np.searchsorted(np.flatnonzero(POS), np.minimum(ids[use][obs], SWAP[ids[use][obs]]))
    correct = POS[ids[use][obs]].astype(float)

    def save(k, a):
        win = base + (a * shift).sum(1)
        v = p.copy()
        v[:, POS] = a * both
        v[:, SWAP[POS]] = (1 - a) * both
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-7)
        np.testing.assert_allclose((v * price).sum(1), win, atol=1e-7)
        out[k] = win
        out[k + "_count"] = 1 + (v * v).sum(1) - 2 * v[np.arange(len(v)), ids[use]]
        out[k + "_sign"] = a[obs, pos]

    save("gun", p[:, POS] / both.clip(min=1e-70))
    np.testing.assert_allclose(out["gun"], verify, atol=1e-8)
    for key, x in features(g, r).items():
        # Vary evidence strength with the size of the loss imbalance.
        x = x.astype(float)
        scale = (GAP - 1).clip(max=2) / 2
        z = np.c_[x, scale[ids, None] * x, NUM[ids] / 5, scale[ids]]
        a = np.zeros_like(both)
        for tr, te in groups:
            mask = tr & eligible
            m = fitlog(z[mask], POS[ids[mask]], 0.045)
            k = x.shape[1]
            u = m.coef_[0]
            b = x[te] @ u[:k] + m.intercept_[0]
            raw = b[:, None] + (x[te] @ u[k : 2 * k] + u[-1])[:, None] * scale[POS] + u[-2] * NUM[POS] / 5
            a[te[use]] = expit(raw)
        fixed = (C[POS] <= lives[use, 0, None]) & (C[POS] <= lives[use, 1, None])
        a = np.where(fixed, a, p[:, POS] / both.clip(min=1e-70))
        save(key, a)
        if key == "full":
            save("blend", 0.5 * a + 0.5 * p[:, POS] / both.clip(min=1e-70))
    np.savez(path(s), r=r[use], obs=obs, correct=correct, **out)


def score():
    d = development()[0]
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = dict(f)
        r = z["r"]
        for task in ("win", "count", "sign"):
            m = z["obs"] if task == "sign" else np.arange(len(r))
            frame = d.iloc[r[m]]
            y = frame.win.to_numpy() if task == "win" else z["correct"] if task == "sign" else np.zeros(len(frame))
            w = weights(frame)

            def val(k, task=task, z=z):
                if task == "count":
                    return np.sqrt(z[k + "_count"].clip(min=0))
                return z[k + "_sign" if task == "sign" else k]

            for ref, k in [
                ("gun", "full"),
                ("material", "full"),
                ("pose", "full"),
                ("wrong", "full"),
                ("reverse", "full"),
                ("gun", "blend"),
            ]:
                rows.append(dict(split=s, task=task, ref=ref, model=k, **compare(frame, y, val(ref), val(k), w)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "crestdir.csv", index=False)
    print(df.query("split=='strict' or (task=='win' and ref=='gun')").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opt = a.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
