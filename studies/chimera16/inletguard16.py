"""Who supplies covering fire at impact? Strict development forecasts.

Fit conditional logit over all eligible guards in resolved training
examples. Held joint scores include every injury and a no-counter
category, holding the forecast of occurrence fixed across rankings.
Split equal-time labels. Conditional accuracy is retrospective only.
The wrong-player control rotates fitted masses among living guards.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from edgepick16 import fit
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from inlethelp16 import sample
from reefhelp16 import choose, flash
from scipy.special import softmax


def features(s, k):
    x = s["x"][:, -1]
    u = np.arange(len(x))
    aim = np.exp(-degrees(x) / 18)
    theta = aim[u, :, k]
    back = aim[u, k, :]
    ray = (s["wall"][:, 1] & ~s["screen"][:, 1] & ~flash(s)[:, :, None])[u, :, k]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    loc = x[:, :, :3]
    delta = loc[u, k, None] - loc
    dist = np.linalg.norm(delta, axis=-1)
    near = np.exp(-dist / 900)
    speed = (loc - s["x"][:, -2, :, :3]) * 8
    closing = ((speed - speed[u, k, None]) * delta).sum(-1) / dist.clip(min=1) / 250
    old = np.exp(-degrees(s["x"][:, 1])[u, :, k] / 18)
    base = [near, near**2, ready, x[:, :, 5] / 100, x[:, :, 7] / 5000, x[:, :, 10], flash(s)]
    pose = base + [theta, back, theta * near, ray, ray * theta, ray * near, theta * ready]
    move = pose + [closing, near * closing, theta * closing, old, old * near, np.linalg.norm(speed, axis=-1) / 250]
    return {key: np.stack(v, axis=-1).astype("f") for key, v in dict(distance=base, pose=pose, motion=move).items()}


def main():
    d = development()[0]
    s = sample(d)
    with np.load(OUT / "inlethelp-local.npz") as f:
        z = dict(f)
    for key in ["r", "tick", "i", "j", "guard"]:
        np.testing.assert_array_equal(s[key], z[key])
    np.testing.assert_array_equal(choose(s), z["chosen"])
    x = features(s, z["chosen"])
    valid = z["guard"]
    u = np.arange(len(valid))
    peer = rotate(valid)
    r = z["r"]
    folds = list(partners(d, r, 0, "both", True))
    rows = []
    for task, key in [("counter", "forward"), ("half", "forward_half"), ("late", "forward_late")]:
        event = z[task]
        actual = valid & (z["hit"] == z["interception"][:, None]) & event[:, None]
        np.testing.assert_array_equal(actual.any(1), event)
        y = actual / actual.sum(1, keepdims=True).clip(min=1)
        pred = dict(uniform=valid / valid.sum(1, keepdims=True))
        for name, v in x.items():
            p = np.full(y.shape, np.nan)
            for a, b in folds:
                train = a & event
                beta = fit(v[train], valid[train], y[train])
                p[b] = softmax(np.where(valid[b], v[b] @ beta, -np.inf), axis=1)
            pred[name] = p
        pred["wrong"] = valid * np.take_along_axis(pred["motion"], peer, axis=1)
        prob = z[key]

        def loss(p, prob=prob, y=y, event=event):
            np.testing.assert_allclose(p.sum(1), 1)
            assert not p[~valid].any()
            return ((p * prob[:, None] - y) ** 2).sum(1) + (prob - event) ** 2

        for group, use in [("all", np.ones(len(y), bool)), ("opening", z["potential"])]:
            sub = use & event
            for ref in ["uniform", "distance", "pose", "wrong"]:
                gain = (loss(pred[ref]) - loss(pred["motion"]))[use]
                rows.append(
                    dict(
                        task=task,
                        group=group,
                        n=use.sum(),
                        cases=sub.sum(),
                        ref=ref,
                        base=loss(pred[ref])[use].mean(),
                        joint=loss(pred["motion"])[use].mean(),
                        gain=gain.mean(),
                        top=y[u, pred["motion"].argmax(1)][sub].mean(),
                        named=y[u, z["named"]][sub].mean(),
                        nearest=y[u, z["nearest"]][sub].mean(),
                        control=y[u, pred[ref].argmax(1)][sub].mean(),
                        **compare(d.iloc[r[use]], gain, np.full(len(gain), 1 / len(gain))),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "inletguard.csv", index=False, float_format="%.9f")
    print(table.iloc[:, :12].assign(low=table.series_low, high=table.series_high).to_string(index=False))


if __name__ == "__main__":
    main()
