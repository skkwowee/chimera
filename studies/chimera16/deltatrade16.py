"""Does responding to a cue help explain who trades the next casualty?

Test whether the half-second response in deltarisk16 predicts returns
on a threat already eligible for a trade or simply identifies who got
the previous kill. Compute elapsed time for each killer as of impact.
Only an opponent's gun kill strictly less than two seconds old can be
returned in future. Precedence goes to the most recent teammate death.
Thus new includes cases with an older opportunity overtaken by another
kill after impact. Each actor contributes at most their first trade.
The named call is the highest scoring player at the first crossing.

Current uses only recorded eligibility and present geometry. React adds
the four prior cue channels. Isolate each cue, remove movement response,
or permute the emitters. Series intervals condition on the trained
development models. No hearing, awareness or causal claims.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import OPP, read
from deltarisk16 import SPLITS, design, labels, moments
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from leanwarn16 import first
from reefhelp16 import flash
from volleyfirst16 import folds


def history(z):
    with np.load(OUT / "popfire-local.npz") as f:
        data = f["events"]
    _, _, a, b, gun, kind, _ = data.T
    data = data[(a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (kind == 1)]
    age = np.full_like(z["died"], 999)
    lag = age.copy()
    foe = np.full_like(age, -1)
    prior = np.zeros_like(age, bool)
    for u, (r, t) in enumerate(zip(z["r"], z["tick"], strict=True)):
        lo, hi = np.searchsorted(data[:, 0], [r, r + 1])
        _, clock, i, j, *_ = data[lo:hi].T
        dt = clock - t
        past = (dt > -128) & (dt <= 0)
        np.minimum.at(age[u], i[past], -dt[past])
        for h in np.flatnonzero((dt > 0) & (dt <= 128)):
            earlier = (i == j[h]) & (dt < dt[h]) & (dt >= dt[h] - 128)
            if earlier.any() and dt[h] < lag[u, i[h]]:
                v = i[h]
                lag[u, v] = dt[h]
                foe[u, v] = j[h]
                prior[u, v] = dt[earlier].max() <= 0
    np.testing.assert_array_equal(lag <= 128, labels(z)[:, :, 2])
    return age, lag, foe, prior


def opportunity(z, age, swap):
    live = z["live"]
    x = z["x"][:, -1]
    if swap:
        age = np.take_along_axis(age, rotate(live), axis=1)
    avail = (age < 128) & live
    valid = avail[:, None, :] & live[:, :, None] & OPP
    pos = x[:, :, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    near = np.exp(-dist / 850)
    aim = np.exp(-degrees(x) / 18)
    ray = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    forward = z["line"][:, :2].mean(1)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    active = aim * (0.2 + 0.8 * ready[:, :, None])
    cols = []
    for gate in [valid, valid * (1 - age[:, None, :] / 128), valid & (age[:, None, :] == 0)]:
        for u in [
            1,
            near,
            aim,
            ray,
            active * ray,
            active * forward,
            active * near,
            active * near * forward,
            active * ray * x[:, None, :, 5] / 100,
            aim.swapaxes(1, 2) * ray,
        ]:
            cols.append((gate * u).max(2))
    return np.stack(cols, 2)[live]


def main():
    d = development()[0]
    z = read()
    age, lag, foe, prior = history(z)
    live = z["live"]
    r = z["r"]
    y = np.stack([lag <= 128, prior, (lag <= 128) & ~prior, (lag <= 128) & (lag >= 32)], axis=2)
    blocks, paths = design(z)
    blocks["known"] = opportunity(z, age, False)
    blocks["wrong"] = opportunity(z, age, True)
    blocks["emit"] = blocks["reaction"][:, ::5]
    names = ["sight", "shot", "step", "hurt"]
    for k, name in enumerate(names):
        blocks[name] = blocks["reaction"][:, 5 * k : 5 * k + 5]
    base = paths["cover"]
    current = base + " known"
    paths = dict(
        cover=base,
        former=base + " reaction",
        current=current,
        peer=base + " wrong",
        react=current + " reaction",
        shuffled=current + " shuffle",
        emit=current + " emit",
    )
    for name in names:
        paths[name] = current + " " + name
    fit = moments(d, r, live, blocks, paths, y)
    rows = []
    for split in SPLITS:
        use, groups = folds(d, r, len(load_forecasts()[0]), split)
        pred = {k: np.zeros(y.shape, np.float32) for k in paths}
        for a, b in groups:
            for k, v in fit(a, b).items():
                pred[k][b[:, None] & live] = v
        if split == "strict":
            np.savez(
                OUT / "deltatrade-local.npz",
                age=age,
                lag=lag,
                foe=foe,
                prior=prior,
                r=r,
                tick=z["tick"],
                **{k: pred[k] for k in ["cover", "current", "react", "former"]},
            )
        frame = d.iloc[r[use]]
        loss = {k: ((v[use] - y[use]) ** 2).sum(1) / live[use].sum(1)[:, None] for k, v in pred.items()}
        for ref, key in [
            ("cover", "former"),
            ("cover", "current"),
            ("peer", "current"),
            ("former", "react"),
            ("current", "react"),
            ("shuffled", "react"),
            ("emit", "react"),
        ] + [("current", name) for name in names]:
            for k, label in enumerate(["trade", "prior", "new", "half"]):
                v = loss[ref][:, k] - loss[key][:, k]
                rows.append(
                    dict(
                        split=split,
                        task=label,
                        ref=ref,
                        model=key,
                        n=len(frame),
                        actual=y[use, :, k].sum(),
                        base=loss[ref][:, k].mean(),
                        score=loss[key][:, k].mean(),
                        gain=v.mean(),
                        **compare(frame, v, np.full(len(v), 1 / len(v))),
                    )
                )
        for key in ("former", "current", "react"):
            for k, cut in [(0, 0.30), (0, 0.50), (3, 0.15)]:
                p = pred[key][:, :, k] * live
                index = first(use & (p.max(1) >= cut), r, z["tick"])
                actor = p[index].argmax(1)
                t = lag[index, actor]
                ok = y[index, actor, k]
                if not len(index):
                    continue
                rows.append(
                    dict(
                        split=split,
                        task=["call", "prior", "new", "half_call"][k],
                        model=key,
                        cut=cut,
                        n=len(index),
                        actual=ok.sum(),
                        forecast=p[index, actor].mean(),
                        rate=ok.mean(),
                        early=((t >= 64) & ok).sum(),
                        half=((t >= 32) & ok).sum(),
                        median=np.median(t[ok]) / 64 if ok.any() else None,
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "deltatrade.csv", index=False, float_format="%.9f")
    print(
        frame.loc[
            (frame.split == "strict") & (frame.task == "trade"),
            ["ref", "model", "base", "score", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )
    print(
        frame.loc[
            (frame.split == "strict") & frame.cut.notna(),
            ["model", "cut", "n", "actual", "forecast", "rate", "half", "early"],
        ]
    )


if __name__ == "__main__":
    main()
