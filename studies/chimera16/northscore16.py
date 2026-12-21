"""Do the new competing directed risks improve the next fight and its value?

Use Keel's two coarse reporting windows and Larch's fixed reply model.
The new GPU estimates four windows before collapsing. Compare by switching
first-kill incidence, timing, side and player assignment separately, with
a half blend for each. 'Natural' averages the two training weights on
either side of the primary inverse square root scheme. 'Reverse' and
'rotate' preserve the rest of the law. Omission and assignment controls
are refits on the strict panel. Auxiliary first markers are used only
for scoring or fitting the training sets. The forecasts need no realized
events, eventual length or personal outcome.

Series intervals hold the forecasts fixed. Development only.
"""

import argparse

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from keelpay16 import path as prices
from keelpay16 import sample
from keelvalue16 import full
from larchnet16 import path as reply
from marshmix16 import counts, norm
from northnet16 import MAIN, SPLITS, TEST, I, J, path
from northprior16 import forecast
from northprior16 import path as original
from order16 import weights
from tidetail16 import intervals

SAVE = ("blend", "joint", "mix", "rate", "timing", "side", "actor", "average", "natural", "old", "smooth", "rotate")


def local(split):
    return OUT / f"northscore-{split}-local.npz"


def laws(split, r, live):
    n = len(r)

    def load(name, step=260):
        with np.load(path(split, name)) as f:
            np.testing.assert_array_equal(f["r"], r)
            return f["p" + str(step)].astype(float).reshape(n, 2, 2, 50).sum(2)

    with np.load(original(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        result = {k: f["edge_" + k] for k in ["old", "smooth", "blend", "rotate"]}
    for name in MAIN + (TEST if split == "strict" else ()):
        result[name] = load(name)
    result["early"] = load("joint", 100)
    result["natural"] = 0.5 * (result["clock"] + result["round"])
    result["average"] = 0.5 * (result["joint"] + result["early"])
    base = result["blend"]
    fresh = result["joint"]
    result["mix"] = 0.5 * (base + fresh)
    result["stable"] = 0.5 * (base + result["natural"])
    for k, x in [("", fresh), ("avg", result["average"])]:
        result[k + "rate"] = norm(base, (1, 2)) * x.sum((1, 2), keepdims=True)
        result[k + "timing"] = norm(base, 2) * x.sum(2, keepdims=True)
        result[k + "side"] = (norm(base.reshape(n, 4, 25), 2) * x.reshape(n, 4, 25).sum(2, keepdims=True)).reshape(
            n, 2, 50
        )
        result[k + "actor"] = (norm(x.reshape(n, 4, 25), 2) * base.reshape(n, 4, 25).sum(2, keepdims=True)).reshape(
            n, 2, 50
        )
        for tag in ("rate", "timing", "side", "actor"):
            result[k + "half" + tag] = 0.5 * (base + result[k + tag])
    result["reverse"] = fresh[:, ::-1]
    peer = np.where(live, rotate(live), np.arange(10))
    order = peer[:, I] * 5 + peer[:, J] % 5
    result["misplace"] = np.take_along_axis(fresh, order[:, None], 2)
    np.testing.assert_allclose(result["misplace"].reshape(n, 4, 25).sum(2), fresh.reshape(n, 4, 25).sum(2))
    return result


def measures(p, q):
    both = p.sum(1)
    side = q.reshape(len(p), 2, 2, 7).sum(1)
    return dict(
        first=full(p),
        incidence=p.sum((1, 2))[:, None],
        window=full(p.sum(2)),
        duel=full(both),
        killer=full(both @ np.eye(10)[I]),
        victim=full(both @ np.eye(10)[J]),
        sequence=full(q),
        trade=side[:, :, 4].sum(1, keepdims=True),
        casualty=counts(q),
        fall=side[:, :, [1, 3, 4, 6]].sum(2),
    )


def build(split):
    d = development()[0]
    z, code, _ = sample(d)
    with np.load(reply(split, "linked")) as f:
        r = f["r"]
        response = f["cond"].astype(float)
    with np.load(prices(split)) as f:
        np.testing.assert_array_equal(f["r"], r)
        pay = f["full"]
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    n = len(r)
    live = z["valid"][ix].reshape(n, 10, 5).any(2)
    p = laws(split, r, live)
    first = z["pos"][ix, 0]
    q = np.eye(29)[code[ix], 1:].reshape(n, 4, 7)
    event = first < 50
    u = np.flatnonzero(event)
    y = np.zeros((n, 2, 50))
    y[u, (z["delay"][ix[u], 0] >= 64).astype(int), first[u]] = 1.0
    truth = measures(y, q)
    win = d.win.to_numpy()[r]
    output = dict(r=r, event=event)
    for key, x in p.items():
        assert not (x * ~z["valid"][ix, None]).any() and x.min() >= 0
        law = forecast(x, response)
        for task, v in measures(x, law[:, 1:].reshape(n, 4, 7)).items():
            output[task + "_" + key] = np.square(v - truth[task]).sum(1)
        output["win_" + key] = np.square((law * pay).sum(1) - win)
        if key in SAVE:
            output["law_" + key] = law
            output["p_" + key] = x
    with np.load(original(split)) as f:
        np.testing.assert_allclose(output["law_blend"], f["blend"])
    np.savez(local(split), **output)


def score():
    rows = []
    d = development()[0]
    for split in SPLITS:
        with np.load(local(split)) as f:
            frame = d.iloc[f["r"]]
            loss = {k: f[k] for k in f if "_" in k and not k.startswith(("law_", "p_"))}
        for task in sorted(set(k.split("_")[0] for k in loss)):
            scores = {k.split("_")[1]: v for k, v in loss.items() if k.startswith(task + "_")}
            tests = [("blend", k) for k in scores if k not in ("blend", *TEST, "rotate", "misplace", "reverse")]
            tests += [
                (k, "joint") for k in ("local", "clock", "round", "early", "misplace", "reverse", *TEST) if k in scores
            ]
            tests += [("rate", "timing"), ("timing", "side"), ("side", "joint"), ("rotate", "blend"), ("joint", "mix")]
            for policy in ("round", "clock"):
                w = weights(frame) if policy == "round" else np.ones(len(frame)) / len(frame)
                pairs = (
                    tests
                    if policy == "round"
                    else [
                        (a, b)
                        for a, b in tests
                        if b
                        in ("joint", "clock", "round", "mix", "timing", "average", "rate", "side", "actor", "stable")
                    ]
                )
                diff = np.stack([scores[a] - scores[b] for a, b in pairs], 1)
                ci = intervals(frame, w, diff)
                for j, (a, b) in enumerate(pairs):
                    rows.append(
                        dict(
                            split=split,
                            policy=policy,
                            task=task,
                            ref=a,
                            model=b,
                            n=len(frame),
                            base=w @ scores[a],
                            score=w @ scores[b],
                            gain=w @ diff[:, j],
                            **{k: v[j] for k, v in ci.items()},
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "northscore.csv", index=False, float_format="%.10f")
    print(
        out.query("split=='strict' and policy=='round' and task=='sequence'")
        .iloc[:, :13]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        for split in [args.split] if args.split else SPLITS:
            build(split)
    if not args.split:
        score()
