"""Prospective trade and survival scores under different first-kill clocks.

Hold Keel's first pair and coarse time mass fixed for the initial test.
Within each coarse window allocate mass by smooth four-bin probabilities.
Smooth uses the unweighted Trigger incidence and the Jetty blended pair
and direction. Rate keeps total Keel incidence and uses smooth elsewhere.
Trigger has no neural component in its first-kill distribution. Both uses
the earlier five-second model, partitioning its pair mass across time by
smooth. Quad and its variants use two integration nodes instead of one.

'Given' rows supply the true first pair and time to isolate reply quality.
The Larch model only uses the coarse first window of that information.
Every other row predicts from the pause, marginalizing all possible first
kills. No held event determines a predictive probability. Series intervals
are conditional on these exploratory development fits.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from keelnet16 import DEATH
from keelpay16 import path as values
from keelpay16 import sample
from keelvalue16 import full, metrics, odds
from larchnet16 import path as before
from larchscore16 import local as earlier
from marshnet16 import MAIN, SPLITS, TEST, I, J, path, priors
from order16 import weights
from scipy.special import expit
from tidetail16 import intervals

NAMES = ["space", "smooth", "both", "rate", "trigger"]
QUAD = ["quad", "qsmooth", "qboth", "qrate", "qtrigger"]


def local(split):
    return OUT / f"marshscore-{split}-local.npz"


def build(split):
    d = development()[0]
    z, code, _ = sample(d)
    with np.load(earlier(split)) as f:
        r = f["r"]
        old = f["raw_joint_linked"]
        pred = dict(
            direct=f["pred_direct"],
            opening=f["pred_opening"],
            keel=f["pred_keel"],
            larch=f["pred_linked"],
            prior=f["pred_prior"],
        )
    with np.load(values(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        pay = f["full"]
        base = f["first"]
    loc = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][loc], r)
    a, _, b = z["pos"][loc].T
    firstlag = z["delay"][loc, 0]
    known = a < 50
    u = np.flatnonzero(known)
    bins = (firstlag[u] >= 64).astype(int)
    e = np.eye(29)[code[loc], 1:].reshape(len(r), 4, 7)
    y2 = np.eye(51)[b, :50]
    fast = z["reply"][loc] == 2
    yret = y2 * fast[:, None]
    law = priors(split, r).astype(float)
    p = law.reshape(len(r), 5, 2, 2, 50).sum(3)
    truefirst = np.zeros((len(r), 2, 50))
    truefirst[u, bins, a[u]] = 1
    target = metrics(truefirst, e)
    label = DEATH[(code[loc][u] - 1) % 7]
    loss = {}
    bank = {}

    def compare(task, key, y, q):
        assert np.isfinite(q).all() and y.shape == q.shape and q.min() > -1.0e-5 and q.max() < 1.00001
        loss[task + "_" + key] = np.square(y - q).reshape(len(y), -1).sum(1)

    def diagnostic(key, cond, second):
        compare("givenfall", key, label, cond[:, DEATH].sum(1))
        compare("giventrade", key, fast[u], cond[:, 4])
        compare("givenreply", key, e[u].sum(1), cond)
        compare("givenpair", key, full(y2[u]), full(second))

    def check(key, slot, j, pair, ret):
        np.testing.assert_allclose(j.sum(2), p[:, slot].reshape(len(r), 4, 25).sum(2), atol=2.0e-6)
        for task, v in metrics(p[:, slot], j).items():
            compare(task, key, target[task], v)
        compare("second", key, full(y2), full(pair))
        compare("more", key, y2.sum(1), pair.sum(1))
        compare("named", key, full(yret), full(ret))
        for actor, s in [(I, "killer"), (J, "victim")]:
            m = np.eye(10)[actor]
            compare(s, key, full(y2 @ m), full(pair @ m))
            compare(s + "trade", key, full(yret @ m), full(ret @ m))
        win = (full(j) * pay).sum(1)
        if key == "larch":
            np.testing.assert_allclose(win, pred["larch"], atol=1e-7)
        pred[key] = win
        if key in ["larch", "space", "quad", "qsmooth", "qboth", "qrate", "qtrigger"]:
            bank["law_" + key] = j
            bank["turn_" + key] = ret
            bank["open_" + key] = (full(j) * base).sum(1)

    with np.load(before(split, "linked")) as f:
        np.testing.assert_array_equal(r, f["r"])
        check("larch", 0, old, f["timed"][:, :100].astype(float).reshape(-1, 50, 2).sum(2), f["returns"].astype(float))
        diagnostic(
            "larch", f["cond"][u, bins, a[u]].astype(float), f["given"][u, :100].astype(float).reshape(-1, 50, 2).sum(2)
        )
    for name in MAIN + (TEST if split == "strict" else ()):
        with np.load(path(split, name)) as f:
            np.testing.assert_array_equal(r, f["r"])
            diagnostic(name, f["given"][u].astype(float), f["second"][u].astype(float))
            configs = [("joint", "pair", "trade", NAMES if name == "space" else [name])]
            if name == "space":
                configs.append(("integrated", "edges", "returns", QUAD))
            for j, q, resp, items in configs:
                joint, pair, tr = [f[x].astype(float) for x in (j, q, resp)]
                for i, key in enumerate(items):
                    check(key, i, joint[:, i], pair[:, i], tr[:, i])
    for name in ["larch", "space", "quad", "qsmooth", "qboth", "qrate", "qtrigger"]:
        pred["shift" + name] = expit(odds(pred["prior"]) + odds(pred[name]) - odds(pred["keel"]))
        pred["only" + name] = expit(odds(pred["prior"]) + odds(pred[name]) - odds(bank["open_" + name]))
    y = d.win.to_numpy()[r]
    for key, q in pred.items():
        compare("win", key, y, q)
    np.savez(
        local(split),
        r=r,
        known=known,
        **loss,
        **{"pred_" + k: v for k, v in pred.items()},
        **{"raw_" + k: v for k, v in bank.items()},
    )


def score():
    rows = []
    d = development()[0]
    for split in SPLITS:
        with np.load(local(split)) as f:
            frame = d.iloc[f["r"]]
            known = f["known"]
            loss = {k: f[k] for k in f if "_" in k and not k.startswith(("raw_", "pred_"))}
        for task in sorted({k.split("_")[0] for k in loss}):
            series = {k.split("_")[1]: v for k, v in loss.items() if k.startswith(task + "_")}
            subset = frame.iloc[known] if task.startswith("given") else frame
            pairs = [(k, "space") for k in series if k in ("larch", "bare", *TEST)]
            if not task.startswith("given"):
                pairs += [("larch", k) for k in NAMES[1:] + QUAD]
                pairs += [(a, b) for a, b in zip(NAMES, QUAD, strict=True)]
                pairs += [("quad", k) for k in QUAD[1:]]
            if task == "win":
                pairs += [("prior", k) for k in series if k.startswith(("shift", "only"))]
                pairs += [(k, "quad") for k in ("direct", "keel", "opening")]
            firsts = ~subset.duplicated(["series", "demo", "round"]).to_numpy()
            scopes = dict(round=np.ones(len(subset), bool), clock=np.ones(len(subset), bool))
            if task in ["win", "trade", "sequence"]:
                scopes.update(
                    first=firsts, opening=subset.seconds.to_numpy() <= 30, late=subset.seconds.to_numpy() >= 80
                )
            for scope, mask in scopes.items():
                fr = subset.iloc[mask]
                w = weights(fr) if scope != "clock" else np.full(len(fr), 1 / len(fr))
                cases = (
                    pairs
                    if scope == "round"
                    else [
                        (a, b)
                        for a, b in pairs
                        if a in ("larch", "bare", "prior", "quad")
                        and b in ("space", "quad", "qsmooth", "qrate", "shiftquad", "shiftqsmooth")
                    ]
                )
                diff = np.stack([(series[a] - series[b])[mask] for a, b in cases], 1)
                ci = intervals(fr, w, diff)
                for j, (a, b) in enumerate(cases):
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            ref=a,
                            model=b,
                            n=len(fr),
                            base=w @ series[a][mask],
                            score=w @ series[b][mask],
                            gain=w @ diff[:, j],
                            **{k: v[j] for k, v in ci.items()},
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "marshscore.csv", index=False, float_format="%.10f")
    print(
        frame.query(
            "split=='strict' and scope=='round' and ref in ('larch','prior') "
            "and model in ('space','quad','qsmooth','qrate','shiftquad','shiftqsmooth')"
        )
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
