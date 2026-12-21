"""Quince. Evaluate all ten actor perspectives at regular preplant pauses.

All available living actors at each clock have equal mass, followed by
equal clock weighting. A subgroup counts clocks with any eligible actor.
Multiclass Brier sums squared errors. Return hit, pair trade and converting
first damage are unconditional, including all earlier interruptions and
absent exchanges. Repeat for Pure and the direct heads in Full. Calibration
pools players in ten equal-width bins. Bootstrap entire development series
at fixed forecasts. The wider path models are exploratory follow-ups.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from irokobank16 import BANK
from pecannet16 import path as prior
from pecanscore16 import laws as previous
from quincebank16 import FILE
from quincenet16 import EXTRA, MAIN, ROUTES, SPLITS, TEST, path
from rotateroute16 import bootstrap


def null(p):
    return np.concatenate([p, 1 - p.sum(-1, keepdims=True)], -1)


def laws(v, live, direct=False):
    first, last, flat = v[..., 4:14], v[..., 14:24], v[..., 24:34]
    p = flat if direct else first + last
    a = live.reshape(-1, 2, 5).sum(2)
    win = v[..., 64].reshape(-1, 2, 5).sum(2) / a
    w = dict(
        named=null(p),
        opponent=null(p[..., :5] + p[..., 5:]),
        contact=p.sum(2),
        dealt=p[..., :5].sum(2),
        taken=p[..., 5:].sum(2),
        death=v[..., 63],
        win=0.5 * (win[:, 0] + 1 - win[:, 1]),
    )
    if direct:
        w.update(
            clean=v[..., 57], binary=v[..., 58], reply=v[..., 59], trade=v[..., 60], held=v[..., 61], lost=v[..., 62]
        )
    else:
        out, inc = v[..., 34:40], v[..., 40:46]
        end = out + inc
        residual = (v[..., 0] - p.sum(2)).clip(min=0) * v[..., 56]
        clean = end[..., [1, 3, 4, 5]].sum(2) + residual
        w.update(
            clean=clean,
            binary=p.sum(2),
            reply=v[..., 46:56].sum(2),
            trade=end[..., 4:].sum(2),
            held=out[..., 0] + out[..., 2],
            lost=inc[..., [1, 3, 4, 5]].sum(2),
            fate=null(end),
            early=first.sum(-1),
            late=last.sum(-1),
        )
    return w


def truth(t, u):
    j = u["contact"]
    hit = j < 10
    clean = u["clean"]
    return dict(
        named=np.eye(11)[j],
        opponent=np.eye(6)[np.where(hit, j % 5, 5)],
        contact=hit,
        dealt=j < 5,
        taken=(j >= 5) & hit,
        death=u["lag"] < 999,
        win=t["won"],
        clean=clean,
        binary=hit,
        reply=u["answer"],
        trade=u["end"] >= 4,
        held=(j < 5) & ~clean,
        lost=clean & (j >= 5) & hit,
        fate=np.eye(7)[np.where(hit, u["end"], 6)],
        early=hit & (u["delay"] <= 160),
        late=hit & (u["delay"] > 160),
    )


def score(d, t, u, s, rows):
    r = t["r"]
    live = t["live"]
    x = np.arange(len(r))
    y = truth(t, u)
    step = t["heard"][:, :, 0].any(2)
    gun = t["heard"][:, :, 1].any(2)
    seen = t["state"][..., 9:11].any((2, 3))
    ct = np.arange(10) >= 5
    masks = dict(
        ctstep=step & ~gun & ~seen & live & ct,
        tstep=step & ~gun & ~seen & live & ~ct,
        gun=gun & ~step & ~seen & live,
        sight=seen & live,
        five=live & live.all(1)[:, None],
        still=live & ~seen & ~t["action"].any(2),
    )
    loss = {}

    def add(key, p):
        cost = {}
        for goal, z in y.items():
            if goal not in p:
                continue
            a = p[goal]
            assert a.shape == z.shape and a.min() > -1.0e-5 and a.max() <= 1.00001
            err = (a - z) ** 2
            if a.ndim == 3:
                np.testing.assert_allclose(a.sum(2), 1, atol=1.0e-6)
                err = err.sum(2)
            elif a.ndim == 2:
                assert not a[~live].any()
                if goal != "binary":
                    val = a[live]
                    target = z[live]
                    delta = np.bincount((val * 10).astype(int).clip(0, 9), val - target)
                    rows.append(
                        dict(
                            split=s,
                            scope="cal",
                            model=key,
                            task=goal,
                            n=len(val),
                            forecast=val.mean(),
                            rate=target.mean(),
                            ece=abs(delta).sum() / len(val),
                            nll=-np.log(np.where(target > 0, val, 1 - val).clip(1.0e-7, 1)).mean(),
                        )
                    )
            if err.ndim == 2:
                if goal in ("named", "contact", "clean"):
                    for tag, mask in masks.items():
                        cost[tag, goal] = (err * mask).sum(1) / mask.sum(1).clip(min=1)
                err = (err * live).sum(1) / live.sum(1)
            cost["all", goal] = err
        loss[key] = cost

    def load(src):
        with np.load(src) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f["pred"].astype(float)

    for key in MAIN + ROUTES + (TEST + EXTRA if s == "strict" else ()):
        v = load(path(s, key))
        add(key, laws(v, live, key == "pure"))
        if key == "full":
            add("direct", laws(v, live, True))
    old = previous(load(prior(s, "full")), live)
    # Pecan's trade head concerns the first casualty by 3s, a different label.
    old.pop("trade")
    add("pecan", old)
    base = [("full", k) for k in ("direct", "pure", "pecan") + (TEST if s == "strict" else ())]
    ext = [("flat", k) for k in ("zero", "full", "pecan") + (EXTRA if s == "strict" else ())]
    for name, idx in dict(all=x, **{k: x[m.any(1)] for k, m in masks.items()}).items():
        boot = bootstrap(d, r[idx])
        for key, ref in base + ext:
            if name != "all" and ref not in (
                "direct",
                "pure",
                "silent",
                "wrong",
                "gun",
                "step",
                "old",
                "team",
                "zero",
                "suppressed",
            ):
                continue
            for (group, goal), err in loss[ref].items():
                if group != name or (name, goal) not in loss[key]:
                    continue
                if goal == "binary" and ref not in ("direct", "pure"):
                    continue
                if goal in ("win", "death") and ref == "direct":
                    continue
                a = err[idx]
                pred = loss[key][group, goal][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        model=key,
                        ref=ref,
                        n=len(a),
                        base=a.mean(),
                        score=pred.mean(),
                        **boot(a - pred),
                    )
                )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "live", "state", "action", "heard", "won")}
    with np.load(FILE) as f:
        u = dict(f)
    np.testing.assert_array_equal(t["r"], u["r"])
    rows = []
    for s in SPLITS:
        score(d, t, u, s, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quincescore.csv", index=False, float_format="%.9f")
    print(table.query("scope=='all' and task=='named' and ref=='direct'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
