"""Plant by +12 seconds from the pulse update. Only strictly preplant rows.

For each anonymous site test whether an attacker is close and unopposed,
whether the defenders can contest, and how quickly players are approaching.
No actual C4 holder, future site or end time enters. Controls recompute
access from earlier poses with current membership, rotate the routes within
each side, or drop movement or engagement. Baseline is pulsevalue.updated.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import events
from crocoitepulsescore16 import e, slot
from crocoitepulsevalue16 import at, degrees, development, eligible, g, m, plans, refresh, rotate, sample, updated
from seleniteview16 import approach


def cohort(z):
    return eligible(z) & (z["plant"] > z["t"] + 16)


def designs(d, z):
    x = updated(d, z)
    # Updated contains 16 core state columns, 16 route summaries and
    # 16 clock interactions, then 7 duel/pressure features.
    assert x.shape[1] == 55
    state = x[:, :16]
    pose = at(z, 16)
    live = z["live"] & (pose[:, :, 5] > 0)
    row = np.arange(len(live))
    player = np.arange(10)
    peer = rotate(live)
    count = events(z)
    lines = refresh(z)[:, 1, :, :, 0]
    cross = (player[:, None] // 5 != player // 5) & live[:, :, None] & live[:, None, :]
    aim = np.exp(-degrees(pose) / 10) * lines * cross * (pose[:, :, 14, None] <= 0)
    danger = aim.max(1)
    clear = (lines & cross).any(1)
    shot = count("shot", 0, 16) > 0
    fights = shot | clear | (count("take", 0, 16) > 0)
    actors = (player == z["i"][:, None]) | (player == z["j"][:, None])

    def access(h):
        a = at(z, h)
        return approach(d, dict(x=np.stack([a, a], 1), r=z["r"], live=live))[:, :, :, 0]

    now, prior, earlier = [access(h) for h in (16, -1, -16)]
    hp = pose[:, :, 5] / 100
    t = (z["t"] + 16 - z["start"]) / 6400

    def make(mode):
        a, b = now, prior
        if mode == "older":
            a, b = prior, earlier
        if mode == "wrong":
            a, b = a[row[:, None], peer], b[row[:, None], peer]
        order = np.argsort(-a[:, :5].sum(1), axis=1, kind="stable")
        a, b = [np.take_along_axis(v, order[:, None], axis=2) for v in (a, b)]
        common = []
        tactical = []
        motion = []
        for side in (slice(0, 5), slice(5, 10)):
            p = a[:, side]
            common.extend([p.max(1), p.sum(1), (p * hp[:, side, None]).sum(1), (p > 0.6).sum(1)])
            tactical.extend(
                [
                    (p * (1 - danger[:, side, None])).max(1),
                    (p * ~fights[:, side, None]).max(1),
                    (p * actors[:, side, None]).sum(1),
                ]
            )
            delta = (p - b[:, side]).clip(-0.15, 0.15)
            motion.extend([delta.max(1), delta.sum(1)])
        base = np.column_stack(common)
        out = [state, base, base * t[:, None]]
        if mode != "quiet":
            out.extend([x[:, -7:], *tactical])
        if mode != "still":
            out.extend(motion)
        return np.column_stack(out)

    return dict(
        base=x, no_route=np.c_[state, x[:, -7:]], **{k: make(k) for k in ("full", "wrong", "older", "still", "quiet")}
    )


def main():
    z = sample()
    d = development()[0]
    h = cohort(z)
    lag = z["plant"] - z["t"] - 16
    y = ((lag > 0) & (lag <= 768)).astype(float)
    xx = designs(d, z)
    assert all(np.isfinite(x[h]).all() for x in xx.values())
    rows = []
    units = plans(z, h)
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {}
        for k, x in xx.items():
            p = np.zeros(len(y))
            for train, test in zip(*cv, strict=True):
                tr, te = train & h, test & h
                a, st = m.transform(x, tr)
                p[te] = m.expit(st(x[te]) @ m.logistic(a, y[tr], penalty=120))
            pred[k] = p
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((p - y) ** 2)[:, None]) for k, p in pred.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "plant",
                        split,
                        scope,
                        k + "_vs_full",
                        ["brier"],
                        v,
                        err["full"],
                    )
            if scope == "round":
                print(split, len(r), {k: round(float(v.mean()), 6) for k, v in err.items()}, flush=True)
        for name in ("base", "full"):
            p = pred[name]
            for cut in (0.25, 0.4, 0.55, 0.7):
                ids = e.first_crossing(z, np.where(h, p, -1), cut)
                if not len(ids):
                    continue
                good = ids[y[ids] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design=name,
                        n=len(ids),
                        eligible=len(units["round"][0]),
                        cut=cut,
                        hits=len(good),
                        miss=len(ids) - len(good),
                        forecast=p[ids].mean(),
                        observed=y[ids].mean(),
                        lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                    )
                )
                if split == "strict" and name == "full" and cut == 0.55:
                    for group in (good, ids[y[ids] == 0]):
                        if len(group):
                            j = group[p[group].argmax()]
                            demo = d.iloc[z["r"][j]]
                            print(
                                demo.demo,
                                demo["round"],
                                z["t"][j],
                                slot(z["i"][j]),
                                slot(z["j"][j]),
                                p[j],
                                lag[j] / 64,
                                flush=True,
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemaproute.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
