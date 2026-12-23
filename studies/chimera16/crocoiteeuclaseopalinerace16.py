"""Forecast the first two gun deaths, excluding unordered ties from sequence evaluation."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasejadescale16 import shift
from crocoiteeuclaselarchprice16 import GALE, m, spread
from crocoiteeuclasenovatail16 import FILE as TAIL
from crocoiteeuclasenovatail16 import load, losses, score, units
from crocoiteeuclaseopalinelaw16 import OUT, SPLITS, path


def truth(b):
    i, gun, times, valid, tie = order(b)
    side = i[:, 0] // 5
    reply = valid & (i[:, 1] == gun[:, 0])
    streak = valid & (gun[:, 1] == gun[:, 0])
    same = side == i[:, 1] // 5
    branch = np.select([reply, streak, same], [0, 1, 3], default=2)
    label = np.where(valid, 3 + side * 4 + branch, np.where(times[:, 0] <= 128, 1 + side, 0))
    return label, times, ~tie


def table(b, split, label, valid):
    site = spread()
    branch = np.eye(11)[:, 1:]
    out = np.zeros((len(label), 11))
    for train, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        tr = train & valid
        x, st = m.transform(b["state"], tr)
        beta = m.logistic(np.c_[x, 4 * site[tr], 4 * branch[label[tr]]], b["win"][tr], penalty=120)
        logit = np.c_[st(b["state"][te]), 4 * site[te]] @ beta[:-10]
        out[te] = m.expit(logit[:, None] + 4 * branch @ beta[-10:])
    return out


def events(law):
    p = law[:, :, 3:].reshape(len(law), 4, 2, 4)
    return np.stack(
        [1 - law[:, :, 0], p.sum((2, 3)), p[:, :, :, 0].sum(2), p[:, :, :, 1].sum(2), p[:, :, :, [0, 2]].sum((2, 3))],
        -1,
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, times, valid = truth(b)
    plan = units(dict(r=ids), r, dict(untied=valid))
    target = np.eye(11)[label]
    horizons = np.arange(32, 129, 32)
    arrivals = times[:, 1, None] <= horizons
    first = times[:, 0, None] <= horizons
    expected = events(np.repeat(target[:, None], 4, axis=1))
    expected[:, :, 0] = first
    expected[:, :, 1:] *= arrivals[:, :, None]
    rows = []
    cal = []
    print(valid.sum(), np.bincount(label[valid]))
    with np.load(TAIL) as tail, np.load(path("order")) as f, np.load(GALE) as g:
        for split in SPLITS:
            k = split + "_"
            v = table(b, split, label, valid)
            base = (f[k + "base"][:, -1] * v).sum(1)
            anchor = tail[k + "cap"]
            costs = {}
            names = ["first", "second", "reply", "streak", "both"]
            for key in f:
                if not key.startswith(k):
                    continue
                name = key[len(k) :]
                law = f[key]
                pred = events(law)
                final = law[:, -1]
                p = (v * final).sum(1)
                win = shift(anchor, p, base, 1)
                event = (pred - expected) ** 2
                costs[name] = np.c_[
                    event[:, -1],
                    event.mean(1),
                    ((target - final) ** 2).sum(1),
                    -np.log((target * final).sum(1).clip(1e-12)),
                    losses(b["win"], p),
                    losses(b["win"], win),
                ]
                for j, t in enumerate(names):
                    vv = plan["untied"][1](
                        np.c_[
                            pred[:, -1, j],
                            expected[:, -1, j],
                            (b["win"] - p) ** 2,
                            (b["win"] - g[k + "spread_direct"]) ** 2,
                        ]
                    ).mean(0)
                    cal.append(
                        dict(
                            split=split,
                            model=name,
                            target=t,
                            forecast=vv[0],
                            observed=vv[1],
                            priced=vv[2],
                            direct=vv[3],
                        )
                    )
            for ref in ("base", "up", "back"):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "race",
                    costs,
                    names + ["avg_" + u for u in names] + ["joint", "joint_log", "priced", "price_log", "win", "log"],
                    ref,
                )
            print(split)
    for stem, records in dict(race=rows, cal=cal).items():
        pd.DataFrame(records).to_csv(
            OUT / ("crocoiteeuclaseopaline" + stem + ".csv"), index=False, float_format="%.10f"
        )


if __name__ == "__main__":
    main()
