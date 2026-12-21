"""Kauri. Fixed held development forecasts, clocks equally weighted.

Positive gains lower Brier. Sum squared errors over all classes for
pair, exchange, onset, ending, shooter and continuation. Include unknown
first killer as an always-zero probability class. None in the exchange
and continuation scores means no opening incident. Inset uses the direct
kill head inside Link. Price each possible ending using the same held
roster prices from Jarrah Value. Actor losses average over live slots.
Pure does not use the exchange head. Quiet removes recent living actor
shots, gun damage and current estimated sight. Series intervals resample
entire series with predictions fixed. No reserved data.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK, TASK
from irokonet16 import path as prior
from kauribank16 import FILE
from kaurinet16 import MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def pair(p):
    return dict(pair=np.c_[p, np.zeros(len(p))], death=p[:, :50].sum(1))


def enrich(p, price, end, actor):
    p.update(end=end, win=(price * end).sum(1), trade=end[:, [2, 3, 5, 6]].sum(1), safe=end[:, 2] + end[:, 5])
    for j, k in enumerate(TASK):
        p["slot_" + k] = actor[:, :, j]
    return p


def truth(t, g):
    dead = t["start"] < 20
    kill = np.where(dead & (t["author"] < 0), 51, g["kill"])
    p = dict(
        pair=np.eye(52)[kill],
        death=dead.astype(float),
        exchange=np.eye(51)[g["first"]],
        start=np.eye(101)[g["start"]],
        gun=np.eye(21)[g["gun"]],
        early=(g["lag"] <= 64).astype(float),
        late=((g["lag"] > 64) & (g["lag"] <= 192)).astype(float),
    )
    result = np.where(g["first"] == 50, 4, g["result"])
    p["route"] = np.eye(5)[result]
    for j, key in enumerate(("survive", "convert", "turn", "elsewhere")):
        p[key] = p["route"][:, j]
    return enrich(p, t["won"][:, None], np.eye(7)[t["end"]], t["targets"])


def read(t, s, key, value):
    if key == "roster":
        return dict(win=value["simple_direct"])
    if key == "iroko":
        with np.load(prior(s, "sequence")) as f:
            np.testing.assert_array_equal(t["r"], f["r"])
            v = f["pred"].astype(float)
        links = v[:, 109:209].reshape(-1, 10, 2, 5).sum(2).reshape(-1, 50)
        p = pair(np.c_[links, v[:, 21]])
        return enrich(p, value["simple_price"], v[:, 22:29], v[:, 29:109].reshape(-1, 10, 8))
    with np.load(path(s, "link" if key == "inset" else key)) as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        v = f["pred"].astype(float)
    if key == "inset":
        return pair(v[:, 274:325])
    p = pair(v[:, :51])
    p["gun"] = v[:, 173:194]
    if key != "pure":
        x = v[:, 51:151].reshape(-1, 50, 2)
        p.update(
            start=v[:, 51:152], exchange=np.c_[x.sum(2), v[:, 151]], early=x[:, :, 0].sum(1), late=x[:, :, 1].sum(1)
        )
    if key not in ("pure", "direct"):
        p["route"] = np.c_[v[:, 152:156], v[:, 151]]
        for j, name in enumerate(("survive", "convert", "turn", "elsewhere")):
            p[name] = v[:, 152 + j]
    return enrich(p, value["simple_price"], v[:, 156:163], v[:, 194:274].reshape(-1, 10, 8))


def score(d, t, g, y, s, rows):
    r = t["r"]
    with np.load(OUT / f"jarrahvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        value = dict(f)
    x = np.arange(len(r))
    quiet = ~t["state"][..., 9].any((1, 2)) & ~(t["action"][..., [0, 4]].sum(2) * t["live"]).any(1)
    quiet &= ~t["action"][..., [2, 3, 6, 7]].any((1, 2))
    groups = dict(all=x, quiet=x[quiet], first=first(t["g"], t["clock"], -x), five=x[t["live"].all(1)])
    loss = {}
    for key in MAIN + ("inset", "iroko", "roster") + (TEST if s == "strict" else ()):
        p = read(t, s, key, value)
        loss[key] = {}
        for goal, u in p.items():
            z = y[goal]
            err = (u - z) ** 2
            if goal.startswith("slot_"):
                err = (err * t["live"]).sum(1) / t["live"].sum(1)
            elif u.ndim == 2:
                np.testing.assert_allclose(u.sum(1), 1, atol=2e-6)
                err = err.sum(1)
            elif goal in ("death", "trade", "win", "early", "late", "convert", "turn"):
                delta = np.bincount((u * 10).astype(int).clip(0, 9), u - z)
                rows.append(
                    dict(
                        split=s,
                        scope="cal",
                        model=key,
                        task=goal,
                        n=len(u),
                        score=u.mean(),
                        base=z.mean(),
                        ece=abs(delta).sum() / len(u),
                        nll=-np.log(np.where(z > 0, u, 1 - u).clip(1e-7, 1)).mean(),
                    )
                )
            loss[key][goal] = err
        for goal in ("exchange", "pair", "gun"):
            if goal not in p:
                continue
            pred = p[goal][:, :50] if goal != "gun" else p[goal][:, :20].reshape(-1, 10, 2).sum(2)
            idx = pred.argmax(1)
            event = dict(pair=t["start"] < 20, exchange=g["first"] < 50, gun=g["gun"] < 20)[goal]
            target = dict(pair=g["kill"], exchange=g["first"], gun=g["gun"] // 2)[goal]
            hit = idx == target
            lag = dict(pair=t["delay"], exchange=g["lag"], gun=t["when"].min(1))[goal]
            rows.append(
                dict(
                    split=s,
                    scope="pick",
                    model=key,
                    task=goal,
                    n=event.sum(),
                    hits=hit.sum(),
                    long=(hit & (lag >= 64)).sum(),
                    base=hit.mean(),
                    score=pred.max(1).mean(),
                )
            )
        if s == "strict" and key == "link":
            np.savez(OUT / "kauriscore-local.npz", r=r, **p)
    for name, idx in groups.items():
        boot = bootstrap(d, r[idx])
        for ref, cost in loss.items():
            if ref == "link":
                continue
            for goal, err in cost.items():
                if name != "all" and (
                    ref in TEST or goal not in ("pair", "win", "exchange", "trade", "start", "death")
                ):
                    continue
                a = err[idx]
                b = loss["link"][goal][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        model="link",
                        ref=ref,
                        n=len(a),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(FILE) as f:
        g = dict(f)
    y = truth(t, g)
    rows = []
    for s in SPLITS:
        score(d, t, g, y, s, rows)
    for j, k in enumerate(("survive", "convert", "turn", "elsewhere", "outside")):
        ix = y["route"][:, j] > 0
        team = t["won"] == (g["first"] >= 25)
        rows.append(
            dict(
                split="strict",
                scope="observed",
                task=k,
                n=ix.sum(),
                rate=team[ix].mean() if j != 4 else None,
                score=t["won"][ix].mean(),
                hits=y["trade"][ix].sum(),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "kauriscore.csv", index=False, float_format="%.9f")
    print(table.query("scope=='all' and task=='pair' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
