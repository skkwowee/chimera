"""Prehnite. Score the health difference on all ten slots at two seconds.

All errors average equally over development clocks. HP is measured in
hundreds with zero for deaths. Keep Bayberry count prices fixed. Track
whether the wounded side will lose fewer players, more players or the
same number across the next two seconds. Evaluate every classification
before subsequent events. Series resampling holds predictions fixed.
"""

import numpy as np
import pandas as pd
from dioptasenet16 import path as old
from dioptasescore16 import OUT, SPLIT, balance, boot, data, price, project, read, scopes
from prehnitenet16 import TEST, path

NUM = np.arange(36)
NET = NUM // 6 - NUM % 6
LAW = np.eye(3)[np.sign(NET) + 1]


def risks(z, p, table):
    hp, wound, _ = project(z, p, "factor")
    loss = z["loss"]
    live = z["t"]["live"]
    joint = p["count"].astype(float)
    state = (loss[:, :5].sum(1) + 6 * loss[:, 5:].sum(1)).astype(int)
    health = hp - z["last"]
    win = (joint * table).sum(1)

    def avg(a):
        return (a * live).sum(1) / live.sum(1)

    trade = p["trade_error"] if "trade_error" in p else ((p["reply"] - z["reply_y"]) ** 2).sum((1, 2))
    return dict(
        balance=balance(health) ** 2,
        total=health.sum(1) ** 2,
        hp=avg(health**2),
        wound=avg((wound - z["wound"]) ** 2),
        death=avg((p["death"] - loss) ** 2),
        counts=((joint - np.eye(36)[state]) ** 2).sum(1),
        lead=((joint @ LAW - LAW[state]) ** 2).sum(1),
        losses=(joint @ NET - NET[state]) ** 2,
        trade=trade,
        head=(p["head"] - z["y"]) ** 2,
        win=(win - z["y"]) ** 2,
    )


def record(rows, s, a, b, u, v, masks, stats):
    for tag, i in masks.items():
        if b not in ("factor", "dioptase") and tag not in ("all", "active", "first_all"):
            continue
        for c in v:
            x, y = u[c][i], v[c][i]
            rows.append(
                dict(
                    split=s,
                    scope=tag,
                    model=a,
                    ref=b,
                    task=c,
                    n=len(i),
                    score=x.mean(),
                    base=y.mean(),
                    **stats[tag](y - x),
                )
            )


def main():
    z = data()
    masks = scopes(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        table, _, direct = price(z, s)
        main = risks(z, read(z, s, "race", path), table)
        prior = risks(z, read(z, s, "factor", old), table)
        record(rows, s, "race", "factor", main, prior, masks, stats)
        record(rows, s, "race", "direct", main, dict(win=(direct - z["y"]) ** 2), masks, stats)
        if s == "strict":
            for k in TEST:
                ref = risks(z, read(z, s, k, path), table)
                record(rows, s, "race", k, main, ref, masks, stats)
                if k == "long":
                    baseline = risks(z, read(z, s, k, old), table)
                    record(rows, s, k, "long_factor", ref, baseline, masks, stats)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prehnitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='balance'").to_string(index=False))


if __name__ == "__main__":
    main()
