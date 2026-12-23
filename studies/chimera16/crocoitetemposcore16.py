"""Does adding time of finish affect trade or round accuracy?
Later finishes have fewer ticks left for a trade before +128.
"""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, setup, updated
from crocoitepulsescore16 import e, timing
from crocoiterelaychain16 import FILE as CHAIN
from crocoitetemponet16 import FILE, development, g, labels, sample


def collapse(p):
    a = p[:, 1:].reshape(len(p), 3, 11)
    return np.c_[p[:, 0], np.stack([a[:, :, 0], a[:, :, 1:].sum(2)], 2).reshape(len(p), 6)]


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    obs = labels(z)
    actual = collapse(obs)
    cat = actual.argmax(1)
    traded = (cat > 0) & (cat % 2 == 0)
    margin = MARGIN[deaths(z)]
    v = timing(z)[1][use]
    rows = []
    with np.load(FILE) as f, np.load(CHAIN) as prev, np.load(LAW) as h:
        for k in b:
            for bank in (f, h, prev):
                np.testing.assert_array_equal(bank[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            all_players = (h[split + "_full"][:, :11] * cost).sum(1)
            old = prev[split + "_full"]
            prior = branch(x, y, sign, np.where(cat == 0, 0, 2 - cat % 2), 3, cv)
            val = (np.c_[old[:, :2], old[:, 2:].sum(1)] * prior).sum(1)
            amount = branch(x, y, sign, cat, 7, cv)
            err = {}
            for key in f.files:
                if not key.startswith(split + "_"):
                    continue
                name = key.removeprefix(split + "_")
                p = f[key]
                mass = collapse(p)
                pr = mass[:, 2::2].sum(1)
                probs = mass[:, 1:].reshape(len(p), 3, 2).sum(2)
                truth = actual[:, 1:].reshape(len(p), 3, 2).sum(2)
                win = (mass * amount).sum(1)
                collapsed = (np.c_[mass[:, 0], mass[:, 1::2].sum(1), pr] * prior).sum(1)
                err[name] = np.c_[
                    ((p - obs) ** 2).sum(1),
                    ((mass - actual) ** 2).sum(1),
                    (pr - traded) ** 2,
                    (probs[:, 0] - truth[:, 0]) ** 2,
                    (mass[:, 0] - actual[:, 0]) ** 2,
                    (win - y) ** 2,
                    ((win + all_players) / 2 - y) ** 2,
                ]
                if name == "clock":
                    reduced = collapsed
                    for j, cut in ((0, 0.55), (0, 0.7), (1, 0.25)):
                        sel = e.first_crossing(b, probs[:, j], cut)
                        if not len(sel):
                            continue
                        good = sel[truth[sel, j] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=str(j),
                                cut=cut,
                                n=len(sel),
                                hits=len(good),
                                forecast=probs[sel, j].mean(),
                                observed=truth[sel, j].mean(),
                                lead=np.median(v[good] - 16) / 64 if len(good) else np.nan,
                            )
                        )
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, w in a.items():
                    if k != "clock":
                        g.summarize(
                            rows,
                            meta,
                            "time",
                            split,
                            scope,
                            k + "_vs_clock",
                            ["joint", "time", "trade", "fast", "finish", "price", "blend"],
                            w,
                            a["clock"],
                        )
                for k, w in (
                    ("direct", direct),
                    ("previous", (val + all_players) / 2),
                    ("collapsed", (reduced + all_players) / 2),
                ):
                    g.summarize(
                        rows,
                        meta,
                        "time",
                        split,
                        scope,
                        k + "_vs_clock",
                        ["blend"],
                        reduce(((w - y) ** 2)[:, None]),
                        a["clock"][:, [-1]],
                    )
                g.summarize(
                    rows,
                    meta,
                    "time",
                    split,
                    scope,
                    "previous_vs_clock",
                    ["trade"],
                    reduce(((old[:, 2:].sum(1) - traded) ** 2)[:, None]),
                    a["clock"][:, [2]],
                )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetemposcore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
