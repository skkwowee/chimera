"""Forecast 12s plant using aim on approach nodes, with matched
controls. Opposite site, other live runner and another opponent's
angle at the same probe preserve some of the team structure.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m
from crocoitebuynet16 import FILE
from crocoitec4gate16 import PATH, approach, arms, features, rotate, target
from crocoitescore16 import e
from johannseniteaudit16 import slot


def models(d, z):
    a = features(d, z)[0]
    rich = np.c_[a["full"], arms(d, z)["window"][:, -2:]]
    with np.load(PATH) as f:
        for key in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(f[key], z[key])
        ray, angle, valid = f["ray"], f["cone"], f["valid"]
    live = z["live"]
    peer = rotate(live)
    row = np.arange(len(live))[:, None]
    reach = approach(d, dict(x=z["x"][:, [2, 2]], r=z["r"], live=live))[:, :, :, 0]
    order = np.argsort(-reach[:, :5].sum(1), axis=1, kind="stable")

    def score(v):
        h = np.take_along_axis(reach * v, order[:, None], axis=2)
        return np.c_[h[:, :5].sum(1), h[:, 5:].sum(1)]

    def pool(x):
        return x.max(4).mean(3) * valid

    focus = pool(ray * angle)
    alt = pool(ray * np.take_along_axis(angle, peer[:, None, None, None, :], axis=4))
    now = (z["clear"][:, 2] * np.exp(-z["angle"][:, 2] / 17.19)).max(1)[:, :, None]
    v = dict(
        view=pool(ray),
        focus=focus,
        swap=focus[:, :, ::-1],
        wrong=focus[row, peer],
        other=alt,
        current=now,
        far=(ray * angle)[:, :, :, 2].max(3),
        first=(ray * angle)[:, :, :, 0].max(3),
    )
    return dict(
        clock=a["clock"],
        rich=rich,
        both=np.c_[rich, score(now), score(focus)],
        **{k: np.c_[rich, score(h)] for k, h in v.items()},
    )


def main():
    d, z, _ = data(FILE)
    x = models(d, z)
    lag = target(z)
    y = (lag <= 768).astype(float)
    units = groups(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = {}
        for k, v in x.items():
            h = np.zeros(len(v))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(v, tr)
                h[te] = m.expit(st(v[te]) @ m.logistic(train, y[tr], penalty=120))
            p[k] = h
            if k not in ("clock", "rich", "focus", "both"):
                continue
            for cut in (0.5, 0.7, 0.8):
                ids = e.first_crossing(z, h, cut)
                hit = ids[y[ids] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="round",
                        design=k,
                        endpoint="plant",
                        cut=cut,
                        n=len(ids),
                        eligible=len(np.unique(z["r"])),
                        hits=len(hit),
                        forecast=h[ids].mean(),
                        observed=len(hit) / len(ids),
                        median_s=np.median(lag[hit]) / 64,
                    )
                )
                if split == "strict" and k == "focus" and cut == 0.5:
                    for mask in (y[ids] > 0, y[ids] == 0):
                        j = ids[mask]
                        i = j[np.abs(p["rich"][j] - h[j]).argmax()]
                        r = d.iloc[z["r"][i]]
                        print(
                            r.demo,
                            r["round"],
                            z["t"][i],
                            slot(z["i"][i]),
                            slot(z["j"][i]),
                            p["rich"][i],
                            h[i],
                            lag[i] / 64,
                            r.win,
                        )
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((v - y) ** 2)[:, None]) for k, v in p.items()}
            for k, v in err.items():
                if k != "focus":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "aim",
                        split,
                        scope,
                        k + "_vs_focus",
                        ["plant"],
                        v,
                        err["focus"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4focus.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
