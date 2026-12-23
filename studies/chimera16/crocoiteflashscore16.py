"""Evaluate first-firearm-response forecasts, with one vote per opening.
Overlapping eligible updates within each opening share that vote."""

import numpy as np
import pandas as pd
from crocoiteflashnet16 import FILE, NAMES, development, g, m, sample
from crocoitepivothelp16 import opening
from crocoitepivotscore16 import score, units


def panels(z, a):
    q = opening(z)[0]
    ix = np.flatnonzero(a["opening"] >= 0)
    s = a["s"][ix]
    r = np.searchsorted(q, s) if (np.diff(q) > 0).all() else None
    if r is None:
        index = np.full(len(z["r"]), -1)
        index[q] = np.arange(len(q))
        r = index[s]
    assert (r >= 0).all()
    np.testing.assert_array_equal(q[r], s)
    b = {k: z[k][q] for k in ("r", "t", "i", "j")}
    return b, r, ix


def calls(rows, d, z, a, ix, r, p, split, design, y, endpoint, thresholds):
    u = a["u"][ix]
    h = a["h"][ix]
    for cut in thresholds:
        ok = np.flatnonzero(p >= cut)
        if not len(ok):
            continue
        order = ok[np.lexsort((u[ok], -p[ok], h[ok], r[ok]))]
        pick = order[np.unique(r[order], return_index=True)[1]]
        good = pick[y[pick, endpoint] > 0]
        delay = a["hit"][ix[good]] - h[good]
        rows.append(
            dict(
                panel="call",
                scope=NAMES[endpoint],
                split=split,
                design=design,
                cut=cut,
                n=len(pick),
                forecast=p[pick].mean(),
                hits=len(good),
                before=y[pick, 1].sum(),
                late=y[pick, 2].sum(),
                trade=y[pick, 4].sum(),
                lead=np.median(delay) / 64 if len(delay) else np.nan,
                open=a["line"][ix[pick]].sum(),
            )
        )
        if split == "strict" and design == "full" and cut == 0.2 and endpoint == 0:
            for flag in (1, 2, -1):
                sel = pick[y[pick, flag] > 0] if flag >= 0 else pick[y[pick, 0] == 0]
                if not len(sel):
                    continue
                j = sel[0]
                k = ix[j]
                s = a["s"][k]
                print(
                    d.iloc[z["r"][s]][["demo", "round"]].tolist(),
                    z["t"][s] + h[j],
                    h[j],
                    z["i"][s],
                    z["j"][s],
                    u[j],
                    p[j],
                    a["hit"][k] - h[j],
                    a["death"][k] - h[j],
                    a["line"][k],
                    y[j],
                )


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        a = {k: f[k] for k in ("s", "h", "opening", "hit", "death", "u", "line", "multiple", "y")}
        b, r, ix = panels(z, a)
        h = a["h"][ix]
        y = a["y"][ix]
        mask = dict(
            all=h >= 16,
            later=h > 16,
            hidden=~a["line"][ix],
            visible=a["line"][ix],
            multiple=a["multiple"][ix],
            start=h == 16,
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = {k.removeprefix(split + "_"): f[k][ix].astype(float) for k in f.files if k.startswith(split + "_")}
            direct = pred.pop("direct")
            loss = {k: (p - y) ** 2 for k, p in pred.items()}
            plan = units(b, r, mask)
            score(rows, d, plan, split, "event", loss, NAMES, "full")
            score(
                rows,
                d,
                plan,
                split,
                "direct",
                dict(direct=(direct - y[:, :1]) ** 2, full=loss["full"][:, :1]),
                ["reply"],
                "full",
            )
            for name in ("full", "frozen", "peer", "direct"):
                p = direct if name == "direct" else pred[name]
                for j in range(min(p.shape[1], 2)):
                    calls(rows, d, z, a, ix, r, p[:, j], split, name, y, j, (0.05, 0.1, 0.2, 0.3, 0.5))
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
