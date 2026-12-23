"""Can the Ts finish without a plant by 12 seconds after the update?

Use only preplant +16 reports with both participants alive. Compare the
least reachable live defender with average pressure. Rotate aim and lines
among live players on each team, preserving actual distances. Geometry
and event estimates do not establish player knowledge.
"""

import numpy as np
import pandas as pd
from crocoitemapcarrier16 import features, fit
from crocoitemapscore16 import cohort, development, e, g, m, sample, setup, updated
from crocoitepulsevalue16 import at, degrees, rays, refresh, rotate


def designs(d, z):
    h = cohort(z)
    base = updated(d, z)[h]
    carrier = features(d, z)["full"]
    a = at(z, 16)[h]
    old = at(z, -1)[h]
    live = (a[:, :, 5] > 0) & z["live"][h]
    ts = live[:, :5]
    ct = live[:, 5:]
    assert (ts.any(1) & ct.any(1)).all()
    valid = ts[:, :, None] & ct[:, None, :]

    def proximity(x):
        delta = x[:, :5, None, :3] - x[:, None, 5:, :3]
        return np.exp(-np.linalg.norm(delta, axis=3) / 1200) * valid

    cur = proximity(a)
    past = proximity(old)

    def attack(x, lines):
        aim = np.exp(-degrees(x) / 10) * lines * (x[:, :, 14, None] <= 0)
        return np.stack([lines, aim], 3)

    current = attack(a, refresh(z)[h, 1, :, :, 0])
    stale = attack(old, rays(z)[h, 2, :, :, 0])
    peer = rotate(live)
    wrong = current[np.arange(len(a))[:, None, None], peer[:, :, None], peer[:, None, :]]

    def make(mode):
        pair = dict(stale=stale, wrong=wrong).get(mode, current)
        dist = past if mode == "stale" else cur
        near = np.sort(dist, axis=1)
        nearest = near[:, -1]
        second = near[:, -2]
        out = [carrier]

        def add(v):
            out.append((v * ct).sum(1) / ct.sum(1))
            if mode != "mean":
                out.append(np.where(ct, v, np.inf).min(1))

        add(nearest)
        add(second)
        add(nearest * (1 - a[:, 5:, 5] / 100))
        if mode not in ("still", "stale"):
            add(nearest - past.max(1))
        if mode != "distance":
            visible = pair[:, :5, 5:, 0] * valid
            aim = pair[:, :5, 5:, 1] * valid
            reply = pair[:, 5:, :5, 1].transpose(0, 2, 1) * valid
            add(visible.max(1))
            add((visible.sum(1) >= 2).astype(float))
            add(aim.max(1))
            add((aim * (1 - reply)).max(1))
            add((dist * visible).max(1))
            add((dist * (1 - reply)).max(1))
            add((nearest + aim.max(1)) * (1 - reply.max(1)))
        return np.column_stack(out)

    return dict(
        base=base, carrier=carrier, **{k: make(k) for k in ("full", "mean", "distance", "wrong", "stale", "still")}
    )


def main():
    d = development()[0]
    z = sample()
    b, units, _, lag = setup(z)
    remain = z["remaining"][cohort(z)] - 16
    win = d.win.to_numpy()[b["r"]] > 0
    y = ((remain <= 768) & np.isinf(lag) & win).astype(float)
    print(len(y), y.sum(), flush=True)
    xx = designs(d, z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        preds = {k: fit(x, y, cv) for k, x in xx.items()}
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((p - y) ** 2)[:, None]) for k, p in preds.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "clear",
                        split,
                        scope,
                        k + "_vs_full",
                        ["no_plant_T12"],
                        v,
                        err["full"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()}, flush=True)
        for k in ("full", "carrier", "distance"):
            p = preds[k]
            for cut in (0.25, 0.5, 0.7):
                sel = e.first_crossing(b, p, cut)
                if not len(sel):
                    continue
                good = sel[y[sel] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design=k,
                        cut=cut,
                        n=len(sel),
                        eligible=len(units["round"][0]),
                        hits=len(good),
                        forecast=p[sel].mean(),
                        observed=y[sel].mean(),
                        lead=np.median(remain[good]) / 64 if len(good) else np.nan,
                    )
                )
                if split == "strict" and k == "full" and cut == 0.5:
                    for q in sel[:6]:
                        info = d.iloc[b["r"][q]]
                        print(info.demo, info["round"], b["t"][q] + 16, p[q], remain[q] / 64, lag[q] / 64, win[q])
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathclear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
