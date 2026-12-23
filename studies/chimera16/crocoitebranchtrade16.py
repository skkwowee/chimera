"""Trade forecast for damage exhausting pre-impact HP.

Only a different teammate already alive before the cue can trade.
Require the source to kill the victim and a strictly later kill by the
teammate on that source within 128 ticks of the damage. This excludes
delayed retaliation by the victim. Use indexed injuries, eligible even
when no ally survives. Compare the original summed ally probabilities
against direct logistic forecasts fitted on eligible training episodes.
Select each first call within a round, highest probability on ties.
All intervals resample development series with predictions fixed.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from crocoiteonsetloss16 import FILE, exchange, rotate
from crocoiteonsetscore16 import at, data, e, events, g, m, plans, rays, slot


def features(z):
    a = at(z, -1)
    b = at(z, -16)
    q = np.arange(len(a))
    i, j = z["i"], z["j"]
    ally = z["live"] & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    hp = a[:, :, 5] / 100
    flash = a[:, :, 14] > 0
    shot = events(z)("shot", -17, -1) > 0
    vis = rays(z)
    near = np.linalg.norm(a[:, :, :3] - a[q, j, None, :3], axis=2)

    def pool(x):
        return (x * ally).max(1)

    base = np.c_[
        ally.sum(1),
        z["live"].sum(1),
        hp[q, i],
        a[q, i, 7] / 4500,
        np.exp(-near[q, i] / 700),
        pool(np.exp(-near / 400)),
        i < 5,
        (z["t"] - z["start"]) / 6400,
    ]
    peer = rotate(z["live"])[q, i]

    def evaluate(pose, h, target):
        aim = degrees(pose)
        pos = pose[:, :, :3]
        dist = np.linalg.norm(pos - pos[q, target, None], axis=2)
        angle = aim[q, :, target]
        line = vis[q, h, :, target, 0]
        smoke = vis[q, h, :, target, 1]
        view = line * np.exp(-angle / 20)
        ready = view * (~flash) * (pose[:, :, 9] == 0)
        closeness = np.exp(-dist / 700)
        out = np.c_[
            pool(closeness),
            pool(line),
            pool(view),
            pool(view * closeness),
            pool(np.exp(-angle / 30)),
            (line * ally).sum(1),
            pool(line * np.exp(-aim[q, target] / 20)),
        ]
        danger = (
            vis[:, h, :, :, 0].transpose(0, 2, 1)
            & ((np.arange(10) // 5) != j[:, None, None] // 5)
            & (np.arange(10) != target[:, None, None])
        )
        danger = (danger * np.exp(-aim.transpose(0, 2, 1) / 20)).max(2)
        step = a[:, :, :3] - b[:, :, :3]
        dot = (step * (pos[q, target, None] - pos)).sum(2) / dist.clip(1)
        extra = np.c_[
            pool(ready),
            pool(ready * shot),
            pool(ready * hp),
            pool(ready * (1 - danger)),
            pool(smoke * closeness),
            pool(closeness * flash),
            pool(closeness * shot),
            pool(view * flash),
            flash[q, target],
            pool(closeness * np.tanh(dot / 35)),
        ]
        return out, extra

    geo, extra = evaluate(a, 2, i)
    earlier, _ = evaluate(b, 1, i)
    wrong, _ = evaluate(a, 2, peer)
    return ally, dict(
        base=base,
        sequence=np.c_[base, earlier, geo],
        geometry=np.c_[base, geo],
        prior=np.c_[base, earlier],
        wrong=np.c_[base, wrong],
        full=np.c_[base, geo, extra],
        utility=np.c_[base, geo, extra[:, [0, 4, 5, 7, 8]]],
    )


def main():
    d, z, bank = data(FILE)
    a = at(z, -1)
    q = np.arange(len(a))
    fatal = z["dmg"] >= a[q, z["j"], 5]
    ally, x = features(z)
    outcome, _ = exchange(z)
    y = (outcome & ally).any(1).astype(float)
    print(fatal.sum(), outcome[fatal].sum(), y[fatal].sum())
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, u, v, _, kind, _ = f["events"].T
    valid = (kind == 1) & (u >= 0) & (v >= 0) & (u // 5 != v // 5)
    clock = np.sort((r[valid].astype(np.int64) * 100 + u[valid] * 10 + v[valid]) * 10**7 + t[valid])
    key = (z["r"].astype(np.int64) * 100 + outcome.argmax(1) * 10 + z["i"]) * 10**7 + z["t"]
    lag = np.append(clock, 10**17)[np.searchsorted(clock, key)] - key
    assert (lag[y > 0] <= 128).all()
    units = plans(z, fatal)
    units["support"] = plans(z, fatal & (x["geometry"][:, 9] > 0))["round"]
    units["blocked"] = plans(z, fatal & (x["geometry"][:, 9] == 0))["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = {"graph": (bank[split + "_full"][:, :, 5] * ally).sum(1).clip(0, 1)}
        for name, v in x.items():
            s = np.zeros(len(a))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(v, tr & fatal)
                b = m.logistic(train, y[tr & fatal], penalty=65)
                s[te & fatal] = m.expit(st(v[te & fatal]) @ b)
            p[name] = np.where(ally.any(1), s, 0)
        p["blend"] = (p["graph"] + p["full"]) / 2
        for scope, (rid, reduce) in units.items():
            err = {k: reduce(((v - y) ** 2)[:, None]) for k, v in p.items()}
            for name, v in err.items():
                if name != "full":
                    g.summarize(
                        rows,
                        d.iloc[rid].reset_index(drop=True),
                        "trade",
                        split,
                        scope,
                        name + "_vs_full",
                        ["trade"],
                        v,
                        err["full"],
                    )
            g.summarize(
                rows,
                d.iloc[rid].reset_index(drop=True),
                "trade",
                split,
                scope,
                "graph_vs_geometry",
                ["trade"],
                err["graph"],
                err["geometry"],
            )
            if scope == "round":
                print(split, len(rid), {k: round(float(v.mean()), 6) for k, v in err.items()}, flush=True)
        for name in ("graph", "geometry", "full", "blend"):
            for cut in (0.15, 0.25, 0.4):
                sel = e.first_crossing(z, np.where(fatal, p[name], -1), cut)
                if not len(sel):
                    continue
                hits = sel[y[sel] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design=name,
                        endpoint="trade",
                        cut=cut,
                        n=len(sel),
                        eligible=len(units["round"][0]),
                        hits=len(hits),
                        forecast=p[name][sel].mean(),
                        observed=y[sel].mean(),
                        median_s=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                    )
                )
                if split == "strict" and name == "geometry" and cut == 0.25:
                    for b in (0, 1):
                        ids = sel[y[sel] == b]
                        if not len(ids):
                            continue
                        j = ids[p[name][ids].argmax()]
                        rr = d.iloc[z["r"][j]]
                        print(
                            rr.demo,
                            rr["round"],
                            z["t"][j],
                            slot(z["i"][j]),
                            slot(z["j"][j]),
                            p[name][j],
                            b,
                            slot(outcome[j].argmax()) if b else "-",
                            lag[j] if b else "-",
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchtrade.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
