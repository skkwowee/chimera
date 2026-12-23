"""Which living ally trades the victim? Landmark +16, deadline +128.

A trade requires the shooter to kill the victim and then die strictly
later to a third player on the victim's side. The cases are disjoint.
Sum fitted ally probabilities, capping at one. Pulse controls change
helper features only, keeping the duel snapshot constant. The choice
subset is retrospective among trades with at least two candidates.
"""

import numpy as np
import pandas as pd
from crocoitepulseally16 import at, degrees, development, g, m, prepare, refresh, sample
from crocoitepulsepath16 import FILE, exchange, outcomes
from crocoitepulsescore16 import e, plans, setup, slot, timing


def duel(z):
    q = np.arange(len(z["r"]))
    i, j = z["i"], z["j"]
    a = at(z, 16)
    aim = degrees(a)
    clear = refresh(z)[:, 1, :, :, 0]
    dist = np.linalg.norm(a[q, i, :3] - a[q, j, :3], axis=1)
    return np.c_[
        a[q, j, 5],
        a[q, j, 7],
        a[q, j, 14] > 0,
        np.exp(-dist / 850),
        clear[q, i, j],
        clear[q, i, j] * np.exp(-aim[q, i, j] / 10),
        clear[q, j, i] * np.exp(-aim[q, j, i] / 10),
    ]


def alerts(rows, b, d, units, split, name, p, y, lead, top, identity):
    for cut in (0.1, 0.15, 0.25, 0.35):
        sel = e.first_crossing(b, p, cut)
        if not len(sel):
            continue
        good = sel[y[sel]]
        rows.append(
            dict(
                panel="alert",
                split=split,
                scope="first",
                design=name,
                cut=cut,
                n=len(sel),
                eligible=len(units["round"][0]),
                hits=len(good),
                useful=(lead[good] >= 16).sum(),
                forecast=p[sel].mean(),
                observed=y[sel].mean(),
                lead=np.median(lead[good]) / 64 if len(good) else np.nan,
                top_hits=identity[good, top[good]].sum() if name == "full" else np.nan,
            )
        )
        if split == "strict" and cut == 0.25 and name == "full":
            for tag, ids in [("hit", good[identity[good, top[good]]]), ("miss", sel[~y[sel]])]:
                if len(ids):
                    a = ids[p[ids].argmax()]
                    h = d.iloc[b["r"][a]]
                    print(
                        tag,
                        h.demo,
                        h["round"],
                        b["t"][a],
                        slot(b["i"][a]),
                        slot(b["j"][a]),
                        slot(top[a]),
                        p[a],
                        lead[a],
                    )


def main():
    d, z = development()[0], sample()
    b, use, units = setup(z)
    arms, masks, _ = prepare(z)
    r, u = np.where(masks["all"])
    labels = exchange(z)[0] & masks["all"]
    identity = labels[use]
    assert (identity.sum(1) <= 1).all()
    y = identity.any(1)
    np.testing.assert_array_equal(y, outcomes(z) % 5 == 4)
    lead = timing(z)[0][use] - 16
    assert ((lead[y] > 0) & (lead[y] <= 112)).all()
    context = duel(z)[r]
    arms["helper"] = arms["full"]
    sizes = masks["all"][use].sum(1)
    choice = plans(b, y & (sizes >= 2))["round"]
    rows = []
    with np.load(FILE) as f:
        for k in b:
            np.testing.assert_array_equal(f[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            ps = {"direct": f[split + "_direct"][:, 2], "joint": f[split + "_full"][:, 2]}
            errs = {}
            for name in ("full", "wrong", "stale", "mute", "sequence", "helper", "still", "blind"):
                if split != "strict" and name not in ("full", "wrong", "stale"):
                    continue
                x = arms[name] if name == "helper" else np.c_[arms[name], context]
                p = np.zeros(labels.shape)
                for tr, te in zip(*cv, strict=True):
                    train, test = tr[r], te[r]
                    a, st = m.transform(x, train)
                    p[r[test], u[test]] = m.expit(st(x[test]) @ m.logistic(a, labels[r[train], u[train]], penalty=65))
                p = p[use]
                ps[name] = p.sum(1).clip(0, 1)
                best = p.argmax(1)
                if name == "full":
                    top = best
                    ps["maximum"] = p.max(1)
                    ps["product"] = 1 - np.prod(1 - p, axis=1)
                errs[name] = np.c_[
                    ((p - identity) ** 2).sum(1) / sizes.clip(1), 1.0 - identity[np.arange(len(y)), best]
                ]
            for scope, (rr, reduce) in units.items():
                meta = d.iloc[rr].reset_index(drop=True)
                loss = {k: reduce(((v - y) ** 2)[:, None]) for k, v in ps.items()}
                for k, v in loss.items():
                    if k != "full":
                        g.summarize(rows, meta, "trade", split, scope, k + "_vs_full", ["brier"], v, loss["full"])
                if scope == "round":
                    print(split, len(rr), int(y.sum()), {k: round(float(v.mean()), 6) for k, v in loss.items()})
            for scope, (rr, reduce), col in [("choice", choice, 1), ("candidate", plans(b, sizes > 0)["round"], 0)]:
                meta = d.iloc[rr].reset_index(drop=True)
                loss = {k: reduce(v[:, [col]]) for k, v in errs.items()}
                for k, v in loss.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            meta,
                            "identity",
                            split,
                            scope,
                            k + "_vs_full",
                            ["top_miss" if col else "brier"],
                            v,
                            loss["full"],
                        )
            for name in ("full", "direct", "joint"):
                alerts(rows, b, d, units, split, name, ps[name], y, lead, top, identity)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelaytrade.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
