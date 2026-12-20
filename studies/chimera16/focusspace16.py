"""Does a potential shared line past walls predict action or shared damage?"""

import numpy as np
import pandas as pd
from focustime16 import features as angles
from focusvictim16 import labels as damage
from focusvictim16 import masks
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights
from quietfocus16 import features
from quietmate16 import features as timing
from quietpeek16 import design
from quietrace16 import labels


def make(d, h):
    r, j, v = design(d, h)
    z = timing(h, r, j)["near"]
    active = z[:, 0] > 0
    r, j = r[active], j[active]
    f = features(h, r, j)
    x = np.c_[v["stop"][active], z[active], f["base"]]
    a = angles(h, r, j)
    np.testing.assert_allclose(a["latest"], f["shared"][:, 5:])
    variants = {k: np.c_[x, m] for k, m in a.items()}
    v = variants["latest"]
    cache = np.load(OUT / "focuswall-local.npz")
    np.testing.assert_array_equal([r, j], [cache["r"], cache["j"]])
    for key in ("raw", "wall", "utility", "blocked"):
        variants[key] = np.c_[v, cache[key]]
    variants["both"] = np.c_[v, cache["raw"], cache["wall"]]
    variants["full"] = np.c_[variants["both"], cache["utility"]]
    return r, j, variants, cache


def main():
    d, h, _, _ = development()
    r, j, variants, z = make(d, h)
    y, t = labels(r, j)
    hits = damage(r, j)
    y.update(anyhit=hits["any"], same=hits["same"])
    _, target, _ = masks(r, j)
    c = (r < len(load_forecasts()[0])).sum()
    frame = d.iloc[r[:c]].reset_index(drop=True)
    w = weights(frame)
    raw, wall, utility = [z[key][:c, 0] >= np.exp(-1) for key in ("raw", "wall", "utility")]
    groups = dict(miss=~raw, blocked=raw & ~wall, obscured=wall & ~utility, clear=utility)
    assert sum(g.sum() for g in groups.values()) == c
    stats = []
    for key, m in groups.items():
        ix = np.flatnonzero(m)
        stats.append(
            dict(group=key, n=len(ix), prior=target[ix].any(1).sum(), **{k: v[ix].sum() for k, v in y.items()})
        )
    out = pd.DataFrame(stats)
    out.to_csv(OUT / "focusgroups.csv", index=False)
    print(out.to_string(index=False))
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for name, label in y.items():
                for key, x in variants.items():
                    dst = pred.setdefault((name, key), np.full(c, np.nan))
                    dst[b] = fit(x, label, a, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(
            OUT / f"focusspace-{split}-local.npz", r=r[:c], j=j[:c], **{k + "_" + v: p for (k, v), p in pred.items()}
        )
        for name, label in y.items():
            truth = label[:c]
            for k, ctrl in [
                ("latest", "prior"),
                ("latest", "lag"),
                ("raw", "latest"),
                ("wall", "raw"),
                ("wall", "blocked"),
                ("utility", "wall"),
                ("both", "raw"),
                ("full", "both"),
                ("full", "latest"),
            ]:
                p, q = pred[name, k], pred[name, ctrl]
                loss = (truth - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=name,
                        model=k,
                        control=ctrl,
                        n=c,
                        events=truth.sum(),
                        rate=w @ truth,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(frame, w, (truth - q) ** 2 - loss),
                    )
                )
        unit = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy() * 10 + j[:c]
        order = np.lexsort((frame.seconds.to_numpy(), unit))
        for k in variants:
            p = pred["action", k]
            for level in (0.2, 0.35):
                pick = order[p[order] >= level]
                ix = pick[np.unique(unit[pick], return_index=True)[1]]
                hit = ix[y["action"][ix]]
                calls.append(
                    dict(
                        split=split,
                        model=k,
                        level=level,
                        eligible=np.unique(unit).size,
                        calls=len(ix),
                        hits=len(hit),
                        false=len(ix) - len(hit),
                        mean=p[ix].mean(),
                        precision=len(hit) / len(ix),
                        lead=np.median(t[hit]) / 64,
                        lead32=(t[hit] >= 32).sum(),
                        deal=y["deal"][ix].sum(),
                        take=y["take"][ix].sum(),
                        same=y["same"][ix].sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "focusspace.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "focusspacecalls.csv", index=False)
    print(out.query("target=='action'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
