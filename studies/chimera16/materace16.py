"""Does proximity to a firing or slowing teammate predict the next exchange?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights
from quietmate16 import features
from quietpeek16 import design
from quietrace16 import labels


def main():
    d, h, _, _ = development()
    r, j, v = design(d, h)
    c = (r < len(load_forecasts()[0])).sum()
    y, t = labels(r, j)
    f = d.iloc[r[:c]].reset_index(drop=True)
    z = features(h, r, j)
    z["fire"] = z["near"][:, :6]
    z["recent"] = z["near"][:, [0, 1, 2, 3, 4, 6]]
    z["earlier"] = z["near"][:, [0, 1, 2, 3, 5, 7]]
    variants = {k: np.c_[v["stop"], x] for k, x in z.items()}
    rows = []
    calls = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"quietrace-{split}-local.npz")
        np.testing.assert_array_equal([r[:c], j[:c]], [old["r"], old["j"]])
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            u = a[y["action"][a]]
            for key, x in variants.items():
                for target, label in y.items():
                    name = target + "_" + key
                    dst = pred.setdefault(name, np.full(c, np.nan))
                    dst[b] = fit(x, label, a if target == "action" else u, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        for target in y:
            pred[target + "_solo"] = old[target + "_stop" + ("" if target == "action" else "_cond")]
        np.savez(OUT / f"materace-{split}-local.npz", r=r[:c], j=j[:c], **pred)
        for target, label in y.items():
            for scope in ["all"] if target == "action" else ["all", "conditional"]:
                ix = np.flatnonzero(y["action"][:c]) if scope == "conditional" else np.arange(c)
                frame = f.iloc[ix].reset_index(drop=True)
                w = weights(frame)
                scores = {k: pred[target + "_" + k][ix] for k in [*variants, "solo"]}
                if scope == "all" and target != "action":
                    scores = {k: p * pred["action_" + k][ix] for k, p in scores.items()}
                truth = label[ix]
                for key, ctrl in [
                    ("team", "solo"),
                    ("near", "team"),
                    ("near", "wrong"),
                    ("near", "fire"),
                    ("recent", "earlier"),
                    ("near", "solo"),
                ]:
                    p, q = scores[key], scores[ctrl]
                    loss = (truth - p) ** 2
                    rows.append(
                        dict(
                            split=split,
                            target=target,
                            scope=scope,
                            model=key,
                            control=ctrl,
                            n=len(p),
                            events=truth.sum(),
                            rate=w @ truth,
                            mean=w @ p,
                            brier=w @ loss,
                            **interval(frame, w, (truth - q) ** 2 - loss),
                        )
                    )
        group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy() * 10 + j[:c]
        order = np.lexsort((f.seconds.to_numpy(), group))
        for key in ("solo", "team", "near", "wrong"):
            p = pred["action_" + key]
            for level in (0.1, 0.2, 0.35):
                pick = order[p[order] >= level]
                ix = pick[np.unique(group[pick], return_index=True)[1]]
                hit = ix[y["action"][ix]]
                calls.append(
                    dict(
                        split=split,
                        model=key,
                        level=level,
                        eligible=np.unique(group).size,
                        calls=len(ix),
                        hits=len(hit),
                        false=len(ix) - len(hit),
                        mean=p[ix].mean(),
                        precision=len(hit) / len(ix),
                        lead=np.median(t[hit]) / 64,
                        lead32=(t[hit] >= 32).sum(),
                        deal=y["deal"][ix].sum(),
                        take=y["take"][ix].sum(),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "materace.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "materacecalls.csv", index=False)
    print(out.query("model=='near' and control in ['wrong','solo']").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
