"""First gun damage after a living teammate fires, conditional on quiet own history."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights
from quietfocus16 import features
from quietmate16 import features as timing
from quietpeek16 import design
from quietrace16 import labels


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, v = design(d, h)
    z = timing(h, r, j)["near"]
    active = z[:, 0] > 0
    base = np.c_[v["stop"][active], z[active]]
    r, j = r[active], j[active]
    f = features(h, r, j)
    assert (f["base"][:, 0] > 0).all()
    variants = {k: np.c_[base, x] for k, x in f.items()}
    variants["timing"] = base
    y, t = labels(r, j)
    y["decisive"] = y["deal"] | y["take"]
    c = (r < n).sum()
    frame = d.iloc[r[:c]].reset_index(drop=True)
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
            for name, target in dict(**y, direction=y["deal"]).items():
                u = a[y["decisive"][a]] if name == "direction" else a
                for k, x in variants.items():
                    dst = pred.setdefault((name, k), np.full(c, np.nan))
                    dst[b] = fit(x, target, u, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        for name in [*y, "direction", "product"]:
            mask = y["decisive"][:c] if name == "direction" else np.ones(c, bool)
            truth = y["deal" if name in ("direction", "product") else name][:c][mask]
            sample = frame[mask].reset_index(drop=True)
            w = weights(sample)
            scores = {
                k: (pred["direction", k] * pred["decisive", k] if name == "product" else pred[name, k])[mask]
                for k in variants
            }
            for k, ctrl in [
                ("base", "timing"),
                ("shared", "base"),
                ("shared", "wrong"),
                ("shared", "previous"),
                ("shared", "parallel"),
            ]:
                p, q = scores[k], scores[ctrl]
                loss = (truth - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=name,
                        model=k,
                        control=ctrl,
                        n=len(p),
                        events=truth.sum(),
                        rate=w @ truth,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(sample, w, (truth - q) ** 2 - loss),
                    )
                )
        unit = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy() * 10 + j[:c]
        order = np.lexsort((frame.seconds.to_numpy(), unit))
        for k in variants:
            p = pred["action", k]
            for level in (0.1, 0.2, 0.35):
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
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "focusrace.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "focusracecalls.csv", index=False)
    print(out.query("target in ['action','direction','deal']").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
