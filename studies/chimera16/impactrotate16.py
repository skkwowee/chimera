"""Does rotation add information given the helper's last pre-impact aim?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impacthelper16 import candidates
from impactoccur16 import fit
from impactturn16 import features
from order16 import interval, weights


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, x, hit, lag, _ = candidates(d, h)
    e = r[idx]
    scored = e < n
    z = features(d, h, r, j, idx, k)
    common = np.c_[x["prior"], x["geom"][:, 8:14]]
    variants = {key: np.c_[common, v] for key, v in z.items()}
    ans = np.load(OUT / "retaliate-local.npz")["answer"][r, j]
    ally = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    active = (ally & (ans[..., 3:5].any(2) | ans[..., 6:].any(2))).any(1)
    rows = []
    for split in ("teams", "maps"):
        for target, y in dict(any=hit, after6=lag > 6, after16=lag > 16).items():
            pred = {key: np.full(len(e), np.nan) for key in variants}
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.flatnonzero(np.isin(e, tr))
                b = np.flatnonzero(np.isin(e, te))
                if not len(b):
                    continue
                assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                for key, v in variants.items():
                    pred[key][b] = fit(v, y, a, b)
            assert all(np.isfinite(p[scored]).all() for p in pred.values())
            for scope, mask in dict(all=scored, quiet=scored & ~active[idx]).items():
                take = np.flatnonzero(mask)
                frame = d.iloc[e[take]].reset_index(drop=True)
                w = weights(frame)
                for key, ctrl in [("turn", "current"), ("turn", "translation"), ("turn", "wrong"), ("turn", "lag")]:
                    p, q = pred[key][take], pred[ctrl][take]
                    loss = (y[take] - p) ** 2
                    rows.append(
                        dict(
                            split=split,
                            target=target,
                            scope=scope,
                            model=key,
                            control=ctrl,
                            n=len(take),
                            events=y[take].sum(),
                            rate=w @ y[take],
                            mean=w @ p,
                            brier=w @ loss,
                            **interval(frame, w, (y[take] - q) ** 2 - loss),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactrotate.csv", index=False)
    print(out.query("scope=='all' and control=='current'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
