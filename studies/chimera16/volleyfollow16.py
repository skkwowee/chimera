"""Given a candidate first gun kill, will there be another within five seconds of the cutoff?

The model never sees the actual time of the first kill. Compare whole
side summaries with disjoint and shared exposure of the remaining
players and a living teammate reassignment. Kill order ties share mass.
"""

import numpy as np
import pandas as pd
from cascadegrid16 import BACK, load
from commitstrict16 import compare
from coststate16 import read as state
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from volleyfirst16 import folds
from volleygrid16 import SECOND, read, sequences


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    z = load()
    s = state()
    for table in [s, z]:
        np.testing.assert_array_equal(r, table["r"])
    possible = s["valid"] & s["valid"][:, SECOND].any(2)
    np.testing.assert_array_equal(possible, s["valid"] & z["possible"][:, BACK])
    features = dict(base=z["base"], pair=s["pair"])
    del s
    for key in ["pool", "duel", "wrong"]:
        features[key] = np.concatenate([z[key], z[key][:, BACK]], axis=2)
    del z
    idx, w, k, l = sequences(t)
    take = k >= 0
    idx, w, k, l = idx[take], w[take], k[take], l[take]
    y = l >= 0
    ok = possible[idx, k]
    assert not y[~ok].any()
    cols = ["base", "pair", "pool"]
    forms = dict(full=cols + ["duel"], pool=cols, wrong=cols + ["wrong"])
    samples = {key: v[idx, k].astype(float) for key, v in features.items()}
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        with np.load(OUT / f"volleyfirst-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            first = f["full"][:, :50]
        pred = {key: np.zeros((len(r), 50)) for key in forms}
        for step, (a, b) in enumerate(groups):
            train = a[idx] & ok
            for key, fields in forms.items():
                x = np.column_stack([samples[q][train] for q in fields])
                m = LogisticRegression(C=0.12, solver="newton-cholesky", max_iter=60, tol=2e-6).fit(
                    x, y[train], sample_weight=w[train]
                )
                assert m.n_iter_.max() < 60
                test = np.concatenate([features[q][b] for q in fields], axis=2)
                pred[key][b] = expit(test @ m.coef_[0] + m.intercept_[0]) * possible[b]
            if step % 25 == 0:
                print(split, step, flush=True)
        np.savez(OUT / f"volleyfollow-{split}-local.npz", r=r[use], **{k: v[use] for k, v in pred.items()})
        for task in ["conditional", "two"]:
            given = task == "conditional"
            mask = use[idx] if given else use
            loc = idx[mask] if given else np.flatnonzero(use)
            frame = d.iloc[r[loc]]
            wt = w[mask] if given else np.ones(len(frame))
            wt = wt / wt.sum()
            obs = y[mask] if given else t["l"][use] >= 0
            bank = {key: p[idx[mask], k[mask]] if given else (p[use] * first).sum(1) for key, p in pred.items()}
            if split == "strict" and not given:
                with np.load(OUT / "cascadepath-local.npz") as f:
                    np.testing.assert_array_equal(r, f["r"])
                    bank["direct"] = f["live"][:, list(f["targets"]).index("two")]
            for ref, p in bank.items():
                if ref == "full":
                    continue
                old, new = (p - obs) ** 2, (bank["full"] - obs) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=len(frame),
                        observed=wt @ obs,
                        expected=wt @ bank["full"],
                        base=wt @ old,
                        brier=wt @ new,
                        gain=wt @ (old - new),
                        **compare(frame, old - new, wt),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "volleyfollow.csv", index=False)
    print(df.head(5).iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
