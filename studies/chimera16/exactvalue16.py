"""Predict opening side victory on an intact 5v4, development only.

Use one shared logistic value function across four landmarks. Fit only
training labels for the next kill. Compute the five scenario values
for every held row and integrate over held competing-role forecasts.
Compare direct refits on the same outcomes with no scenario inputs.
"""

import numpy as np
import pandas as pd
from exactrole16 import design, read
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from popwin16 import fit
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def inputs(d, t, roles):
    r, x, k = t["r"], t["now"], t["k"]
    index = np.arange(len(r))
    side = k // 5
    live = x[:, :, 5] > 0
    opening = np.load(OUT / "freezebuy-local.npy")[r, 0]
    assert (opening[:, :, 0] > 0).all()

    def total(v):
        team = (v * live).reshape(-1, 2, 5).sum(2)
        return team[index, side] - team[index, 1 - side]

    hp, armor, gear = x[:, :, 5:8].transpose(2, 0, 1)
    base = np.c_[
        side,
        t["clock"],
        x[:, :, 13].max(1),
        total(hp),
        total(armor),
        total(gear),
        total(gear >= 3500),
        total(opening[:, :, 12]),
        total(opening[:, :, 13:16].any(2)),
        hp[index, k],
        gear[index, k],
    ]
    current = roles["full"].reshape(len(r), 4, -1)
    # Strong direct inputs include both the maxima and offensive imbalance.
    contrast = np.c_[current[:, :2].max(1) - current[:, 2:].max(1), current.max(1)]
    state = roles["roster"].shape[1]
    return dict(base=base, direct=np.c_[base, contrast[:, state : current.shape[2]]])


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r, age, k = t["r"], t["age"], t["k"]
    y = (d.win.to_numpy(int)[r] == (k < 5)).astype(int)
    forms, label = design(t)
    inputs_ = inputs(d, t, forms)
    truth = label.reshape(-1, 4, 2)
    truth = np.concatenate([truth, 1 - truth.sum(1, keepdims=True)], axis=1)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"exactrole-{split}-local.npz") as z:
            np.testing.assert_array_equal([r[use], age[use], t["tick"][use]], [z["r"], z["age"], z["tick"]])
            np.testing.assert_array_equal(z["truth"], truth[use])
            prob = {
                key: z[key]
                for key in ("roster", "action", "opening", "place", "full", "frozen_aim", "peer_aim", "other", "aim")
            }
        both = {}
        for key, x in inputs_.items():
            p = np.full(len(r), np.nan)
            values = np.full((len(r), 5, 2), np.nan)
            for a, b in sets(d, n, r, split):
                sc = StandardScaler().fit(x[a])
                train, test = sc.transform(x[a]), sc.transform(x[b])
                c = 0.006 if key == "base" else 0.001
                p[b] = fit(train, y[a], c).predict_proba(test)[:, 1]
                for u in range(2):
                    # Discount role-specific deviations. Pool direction.
                    opt = np.c_[np.eye(5) * 2, [4, 4, -4, -4, 0]]
                    context = truth[a, :, u] @ opt
                    m = fit(np.c_[train, context], y[a], c)
                    logit = test @ m.coef_[0, :-6] + m.intercept_[0]
                    values[b, :, u] = expit(logit[:, None] + opt @ m.coef_[0, -6:])
            assert np.isfinite(values[use]).all()
            both[key] = p[use]
            both[key + "_values"] = values[use]
        np.savez_compressed(OUT / f"exactvalue-{split}-local.npz", r=r[use], tick=t["tick"][use], age=age[use], **both)
        for col, horizon in enumerate((2, 5)):
            preds = {key: both[key] for key in inputs_}
            for key in inputs_:
                for mode, v in prob.items():
                    preds[key + "_" + mode] = (both[key + "_values"][:, :, col] * v[:, :, col]).sum(1)
            for scope, sub in (("all", use), ("at_kill", age == 0), ("half", age == 32), ("second", age == 64)):
                m = use & sub
                diff = setup(d, r[m])
                loss = {key: (v[m[use]] - y[m]) ** 2 for key, v in preds.items()}
                for key, l in loss.items():
                    base = key.split("_")[0]
                    ref = base if key.endswith("_full") else base + "_full" if "_" in key else "base"
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            seconds=horizon,
                            model=key,
                            ref=ref,
                            n=m.sum(),
                            rate=y[m].mean(),
                            forecast=preds[key][m[use]].mean(),
                            brier=l.mean(),
                            **diff(loss[ref] - l),
                        )
                    )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactvalue.csv", index=False)
    print(report.query("scope=='half' and model in ('base_full','direct_full')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
