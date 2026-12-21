"""Predict the timing of the next kill jointly with both player identities.

Development. Three time bands starting at the end of the sampled kill
tick. Use training deaths only to fit the conditional timing given a
pair, test every eligible pair. Compare with independent discrete-time
competing hazards and an alternative that preserves the original pair
probability but replaces its timing distribution with normalized hazards.
No test label triggers removal from any risk set.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate, fields, race
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def forecast(d, n, t, r, e, a, b, role, event, forms, split):
    use = (r >= n) == (split == "extra")
    keep = use[e]
    idx = r[use]
    pos = use.cumsum()[e[keep]] - 1
    with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
        for key, x in dict(r=idx, e=pos, a=a[keep], b=b[keep]).items():
            np.testing.assert_array_equal(z[key], x)
        previous = z["cues"]
    lag = t["second_tick"][r] - t["first_tick"][r]
    period = np.where(lag > 0, np.searchsorted([32, 64], lag, side="right"), 3)
    assert ((period < 3) == (t["reply"][r] > 0)).all()
    x = forms["cues"]
    dims = forms["walls"].shape[1]
    # Keep the true static, lateral and cue features, swapping only
    # the forward block for a reversed or teammate trajectory.
    models = {k: forms[k] for k in ["motion", "walls", "cues"]}
    for key in ("reverse", "peer"):
        models[key] = np.c_[forms["strafe"], forms[key][:, dims:], x[:, dims + 12 :]]
        assert models[key].shape == x.shape
    factors = {k: np.full((len(e), 3), np.nan) for k in [*models, "role"]}
    hazards = np.full((len(e), 3), np.nan)
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train = np.isin(r, tr)[e]
        test = np.isin(r, te)[e]
        if not test.any():
            continue
        assert np.isnan(hazards[test]).all()
        fired = train & event
        which = period[e[fired]]
        counts = np.zeros((4, 3))
        np.add.at(counts, (role[fired], which), 1)
        assert (counts > 0).all()
        factors["role"][test] = counts[role[test]] / counts.sum(1, keepdims=True)[role[test]]
        for key, z in models.items():
            sc = StandardScaler().fit(z[fired])
            model = LogisticRegression(C=0.01, max_iter=500).fit(sc.transform(z[fired]), which)
            assert model.n_iter_.max() < 500
            factors[key][test] = model.predict_proba(sc.transform(z[test]))
        for k in range(3):
            train_k = train & (period[e] >= k)
            y = event & (period[e] == k)
            hazards[test, k] = race(x, y, e, train_k, test)
    for value in [*factors.values(), hazards]:
        np.testing.assert_array_equal(np.isfinite(value).all(1), keep)
    q = hazards[keep]
    none = np.stack([1 - np.bincount(pos, w, minlength=len(idx)) for w in q.T], axis=1)
    assert (none >= 0).all()
    survival = np.cumprod(np.c_[np.ones(len(idx)), none], axis=1)
    timed = q * survival[pos, :3]
    np.testing.assert_allclose(np.bincount(pos, timed.sum(1), minlength=len(idx)) + survival[:, -1], 1)
    pred = {k: v[keep] * previous[:, None] for k, v in factors.items()}
    pred["anchored"] = timed / timed.sum(1, keepdims=True) * previous[:, None]
    for v in pred.values():
        np.testing.assert_allclose(v.sum(1), previous)
    pred["hazard"] = timed
    # Clock allocation without pair-specific context. Redistribute
    # each hazard's total within role using the direct pair probabilities.
    with np.load(OUT / f"gapfreshhazard-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], idx)
        original = z["anchored_time"].transpose(0, 2, 1)[pos, role[keep]]
        frac = original / original.sum(1, keepdims=True)
        pred["clock"] = frac * previous[:, None]
    assert all(np.isfinite(v).all() for v in pred.values())
    return idx, pos, keep, period[use], pred


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    args = fields(d, h, t)
    r, e, a, b, role, event, _ = args
    records = []
    for split in ("maps", "teams", "extra"):
        idx, pos, keep, period, pred = forecast(d, n, t, *args, split)
        np.savez_compressed(
            OUT / f"gapracetime-{split}-local.npz", r=idx, e=pos, a=a[keep], b=b[keep], case=role[keep], **pred
        )
        truth = np.eye(5)[t["reply"][idx]]
        shot = t["second_killer"][idx]
        gt = np.eye(11)[np.where(period == 2, 1 + shot, 0)]
        time = np.eye(4)[period]
        target = event[keep, None] * time[pos, :3]
        diff = setup(d, idx)
        loss = {}
        for k, v in pred.items():
            p = aggregate(idx, pos, role[keep], v.sum(1), 4)
            late = aggregate(idx, pos, a[keep], v[:, 2], 10)
            times = np.column_stack([np.bincount(pos, w, minlength=len(idx)) for w in v.T] + [p[:, 0]])
            np.testing.assert_allclose(times.sum(1), 1)
            np.testing.assert_allclose(times[:, 2], 1 - late[:, 0])
            pair = np.bincount(pos, ((v - target) ** 2).sum(1), minlength=len(idx))
            loss[k] = dict(
                role=((p - truth) ** 2).sum(1),
                pair=pair + (p[:, 0] - truth[:, 0]) ** 2,
                time=((times - time) ** 2).sum(1),
                shooter=((late - gt) ** 2).sum(1),
                late=(late[:, 0] - gt[:, 0]) ** 2,
            )
        with np.load(OUT / f"gaplatecam-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            for key in ("forward", "shrink"):
                v = z[key]
                loss[key] = dict(
                    shooter=((np.c_[1 - v.sum(1), v] - gt) ** 2).sum(1), late=(1 - v.sum(1) - gt[:, 0]) ** 2
                )
        for k, l in loss.items():
            for metric, v in l.items():
                row = dict(split=split, model=k, target=metric, n=len(idx), brier=v.mean())
                for ref in ("clock", "cues", "shrink", "role", "walls", "peer", "reverse"):
                    if metric in loss[ref]:
                        row.update({ref + "_" + j: q for j, q in diff(loss[ref][metric] - v).items()})
                records.append(row)
        print(split, {k: round(v["shooter"].mean(), 6) for k, v in loss.items()}, flush=True)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "gapracetime.csv", index=False)
    print(table.query("split=='maps' and target=='shooter'").iloc[:, :17].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
