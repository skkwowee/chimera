"""Value every possible second victim, then weight by held race forecasts.

Clock is the end of the opening death tick. Build 11 scenarios from the
same roster by removing each player in turn or no one. Do not update
any other state. Train on the scenario actually reached in each training
window. Held estimates use only predicted victim probabilities, including
no reply. Within-side redistribution and earlier pose scores are controls.
Compare to direct models using identical state. Development replays only.
"""

import numpy as np
import pandas as pd
from gapcornerfit16 import aggregate
from gapdouble16 import setup
from gapfreshwin16 import design
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def scenarios(r):
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        x = z["x"][:, -1]
    alive = x[..., 5] > 0
    left = alive[:, None, :] & (np.arange(11)[None, :, None] != np.arange(1, 11)[None, None, :])
    count = left.reshape(len(r), 11, 2, 5).sum(3)
    a, b = count.transpose(2, 0, 1)
    delta = a - b
    phase = x[..., 13].max(1)[:, None]

    def balance(v):
        z = left * v[:, None, :]
        return z[:, :, :5].sum(2) - z[:, :, 5:].sum(2)

    stat = np.stack([balance(x[:, :, j]) for j in (5, 6, 7)], axis=-1)
    nums = np.stack([a, b, a == 1, b == 1, a == 0, b == 0, delta * phase], axis=-1)
    ratio = np.stack([delta / (a + b).clip(min=1), (a == 0) * phase, (b == 0) * phase], axis=-1)
    features = np.concatenate([nums, ratio, stat], axis=2)
    assert (count.sum(2) == alive.sum(1)[:, None] - np.c_[np.zeros(len(r)), alive]).all()
    return features, alive


def values(x, y, q, tr, te):
    xt = x[np.flatnonzero(tr), q[tr]]
    sc = StandardScaler().fit(xt)
    fit = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(xt), y[tr])
    assert fit.n_iter_.max() < 500
    return fit.predict_proba(sc.transform(x[te].reshape(-1, x.shape[2])))[:, 1].reshape(-1, x.shape[1])


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, bank, _, _ = design(d, h)
    y = d.win.to_numpy()[r]
    current = bank["fresh"]
    events, alive = scenarios(r)
    q = t["second_victim"][r] + 1
    assert np.c_[np.ones(len(r), bool), alive][np.arange(len(q)), q].all()
    pre = np.broadcast_to(current[:, None, :], (len(r), 11, current.shape[1]))
    state = np.concatenate([pre, events], axis=2)
    identity = (np.arange(11) > 0).astype(int)
    teams = identity + ((np.arange(11) > 5).astype(int))
    # Match complexity for same-side victim placeholders, preserving count.
    averaged = state.copy()
    for k in (1, 2):
        ix = teams == k
        w = alive[:, ix[1:]]
        averaged[:, ix] = ((state[:, ix] * w[..., None]).sum(1) / w.sum(1, keepdims=True).clip(min=1))[:, None]
    forms = dict(current=pre[:, :1], direct=state[:, :1], uniform=averaged, roster=state)
    out = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        estimates = {k: np.full(v.shape[:2], np.nan) for k, v in forms.items()}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for k, x in forms.items():
                assert np.isnan(estimates[k][b]).all()
                estimates[k][b] = values(x, y, q if x.shape[1] > 1 else np.zeros_like(q), a, b)
        assert all(np.array_equal(np.isfinite(v).all(1), use) for v in estimates.values())
        with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            e, b = z["e"], z["b"]
            p = {k: aggregate(idx, e, b, z[k], 10) for k in ("cues", "motion", "walls", "project", "corners")}
            role = aggregate(idx, e, z["case"], z["cues"], 4)
        with np.load(OUT / f"gapfreshvalue-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            pred = dict(
                current=estimates["current"][use, 0],
                direct=estimates["direct"][use, 0],
                previous=z["role_walls"],
                role=(z["role_values"] * role).sum(1),
            )
            np.testing.assert_allclose(pred["current"], z["role_direct"], atol=1e-6)
        assert all(abs(v[:, 1:][~alive[use]]).max() < 1e-10 for v in p.values())
        equal = p["cues"].copy()
        for k in (1, 2):
            ix = teams == k
            w = alive[use][:, ix[1:]]
            equal[:, ix] = p["cues"][:, ix].sum(1, keepdims=True) * w / w.sum(1, keepdims=True).clip(min=1)
        np.testing.assert_allclose(equal.sum(1), 1)
        p["same_side"] = equal
        pred["uniform"] = (p["cues"] * estimates["uniform"][use]).sum(1)
        for key, prob in p.items():
            pred[key] = (prob * estimates["roster"][use]).sum(1)
        np.savez_compressed(OUT / f"gapcornerval-{split}-local.npz", r=idx, values=estimates["roster"][use], **pred)
        diff = setup(d, idx)
        err = {k: (v - y[use]) ** 2 for k, v in pred.items()}
        for key, v in pred.items():
            row = dict(split=split, model=key, n=len(idx), brier=err[key].mean(), mean=v.mean(), rate=y[use].mean())
            for ref in ["current", "direct", "role", "uniform", "same_side", "walls"]:
                row.update({ref + "_" + k: b for k, b in diff(err[ref] - err[key]).items()})
            out.append(row)
    table = pd.DataFrame(out)
    table.to_csv(OUT / "gapcornerval.csv", index=False)
    print(table.query("model in ['cues','role','same_side','direct']").iloc[:, :14].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
