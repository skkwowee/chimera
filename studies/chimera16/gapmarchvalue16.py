"""Joint second casualty (2s) and plant (20s) scenarios at the kill tick.

Only the outer training fold supplies outcomes for fitting. For each
possible casualty or none, recompute site pressure excluding that
player, freeze everyone else at the current position, and estimate
plant chances and win values. Average over all held casualty scores.
The intervals can overlap. A plant may precede a death within 2s, so
these are joint labels and do not assume a causal chain. Development.
"""

import numpy as np
import pandas as pd
from gapcornercheck16 import distribute
from gapcornerfit16 import aggregate
from gapcornerval16 import scenarios
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapmarch16 import design, labels
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def states(r, forms, live):
    with np.load(OUT / "gapradar-local.npz") as table:
        all_r = table["r"]
        ix = np.searchsorted(all_r, r)
        np.testing.assert_array_equal(all_r[ix], r)
        np.testing.assert_array_equal(table["live"][ix], live)
        dist = table["dist"][ix, :, -1, :, 0]
    with np.load(OUT / "gapcarrier-local.npz") as z:
        np.testing.assert_array_equal(z["r"], all_r)
        c = z["carrier"][ix, -1]
    roster = scenarios(all_r)[0][ix]
    present = live[:, None, :] & (np.arange(11)[None, :, None] != np.arange(1, 11)[None, None, :])

    def repeat(z):
        return np.broadcast_to(z[:, None], (len(r), 11, z.shape[1]))

    base = np.concatenate([repeat(forms["roster"][:, :3]), roster], axis=2)
    current = repeat(forms["status"][:, base.shape[2] :])
    keep = c[:, None, :] & present
    known = keep.any(2)
    ids = current.copy()
    ids[:, :, 1] = np.maximum(ids[:, :, 1], ids[:, :, 0] - known)
    ids[:, :, [0, 2, 3]] *= known[..., None]
    close = np.exp(-dist / 850)[:, None] * present[:, :, None]
    a, b = close[:, :, :, :5], close[:, :, :, 5:]
    near, guard = a.sum(3), b.sum(3)
    front, counter = a.max(3), b.max(3)
    hold = (keep[:, :, None, :] * close).sum(3)
    shortest = (dist * c[:, None, :]).sum(2).min(1)
    team = np.stack(
        [
            front.max(2),
            near.max(2),
            near.min(2),
            guard.max(2),
            guard.min(2),
            (near - guard).max(2),
            (front - counter).max(2),
        ],
        axis=2,
    )
    link = np.stack(
        [
            shortest[:, None] * known,
            hold.max(2),
            hold.min(2),
            (hold * near).sum(2),
            (hold * guard).sum(2),
            (hold * counter).sum(2),
        ],
        axis=2,
    )
    route = np.concatenate([base, ids, team, link], axis=2)
    start = base.shape[2]
    freeze = np.concatenate([base, repeat(forms["route"][:, start:])], axis=2)
    pressure = np.concatenate([base, team], axis=2)
    # Three reach signals with low dimensionality.
    simple = np.concatenate([base, team[:, :, [0, 1, 5]]], axis=2)
    np.testing.assert_allclose(route[:, 0], forms["route"], atol=1e-5)
    np.testing.assert_allclose(base[:, 0], forms["roster"])
    return dict(base=base, simple=simple, pressure=pressure, freeze=freeze, route=route)


def fit(x, pl, y, q, tr, te):
    actual = x[np.flatnonzero(tr), q[tr]]
    varying = np.ptp(actual, axis=0) > 0
    sc = StandardScaler().fit(actual[:, varying])
    X = sc.transform(actual[:, varying])
    Z = sc.transform(x[te][:, :, varying].reshape(-1, varying.sum()))

    def model(u, target, v):
        f = LogisticRegression(C=0.03, max_iter=500).fit(u, target[tr])
        assert f.n_iter_.max() < 500
        return f.predict_proba(v)[:, 1].reshape(-1, 11)

    p = model(X, pl, Z)
    direct = model(X, y, Z)
    u = np.c_[X, 3 * pl[tr]]
    branch = model(u, y, np.vstack([np.c_[Z, np.zeros(len(Z))], np.c_[Z, np.full(len(Z), 3)]]))
    no, yes = np.split(branch, 2)
    return np.stack([p, direct, no, yes], axis=2)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, bank, info = design(d, t)
    delay, y = labels(d, r, t)
    pl = delay <= 20
    live = info["live"]
    forms = states(r, bank, live)
    q = t["second_victim"][r] + 1
    assert np.c_[np.ones(len(r), bool), live][np.arange(len(r)), q].all()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        predictions = {k: np.full((len(r), 11, 4), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for key, x in forms.items():
                assert np.isnan(predictions[key][b]).all()
                predictions[key][b] = fit(x, pl, y, q, a, b)
        assert all(np.array_equal(np.isfinite(v).all((1, 2)), use) for v in predictions.values())
        with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
            pos = np.searchsorted(z["r"], idx)
            np.testing.assert_array_equal(z["r"][pos], idx)
            cases = {key: aggregate(z["r"], z["e"], z["b"], z[key], 10)[pos] for key in ("motion", "walls", "cues")}
        controls = distribute(cases["cues"], live[use])
        cases.update(neutral=controls["neutral"], same=controls["same_side"])
        with np.load(OUT / f"gapmarch-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], idx)
            old = {key: z[key] for key in ["roster", "route", "team"]}
        saved = {}
        diff = setup(d, idx)
        for metric in ("plant", "win"):
            target = (pl if metric == "plant" else y)[use]
            pred = {key: v[:, int(metric == "win")] for key, v in old.items()}
            if metric == "win":
                with np.load(OUT / f"gapobjectaudit-{split}-local.npz") as z:
                    np.testing.assert_array_equal(z["r"][pos], idx)
                    pred.update(
                        direct=z["roster_direct"][pos], previous=z["phase"][pos], victim=z["roster_actual"][pos]
                    )
            for key, v in predictions.items():
                p, direct, no, yes = v[use].transpose(2, 0, 1)
                val = p if metric == "plant" else direct
                pred[key + "_next"] = (val * cases["cues"]).sum(1)
                if metric == "win":
                    avg = no * (1 - p) + yes * p
                    pred[key + "_joint"] = (avg * cases["cues"]).sum(1)
                if key == "route":
                    for label, mass in cases.items():
                        pred["control_" + label] = (val * mass).sum(1)
                    saved["scenarios"] = v[use]
            loss = {k: (v - target) ** 2 for k, v in pred.items()}
            for key, p in pred.items():
                saved[metric + "_" + key] = p
                row = dict(
                    split=split,
                    metric=metric,
                    model=key,
                    n=len(idx),
                    brier=loss[key].mean(),
                    mean=p.mean(),
                    rate=target.mean(),
                )
                for ref in ("roster", "route", "direct", "previous", "victim", "base_next", "route_next"):
                    if ref in pred:
                        row.update({ref + "_" + k: b for k, b in diff(loss[ref] - loss[key]).items()})
                rows.append(row)
        np.savez_compressed(OUT / f"gapmarchvalue-{split}-local.npz", r=idx, **saved)
        print(split, len(idx), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapmarchvalue.csv", index=False)
    print(out.query("split=='maps' and metric=='win'").iloc[:, :15].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
