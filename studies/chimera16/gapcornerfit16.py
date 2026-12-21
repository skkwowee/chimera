"""One shared race between all directed fights and no qualifying second kill.

Predict from the end of the opening kill tick. Each label is the entire
directed pair or none. A single scorer is shared across positions and
teams. The no-kill logit is fixed at zero. Marginalize into shooter, role,
side and round predictions without using any held outcome. All development.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapdouble16 import setup
from gapfreshcam16 import inputs
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler


def fields(d, h, t):
    r, e, a, b, role, target, old = inputs(h, t)
    with np.load(OUT / "gapcorner-local.npz") as z:
        for k, w in zip(("r", "e", "a", "b"), (r, e, a, b), strict=True):
            np.testing.assert_array_equal(z[k], w)
        rev, lanes = z["rev"], z["lanes"]
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        x = z["x"][:, -1]
        fire = z["fire"]
    with np.load(OUT / "gapliveview-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        wall = z["wall"][e, -1, a, b]
        seen = z["possible"][e, -1, a, b]
        smoke = z["smoke"][e, -1, a, b]
        blind = z["flash"][e, -1, a] > 0
        foot = z["step"].any(1)[e, b, a]
    theta = degrees(x)[e, a, b]
    aim = np.exp(-theta / 15)
    live = x[..., 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64
    state = np.c_[np.log(count.prod(1).clip(min=1)), count.min(1), clock, x[..., 13].max(1)]
    assert not (lanes.any((1, 2, 3)) & (wall | wall[rev])).any()
    # One row per possible killer and victim, with role, kinematics,
    # weapon readiness, directed hits, current aiming and health.
    base = np.c_[state[e], old["fresh"]]

    def both(x):
        return np.c_[x, x[rev]]

    geometry = both(np.c_[wall, wall * aim])
    present = np.c_[base, geometry]

    def opening(q):
        may = q.any((1, 2))
        return np.c_[may, q[:, 0].any(1), q[:, :, 0].any(1), q[:, :, 1].any(1), may * aim, may * aim[rev]]

    forward, backward, other = [opening(lanes[:, s]) for s in range(3)]
    side = opening(lanes[:, 3:].any(1))
    cues = both(np.c_[seen, smoke, blind, foot, fire[e, -2:, a].sum(1), fire[e, :, a].sum(1), seen * aim])
    models = dict(
        motion=base,
        walls=present,
        project=np.c_[present, forward],
        reverse=np.c_[present, backward],
        peer=np.c_[present, other],
        strafe=np.c_[present, side],
        corners=np.c_[present, side, forward],
        cues=np.c_[present, side, forward, cues],
    )
    assert all(np.isfinite(a).all() for a in models.values())
    return r, e, a, b, role, target, models


def race(x, y, events, tr, te):
    """Normalize the competing logits and no-event alternative per clock."""
    sc = StandardScaler()
    z = np.ascontiguousarray(sc.fit_transform(x[tr]), dtype=float)
    g = events[tr]
    label = y[tr]
    assert (np.bincount(g, label) <= 1).all()

    # The intercept starts at a rare-pair prior. Minimize joint NLL over
    # windows. L2 cost is on standardized features, excluding intercept.
    def probs(raw, group):
        peak = np.zeros(group.max() + 1)
        np.maximum.at(peak, group, raw)
        v = np.exp(raw - peak[group])
        den = np.exp(-peak) + np.bincount(group, v)
        return v / den[group], (peak + np.log(den)).sum()

    def objective(w):
        beta = w[:-1]
        raw = z @ beta + w[-1]
        p, logz = probs(raw, g)
        cost = logz - raw[label].sum() + 12.5 * (beta @ beta)
        v = p - label
        return cost, np.r_[v @ z + 25 * beta, v.sum()]

    opt = minimize(
        objective, np.r_[np.zeros(z.shape[1]), -4.0], method="L-BFGS-B", jac=True, options=dict(maxiter=300, ftol=1e-8)
    )
    assert opt.success, opt.message
    z = sc.transform(x[te])
    return probs(z @ opt.x[:-1] + opt.x[-1], events[te])[0]


def train(d, n, r, e, target, models, split):
    use = (r >= n) == (split == "extra")
    pred = {k: np.full(len(e), np.nan) for k in models}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train = np.isin(r, tr)[e]
        test = np.isin(r, te)[e]
        if not test.any():
            continue
        for key, x in models.items():
            assert np.isnan(pred[key][test]).all()
            pred[key][test] = race(x, target, e, train, test)
    assert all(np.array_equal(np.isfinite(x), use[e]) for x in pred.values())
    return use, {k: x[use[e]] for k, x in pred.items()}


def aggregate(rows, e, ix, p, width):
    val = np.zeros((len(rows), width + 1))
    np.add.at(val, (e, ix + 1), p)
    val[:, 0] = 1 - val.sum(1)
    assert val.min() > -1e-9 and np.isfinite(val).all()
    return val


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, e, a, b, role, target, models = fields(d, h, t)
    print("fields", len(e), len(r), flush=True)
    records = []
    for split in ("maps", "teams", "extra"):
        use, pred = train(d, n, r, e, target, models, split)
        idx = r[use]
        sel = use[e]
        pos = use.cumsum()[e[sel]] - 1
        actor, victim, case = a[sel], b[sel], role[sel]
        np.savez_compressed(OUT / f"gapcornerfit-{split}-local.npz", r=idx, e=pos, a=actor, b=victim, case=case, **pred)
        with np.load(OUT / f"gapfresh-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            prior = z["walls"]
        with np.load(OUT / f"gapfreshcam-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            cam = z["fresh"]
        with np.load(OUT / f"gapfreshvalue-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            values = z["role_values"]
            direct = z["role_direct"]
        y = d.win.to_numpy()[idx]

        def score(q, idx=idx, values=values, y=y):
            truth = np.eye(5)[t["reply"][idx]]
            side = np.column_stack([q[:, 0], q[:, 1:3].sum(1), q[:, 3:].sum(1)])
            actual = np.column_stack([truth[:, 0], truth[:, 1:3].sum(1), truth[:, 3:].sum(1)])
            return dict(
                role=((q - truth) ** 2).sum(1),
                side=((side - actual) ** 2).sum(1),
                any=(q[:, 0] - truth[:, 0]) ** 2,
                round=((values * q).sum(1) - y) ** 2,
            )

        def shooter(p, idx=idx):
            return ((p - np.eye(11)[t["second_killer"][idx] + 1]) ** 2).sum(1)

        results = dict(
            previous=dict(**score(prior), shooter=shooter(np.c_[1 - cam.sum(1), cam])),
            direct=dict(round=(direct - y) ** 2),
        )
        for key, p in pred.items():
            mass = aggregate(idx, pos, case, p, 4)
            shot = aggregate(idx, pos, actor, p, 10)
            np.testing.assert_allclose(mass[:, 0], shot[:, 0])
            v = score(mass)
            v["shooter"] = shooter(shot)
            v["pair"] = (
                np.bincount(pos, (p - target[sel]) ** 2, minlength=len(idx))
                + (mass[:, 0] - (t["reply"][idx] == 0)) ** 2
            )
            results[key] = v
        diff = setup(d, idx)
        for model, series in results.items():
            for metric, v in series.items():
                row = dict(split=split, metric=metric, model=model, n=len(idx), brier=v.mean())
                for ref in ("previous", "motion", "walls", "strafe", "corners", "direct"):
                    if metric in results[ref]:
                        row.update({ref + "_" + k: w for k, w in diff(results[ref][metric] - v).items()})
                records.append(row)
        print(split, {k: round(v["role"].mean(), 6) for k, v in results.items() if "role" in v}, flush=True)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "gapcornerfit.csv", index=False)
    print(table.query("model=='corners' and metric in ['role','round','shooter']").iloc[:, :9].to_string(index=False))


if __name__ == "__main__":
    main()
