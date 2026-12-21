"""Development forecasts at the observed opening death tick.

Predict the strict gapreplychain16 reply category and timing. Each bin is
a competing-risk multinomial with class zero meaning no qualifying event
in that bin. Earlier valid replies remove only training rows. Every test
opening receives all three hazards. Its event mass is the product of
predicted survival through previous bins and its current role probabilities.
Round ends and ambiguous second deaths preclude a strict reply. They remain
in the no-event class throughout. No actual later time enters inference.

Direct gapfresh probabilities have no time model. For timing comparisons
only, split each role's mass using its empirical timing in the training fold.
The anchored approach instead splits direct wall probabilities using the
partial hazard model's predicted timing given role. Both leave original
direct five-way probabilities unchanged. Multiclass learns a direct
13-class control with the same features, examples and regularization.
Apply identical anchoring to direct 13-way scores as a matched control.
Time-only multinomial and binary late-event controls use walls inputs.
Intervals use paired development series draws with fixed forecasts.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapfresh16 import fresh
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BINS = ((1, 31), (32, 63), (64, 128))


def fit(x, y, z, allowed):
    model = LogisticRegression(C=0.03, max_iter=500)
    model.fit(x, y)
    np.testing.assert_array_equal(model.classes_, np.arange(allowed.shape[1]))
    assert model.n_iter_.max() < 500
    q = model.predict_proba(z) * allowed
    return q / q.sum(1, keepdims=True)


def hazards(x, z, role, period, allowed, mode):
    # Only the training cohort supplies role and period.
    if mode == "separate":
        parts = []
        for b in range(len(BINS)):
            train = period >= b
            scaler = StandardScaler().fit(x[train])
            label = np.where(period[train] == b, role[train], 0)
            parts.append(fit(scaler.transform(x[train]), label, scaler.transform(z), allowed))
        return np.stack(parts, 1)
    # Allow each of the four outcomes its own time intercept. In partial,
    # shrink bin-specific deviations in the 12 proximity/aim and 12 wall
    # features relative to the common effect shared across the three bins.
    assert mode in ("shared", "partial")
    scaler = StandardScaler().fit(x)
    ti, b = np.where(period[:, None] >= np.arange(len(BINS)))
    te, u = np.indices((len(z), len(BINS))).reshape(2, -1)

    def expand(values, idx, time):
        design = scaler.transform(values)[idx].astype(float)
        one = np.eye(len(BINS))[time]
        columns = [design, one * 4]
        if mode == "partial":
            columns.append((design[:, None, -24:] * one[:, :, None] * 0.5).reshape(len(idx), -1))
        return np.column_stack(columns)

    y = np.where(period[ti] == b, role[ti], 0)
    pred = fit(expand(x, ti, b), y, expand(z, te, u), allowed[te])
    return pred.reshape(len(z), len(BINS), 5)


def integrate(q):
    alive = np.cumprod(np.c_[np.ones(len(q)), q[:, :, 0]], 1)
    mass = q[:, :, 1:] * alive[:, :-1, None]
    np.testing.assert_allclose(mass.sum((1, 2)) + alive[:, -1], 1)
    return mass


def predict(d, n, r, forms, allowed, role, period, split):
    test = (r >= n) == (split == "extra")
    with np.load(OUT / f"gapfresh-{split}-local.npz") as z:
        np.testing.assert_array_equal(r[test], z["r"])
        direct = {k: z[k] for k in ("walls", "history")}
    modes = {
        "old": ("history", "separate"),
        "separate": ("walls", "separate"),
        "shared": ("walls", "shared"),
        "partial": ("walls", "partial"),
    }
    assert forms["walls"].shape[1] == forms["status"].shape[1] + 24
    mass = {k: np.full((len(r), len(BINS), 4), np.nan) for k in [*direct, *modes, "multiclass"]}
    time_only = np.full((len(r), 4), np.nan)
    binary = np.full(len(r), np.nan)
    fractions = np.full_like(mass["walls"], np.nan)
    groups = transfer(d, n) if split == "extra" else folds(d, split == "maps")
    for _, name, tr, te in groups:
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train = allowed[:, 1] & np.isin(r, tr)
        check = np.isin(r, te)
        if not check.any():
            continue
        assert np.isnan(fractions[check]).all()
        # Role-conditional time fractions use only strict training events.
        counts = np.zeros((len(BINS), 4))
        valid = train & (role > 0)
        np.add.at(counts, (period[valid], role[valid] - 1), 1)
        assert (counts > 0).all()
        fractions[check] = counts / counts.sum(0)
        # Direct 13 classes. Exclude impossible roles and renormalize as in gapfresh.
        scaler = StandardScaler().fit(forms["walls"][train])
        x = scaler.transform(forms["walls"][train])
        z = scaler.transform(forms["walls"][check])
        labels = np.where(role[train] > 0, role[train] + 4 * period[train], 0)
        allow = np.c_[allowed[check, 0], np.tile(allowed[check, 1:], (1, len(BINS)))]
        mass["multiclass"][check] = fit(x, labels, z, allow)[:, 1:].reshape(-1, 3, 4)
        # Baseline trained only on time classes (none, 1..31, 32..63 and 64..128).
        lab_time = np.where(role[train] > 0, period[train] + 1, 0)
        allow_time = np.c_[allowed[check, 0], np.tile(allowed[check, 1:2], (1, len(BINS)))]
        time_only[check] = fit(x, lab_time, z, allow_time)
        binary[check] = fit(x, lab_time == 3, z, allow_time[:, :2])[:, 1]
        for key, (feature, method) in modes.items():
            x = forms[feature]
            q = hazards(x[train], x[check], role[train], period[train], allowed[check], method)
            mass[key][check] = integrate(q)
    assert np.array_equal(np.isfinite(fractions).all((1, 2)), test)
    for key, value in direct.items():
        mass[key][test] = value[:, None, 1:] * fractions[test]
    for name, source in [("anchored", "partial"), ("anchor13", "multiclass")]:
        partial = mass[source][test]
        total = partial.sum(1, keepdims=True)
        split_time = np.divide(partial, total, out=np.zeros_like(partial), where=total > 0)
        mass[name] = np.full_like(mass[source], np.nan)
        mass[name][test] = split_time * direct["walls"][:, None, 1:]
        direct[name] = direct["walls"]
    result = {}
    for key, arr in mass.items():
        assert np.array_equal(np.isfinite(arr).all((1, 2)), test)
        timed = arr[test]
        p = np.c_[1 - timed.sum((1, 2)), timed.sum(1)]
        if key in direct:
            np.testing.assert_allclose(p, direct[key], atol=1e-12)
            p = direct[key]
        assert (p >= -1e-12).all() and not p[~allowed[test]].any()
        result[key] = p
        result[key + "_time"] = timed
    return test, result, time_only[test], binary[test]


def calibration(p, y):
    # Fixed 0.05-wide bins. ECE is descriptive on held forecasts.
    bins = np.minimum((p * 20).astype(int), 19)
    return dict(
        rate=y.mean(),
        forecast=p.mean(),
        ece=np.abs(np.bincount(bins, p - y)).sum() / len(p),
        top_n=(p >= 0.2).sum(),
        top_events=y[p >= 0.2].sum(),
        top_predicted=p[p >= 0.2].sum(),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["killer"] >= 0)
    role = t["reply"][r]
    lag = t["second_tick"][r] - t["first_tick"][r]
    period = np.select([(lag >= lo) & (lag <= hi) for lo, hi in BINS], np.arange(len(BINS)), default=len(BINS))
    np.testing.assert_array_equal(period < len(BINS), role > 0)
    forms, allowed = fresh(d, h, t, r)
    assert allowed[np.arange(len(r)), role].all()
    records = []
    for split in ("teams", "maps", "extra"):
        test, result, time_only, binary = predict(d, n, r, forms, allowed, role, period, split)
        ix = r[test]
        np.savez_compressed(
            OUT / f"gapfreshhazard-{split}-local.npz", r=ix, clock_only=time_only, binary=binary, **result
        )
        diff = setup(d, ix)
        truth = np.eye(5)[role[test]]
        timed = truth[:, None, 1:] * (period[test, None, None] == np.arange(3)[None, :, None])
        scores = {}
        for key, q in result.items():
            if key.endswith("_time"):
                continue
            z = result[key + "_time"]
            scores[key] = dict(
                joint=((q - truth) ** 2).sum(1),
                timed=((z - timed) ** 2).sum((1, 2)) + (q[:, 0] - truth[:, 0]) ** 2,
                any_reply=1 - q[:, 0],
                early=z[:, 0].sum(1),
                middle=z[:, 1].sum(1),
                late=z[:, 2].sum(1),
                delayed=z[:, 1:].sum((1, 2)),
            )
        scores["binary"] = dict(late=binary)
        scores["clock_only"] = dict(
            any_reply=1 - time_only[:, 0],
            early=time_only[:, 1],
            middle=time_only[:, 2],
            late=time_only[:, 3],
            delayed=time_only[:, 2:].sum(1),
        )
        outcomes = dict(
            any_reply=role[test] > 0,
            early=period[test] == 0,
            middle=period[test] == 1,
            late=period[test] == 2,
            delayed=np.isin(period[test], [1, 2]),
        )
        for key, model in scores.items():
            for target, value in model.items():
                for ref in ["walls", "history", "shared", "multiclass", "clock_only", "anchor13", "binary"]:
                    if target not in scores[ref]:
                        continue
                    if ref == key and key != "walls":
                        continue
                    base = scores[ref][target]
                    if target in outcomes:
                        y = outcomes[target].astype(float)
                        loss = (value - y) ** 2
                        baseline = (base - y) ** 2
                        measures = calibration(value, y)
                    else:
                        loss, baseline = value, base
                        measures = {}
                    records.append(
                        dict(
                            split=split,
                            model=key,
                            ref=ref,
                            target=target,
                            n=len(ix),
                            brier=loss.mean(),
                            **diff(baseline - loss),
                            **measures,
                        )
                    )
        print(split, len(ix), np.bincount(period[test]), flush=True)
    out = pd.DataFrame(records)
    out.to_csv(OUT / "gapfreshhazard.csv", index=False)
    print(
        out.query("ref in ['anchor13','binary'] and target in ['timed','late'] and model=='anchored'")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
