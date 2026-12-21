"""Can a smoke crossing improve three-second spectator lane predictions?

Use the projected pair subset of gaplanes16 for training. Report all such
pairs and quiet projected pairs separately. All eight current static rays
are blocked in this population. Smoke is only the current eye-to-torso
segment intersecting a cached smoke proxy in either direction. It can
cross a solid wall too. It is not a measurement of actual visibility,
future density, or what any player knows. Flash is estimated from history.

Compare the existing all-pair model against projection-specific refits.
Only the latter share the same training sample and controls. Bootstrap
paired differences by development series. Calls always select the highest
score at the first threshold crossing per round, using quiet lanes only.
Suppression reruns that selection, allowing another pair or a later call.
"""

import numpy as np
import pandas as pd
from gaplanes16 import calls, inputs
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(d, h):
    rows, models, masks = inputs(d, h)
    keep = masks["forward"]
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    np.testing.assert_array_equal(r, rows)
    r, i, j = r[keep], i[keep], j[keep] + 5
    x = models["forward"][keep]
    quiet = masks["quiet_forward"][keep]
    assert not x[:, 13:16].any()
    assert np.array_equal(quiet, ~x[:, 18:20].any(1))
    with np.load(OUT / "pastview-local.npz") as archive:
        flash = archive["flash"][:, -1]
        now = archive["smoke"][:, -1]
    with np.load(OUT / "smokeage-local.npz") as archive:
        c, t = archive["count"], archive["age"]
        count = np.c_[c[r, i, j], c[r, j, i]]
        age = np.c_[t[r, i, j], t[r, j, i]] / 64
    np.testing.assert_array_equal(count > 0, np.c_[now[r, i, j], now[r, j, i]])
    smoke = count.any(1)
    np.testing.assert_array_equal(smoke, x[:, 16])
    # Avoid assigning the recorded age of one center to several smokes.
    multiple = (count > 1).any(1)
    middle = ((count == 1) & (age >= 1) & (age < 18)).any(1) & ~multiple
    both = (count > 0).all(1)
    impaired = np.maximum(flash[r, i], flash[r, j])
    shots = np.load(OUT / "fireclock-local.npz")["counts"].sum(1)
    fire = shots[r, i] + shots[r, j]
    controls = np.c_[np.delete(x, 16, axis=1), impaired > 0, impaired, np.log1p(fire)]
    fields = dict(
        same_features=x,
        without=controls,
        current=np.c_[controls, smoke],
        age=np.c_[controls, smoke, middle, both, multiple],
    )
    # Distance in game units and closing component over the last half-second.
    context = dict(distance=x[:, 3] * 1000, closing=x[:, 11] * 125, recent_fire=fire > 0, flash=impaired > 0)
    masks = dict(
        projected=np.ones(len(r), bool),
        quiet=quiet,
        no_smoke=quiet & ~smoke,
        smoke=quiet & smoke,
        middle=quiet & middle,
        other_smoke=quiet & smoke & ~middle,
        no_smoke_no_flash_fire=quiet & ~smoke & (impaired <= 0) & (fire == 0),
        smoke_no_flash_fire=quiet & smoke & (impaired <= 0) & (fire == 0),
    )
    return r, i, j, keep, fields, context, masks


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, keep, fields, context, masks = design(d, h)
    test = r < n
    assert test.sum() == 3236 and (test & masks["quiet"]).sum() == 2534
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    time = d.seconds.to_numpy()[r]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    times = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    tick = np.where(times > 0, times, 999).min(1)
    y = tick <= 192
    series = pd.factorize(d.series.iloc[r])[0]
    groups = np.unique(series[test]).size
    assert series[test].max() == groups - 1
    boot = np.random.default_rng(16).multinomial(groups, np.ones(groups) / groups, size=5000)
    output = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in ["original", *fields]}
        adjusted = np.full(len(r), np.nan)
        with np.load(OUT / f"gaplanes-{split}-local.npz") as archive:
            select = keep[: len(archive["r"])]
            for k, z in dict(r=r, i=i, j=j, quiet_forward=masks["quiet"]).items():
                np.testing.assert_array_equal(archive[k][select], z[test])
            pred["original"][test] = archive["forward"][select]
        for _, name, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            for key, x in fields.items():
                sc = StandardScaler()
                model = LogisticRegression(C=0.1, max_iter=200, tol=1e-5)
                model.fit(sc.fit_transform(x[train]), y[train])
                assert model.n_iter_.max() < 200 and np.isnan(pred[key][check]).all()
                pred[key][check] = model.predict_proba(sc.transform(x[check]))[:, 1]
                if key == "current":
                    # Standardize the model association at the same observed
                    # covariates. This toggle is descriptive, not a causal effect.
                    z = x[check].copy()
                    z[:, -1] = 1
                    with_smoke = model.predict_proba(sc.transform(z))[:, 1]
                    z[:, -1] = 0
                    adjusted[check] = with_smoke - model.predict_proba(sc.transform(z))[:, 1]
        assert all(np.array_equal(np.isfinite(p), test) for p in [*pred.values(), adjusted])

        def summary(idx, p):
            assert len(idx) and test[idx].all()
            return dict(
                n=len(idx),
                hits=y[idx].sum(),
                misses=(~y[idx]).sum(),
                timely=((tick[idx] >= 64) & y[idx]).sum(),
                rate=y[idx].mean(),
                forecast=p[idx].mean(),
                smoke=masks["smoke"][idx].sum() if masks["quiet"][idx].all() else None,
                **{k: z[idx].mean() for k, z in context.items()},
            )

        for scope, mask in masks.items():
            idx = np.flatnonzero(test & mask)
            g = series[idx]
            mass = boot @ np.bincount(g, minlength=groups)
            for key, p in pred.items():
                ref = {"current": "without", "age": "current"}.get(key, "original")
                loss = (p[idx] - y[idx]) ** 2
                diff = (pred[ref][idx] - y[idx]) ** 2 - loss
                by = np.bincount(g, diff, minlength=groups)
                low, high = np.quantile((boot @ by) / mass, [0.025, 0.975])
                old_diff = (pred["original"][idx] - y[idx]) ** 2 - loss
                old_by = np.bincount(g, old_diff, minlength=groups)
                old_low, old_high = np.quantile((boot @ old_by) / mass, [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        kind="pairs",
                        scope=scope,
                        model=key,
                        ref=ref,
                        **summary(idx, p),
                        brier=loss.mean(),
                        gain=diff.mean(),
                        low=low,
                        high=high,
                        improved=(by > 0).sum(),
                        original_gain=old_diff.mean(),
                        original_low=old_low,
                        original_high=old_high,
                        adjusted_difference=adjusted[idx].mean() if key == "current" else None,
                    )
                )
        eligible = test & masks["quiet"]
        for level in (0.3, 0.5, 0.7):
            base = calls(rd, time, pred["original"], eligible, level)
            if split == "maps" and level == 0.5:
                assert len(base) == 332 and y[base].sum() == 216
            for key in (*pred, "skip_smoke", "skip_middle"):
                score = pred.get(key, pred["original"])
                use = eligible & ~masks[key[5:]] if key.startswith("skip_") else eligible
                pick = calls(rd, time, score, use, level)
                if not len(pick):
                    continue
                assert len(np.unique(rd[pick])) == len(pick)
                added = np.setdiff1d(pick, base)
                removed = np.setdiff1d(base, pick)
                groups_of_calls = {"all": pick}
                if key == "original":
                    for label in ("smoke", "no_smoke", "middle", "other_smoke"):
                        groups_of_calls[label] = pick[masks[label][pick]]
                for scope, idx in groups_of_calls.items():
                    if len(idx):
                        output.append(
                            dict(
                                split=split,
                                kind="calls",
                                scope=scope,
                                model=key,
                                level=level,
                                **summary(idx, score),
                                added=len(added),
                                added_hits=y[added].sum(),
                                removed=len(removed),
                                removed_hits=y[removed].sum(),
                            )
                        )
    table = pd.DataFrame(output)
    table.to_csv(OUT / "gaplanesmoke.csv", index=False)
    print(table.query("split == 'maps' and (scope == 'quiet' or level == 0.5)").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
