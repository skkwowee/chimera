"""Combine site pressure, five-second margin and training-only state values.

Use the same event/team exclusion for both pools, with and without
excluding the map. Estimate all held 5v4 rounds at +32. Additional
comparisons use the original team, map and extra partitions. Metrics
are exploratory and reuse the same development series.
"""

import numpy as np
import pandas as pd
from exactbridge16 import components, partners
from exactreturn16 import soften, state
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from popwin16 import fit
from sklearn.preprocessing import StandardScaler


def evaluate(d, h, n):
    t, x, _, _, won, z, _, _ = components(d)
    r, g, k, age = [t[key] for key in ("r", "g", "k", "age")]
    with np.load(OUT / "exactspace-local.npz") as q:
        np.testing.assert_array_equal([r, age, t["tick"]], [q["r"], q["age"], q["tick"]])
        extra = q["overload"]
    frames = state(h[:, -1], d.seconds.to_numpy(float))
    with np.load(OUT / "exactgrid-local.npz") as data:
        end = data["remaining"][g] <= 320
        future = state(data["x"][g, -1], data["clock"][g] + 5)
    for key in ("maps", "teams", "extra", "both", "map"):
        use = age == 32
        if key in ("both", "map"):
            with np.load(OUT / f"exactbridge-{key}-local.npz") as q:
                np.testing.assert_array_equal(q["r"], r[use])
                trans = q["p"][:, 5:8]
                economy, original = q["p"][:, 8:10].T
            subsets = partners(d, r, n, "both", key == "map")
        else:
            mask = (r >= n) == (key == "extra")
            use &= mask
            with np.load(OUT / f"exactchain-{key}-local.npz") as q:
                s = q["age"] == 32
                np.testing.assert_array_equal(q["r"][s], r[use])
                trans = q["base_5_full"][s]
                economy, original = q["win_economy"][s], q["win_base_5_full"][s]

            def partition(key=key):
                for _, _, tr, te in transfer(d, n) if key == "extra" else folds(d, key == "maps"):
                    yield np.isin(r, tr), np.isin(r, te)

            subsets = partition()
        pred = {
            name: np.full(len(r), np.nan)
            for name in ("base", "chain", "plain_space", "space", "mix", "soft", "mix_space", "soft_space")
        }
        probability = np.zeros((len(r), 3))
        probability[use] = trans
        for a, b in subsets:
            b = b & use
            if not b.any():
                continue
            # Restrict the generic training rows to demo files represented
            # among the permitted 5v4 examples in this fold.
            demo_id = d.groupby(["series", "demo"]).ngroup().to_numpy()
            tr = np.isin(demo_id, demo_id[r[a]])
            assert not set(d.series[tr]) & set(d.series.iloc[r[b]])
            assert not set(d.event[tr]) & set(d.event.iloc[r[b]])
            if key in ("map", "maps"):
                assert not set(d["map"][tr]) & set(d["map"].iloc[r[b]])
            sc = StandardScaler().fit(frames[tr])
            model = fit(sc.transform(frames[tr]), d.win.to_numpy(int)[tr], 0.01)
            p = model.predict_proba(sc.transform(future[a]))[:, 1]
            teacher = np.where(end[a], won[a], np.where(k[a] < 5, p, 1 - p))
            for flag in (False, True):
                features = np.c_[x, extra] if flag else x
                scale = StandardScaler().fit(features[a])
                out = fit(scale.transform(features[a]), won[a], 0.006)
                pred["plain_space" if flag else "base"][b] = out.predict_proba(scale.transform(features[b]))[:, 1]
                for name, y in (
                    ("space" if flag else "chain", won[a]),
                    ("soft", teacher),
                    ("mix", (teacher + won[a]) / 2),
                ):
                    vals = soften(features, z, y, a, b)
                    name = name + "_space" if flag and name != "space" else name
                    pred[name][b] = (vals * probability[b]).sum(1)
        p = {name: v[use] for name, v in pred.items()}
        assert np.isfinite(list(p.values())).all()
        np.testing.assert_allclose(p["base"], economy, atol=1e-6)
        np.testing.assert_allclose(p["chain"], original, atol=1e-6)
        sample = r[use]
        np.savez_compressed(OUT / f"exactmix-{key}-local.npz", r=sample, age=age[use], **p)
        print(key, flush=True)
        pools = (
            (("all", sample >= 0), ("core", sample < n), ("additional", sample >= n))
            if key in ("both", "map")
            else (("all", sample >= 0),)
        )
        for scope, sel in pools:
            diff = setup(d, sample[sel])
            truth = won[use][sel]
            loss = {model: (v[sel] - truth) ** 2 for model, v in p.items()}
            for model, l in loss.items():
                for ref in ("base", "plain_space", "chain", "space"):
                    if model == ref:
                        continue
                    yield dict(
                        split=key,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=sel.sum(),
                        rate=truth.mean(),
                        pred=p[model][sel].mean(),
                        brier=l.mean(),
                        control=loss[ref].mean(),
                        **diff(loss[ref] - l),
                    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    report = pd.DataFrame(evaluate(d, h, n))
    report.round(8).to_csv(OUT / "exactmix.csv", index=False)
    print(
        report.query("scope=='all' and ref=='base' and model in ('space','mix_space','plain_space')")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
