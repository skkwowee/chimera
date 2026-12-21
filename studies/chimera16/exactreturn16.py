"""Can a larger state evaluator value the consequences of the opening fight?

Fit a generic T-win model on training snapshots. Use its probability at
five seconds as a softer training target for each possible change in the
opening side's lead. A round over by that tick supplies the winner. Future
states are training targets only. Held branch weights are the previous
opening forecasts. Score at exactly +32 ticks with the 5v4 intact.
"""

import numpy as np
import pandas as pd
from exactrole16 import design, read
from exactvalue16 import inputs
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from popwin16 import fit
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def state(x, clock):
    alive = x[:, :, 5] > 0

    def team(z):
        return (z * alive).reshape(-1, 2, 5).sum(2)

    def diff(z):
        a, b = team(z).T
        return a - b

    count = team(alive)
    phase = x[:, :, 13].max(1)
    delta = count[:, 0] - count[:, 1]
    hp, armor, price = x[:, :, 5:8].transpose(2, 0, 1)
    gear = team(price) / count.clip(min=1)
    return np.c_[
        clock,
        clock**2,
        count,
        delta,
        abs(delta),
        count.min(1),
        diff(hp),
        diff(armor),
        diff(price),
        diff(price > 3000),
        gear,
        gear.min(1),
        phase,
        phase * clock,
        phase[:, None] * count,
        delta * gear.min(1),
        delta * count.min(1),
    ]


def soften(x, z, y, a, b):
    # Weighted copies with fractional targets exactly match soft-label
    # logistic regression. Total effective sample size remains unchanged.
    sc = StandardScaler().fit(x[a])
    train, test = sc.transform(x[a]), sc.transform(x[b])
    opt = np.c_[train, 4 * (z[a] - 1)]
    reps = np.vstack((opt, opt))
    label = np.repeat([0, 1], len(opt))
    reg = LogisticRegression(C=0.006, max_iter=300).fit(reps, label, sample_weight=np.r_[1 - y, y])
    assert reg.n_iter_.max() < 300
    return expit((test @ reg.coef_[0, :-1] + reg.intercept_[0])[:, None] + 4 * np.arange(-1, 2) * reg.coef_[0, -1])


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = read()
    r, g, k, age = t["r"], t["g"], t["k"], t["age"]
    won = (d.win.to_numpy(int)[r] == (k < 5)).astype(int)
    dead = t["dying"] <= 320
    net = (dead * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1)
    z = np.sign(net) + 1
    base = inputs(d, t, design(t)[0])["base"]
    frames = state(h[:, -1], d.seconds.to_numpy(float))
    current = state(t["now"], t["clock"])
    with np.load(OUT / "exactgrid-local.npz") as data:
        assert data["offsets"][-1] == 320
        x = data["x"][g, -1]
        valid = data["present"][g, -1]
        end = data["remaining"][g] <= 320
        next_ = state(x, data["clock"][g] + 5)
    assert valid[~end].all()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        m = (age == 32) & use
        with np.load(OUT / f"exactchain-{split}-local.npz") as q:
            np.testing.assert_array_equal(r[use], q["r"])
            np.testing.assert_array_equal(net[use], q["net"])
            prob = q["base_5_full"][age[use] == 32]
            ref = q["win_base_5_full"][age[use] == 32]
            economy = q["win_economy"][age[use] == 32]
            blind = q["base_5_action"][age[use] == 32]
        values = {name: np.full((len(r), 3), np.nan) for name in ("actual", "soft", "mix")}
        direct = np.full(len(r), np.nan)
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            a, b = np.isin(r, tr), np.isin(r, te) & m
            if not b.any():
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            sc = StandardScaler().fit(frames[tr])
            reg = fit(sc.transform(frames[tr]), d.win.to_numpy(int)[tr], 0.01)

            def estimate(raw, side, reg=reg, sc=sc):
                p = reg.predict_proba(sc.transform(raw))[:, 1]
                return np.where(side < 5, p, 1 - p)

            direct[b] = estimate(current[b], k[b])
            future = estimate(next_[a], k[a])
            target = np.where(end[a], won[a], future)
            for key, soft in (("actual", won[a]), ("soft", target), ("mix", 0.5 * (target + won[a]))):
                values[key][b] = soften(base, z, soft, a, b)
        estimates = {key: (prob * v[m]).sum(1) for key, v in values.items()}
        np.testing.assert_allclose(estimates["actual"], ref, atol=1e-6)
        estimates.update(economy=economy, transfer=direct[m], soft_action=(values["soft"][m] * blind).sum(1))
        estimates["blend"] = 0.5 * (direct[m] + estimates["soft"])
        estimates["blend_control"] = 0.5 * (direct[m] + economy)
        np.savez_compressed(OUT / f"exactreturn-{split}-local.npz", r=r[m], **estimates)
        for scope, sel in (("all", m), ("CT", m & (k >= 5)), ("T", m & (k < 5))):
            diff = setup(d, r[sel])
            ix = sel[m]
            loss = {key: (p[ix] - won[sel]) ** 2 for key, p in estimates.items()}
            for key, l in loss.items():
                for base_key in ("economy", "actual"):
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=key,
                            ref=base_key,
                            n=sel.sum(),
                            rate=won[sel].mean(),
                            forecast=estimates[key][ix].mean(),
                            brier=l.mean(),
                            **diff(loss[base_key] - l),
                        )
                    )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactreturn.csv", index=False)
    print(
        report.query("scope=='all' and ref=='actual' and model in ('blend','soft','mix','transfer')")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
