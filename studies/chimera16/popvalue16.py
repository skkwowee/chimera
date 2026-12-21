"""Does forecasting all ten five-second fates improve round value?

Condition T wins on realized net deaths in training. At inference average
all 36 branches under the ten held death forecasts, assuming conditional
independence. Compare an identical fit with no death input, and test
whether the expected advantage survives controls for orientation.
"""

import numpy as np
import pandas as pd
from freezescore16 import composition
from fuserisk16 import counts, sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from poprisk16 import peak, teams
from popwin16 import fit
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def design(d):
    with np.load(OUT / "poprisk-local.npz") as z:
        data = dict(z)
    r, s, x = data["r"], data["sel"], data["x"]
    with np.load(OUT / "popgrid-local.npz") as z:
        np.testing.assert_array_equal([r, data["tick"]], [z["r"][s], z["tick"][s]])
        old = z["x"][s, 4]
    gear, weapons, _ = composition(np.load(OUT / "freezebuy-local.npy")[r, 0])
    hp, armor, price = x[:, :, 5:8].transpose(2, 0, 1)
    roster = np.c_[data["clock"], data["who"] < 5, teams(hp), teams(armor), teams(price), teams(price >= 3500)]
    ct = d["round"].to_numpy()[r]
    base = np.c_[roster, gear, weapons, np.isin(ct, [1, 13]), (teams(price).min(1) < 7500)]
    side = np.arange(10) // 5
    foe = side[:, None] != side
    area = (data["wall"] & ~data["smoke"]) & foe
    gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    close = np.exp(-gap / 700)
    assist = close * ~foe * ~np.eye(10, dtype=bool)
    speed = np.linalg.norm(x[:, :, :3] - old[:, :, :3], axis=2)
    gaze = np.exp(-data["angle"] / 18)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    flash = x[:, :, 14].clip(0, 4) / 4
    threat = gaze * area * ready[:, :, None] * (1 - flash[:, :, None])
    direct = np.c_[
        base,
        teams(speed),
        teams(assist.max(2)),
        (close * foe).sum((1, 2)),
        area.sum((1, 2)),
        peak((gaze * foe * close).max(2)),
        peak((gaze * area).max(2)),
        peak(threat.max(2)),
        teams(flash),
        teams(ready),
    ]
    return data, dict(roster=roster, freeze=base, direct=direct)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data, variants = design(d)
    r = data["r"]
    y = d.win.to_numpy(int)[r]
    dead = data["lag"] <= 320
    net = np.diff(teams(dead), axis=1).ravel()
    states = np.diff(np.indices((6, 6)), axis=0).ravel()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"poprisk-{split}-local.npz") as z:
            np.testing.assert_array_equal([r[use], data["tick"][use]], [z["r"], z["tick"]])
            dist = {k: counts(z[k]) for k in ("current", "roster", "before", "frozen", "peer", "other", "cues")}
            for k, v in dist.items():
                np.testing.assert_allclose(v @ states, np.diff(teams(z[k]), axis=1).ravel(), atol=1e-9)
        pred = {}
        for base, x in variants.items():
            values = np.full((len(r), 36), np.nan)
            plain = np.full(len(r), np.nan)
            for a, b in sets(d, n, r, split):
                sc = StandardScaler().fit(x[a])
                train, test = sc.transform(x[a]), sc.transform(x[b])
                plain[b] = fit(train, y[a], 0.01).predict_proba(test)[:, 1]
                m = fit(np.c_[train, net[a] * 3], y[a], 0.01)
                values[b] = expit((test @ m.coef_[0, :-1] + m.intercept_[0])[:, None] + m.coef_[0, -1] * states * 3)
            assert np.isfinite(values[use]).all()
            pred[base] = plain[use]
            for k, q in dist.items():
                pred[base + "_" + k] = (q * values[use]).sum(1)
        np.savez_compressed(OUT / f"popvalue-{split}-local.npz", r=r[use], tick=data["tick"][use], **pred)
        for scope, m in (
            ("all", use),
            ("first", use & np.r_[True, r[1:] != r[:-1]]),
            ("quiet", use & data["quiet"]),
            ("enemy", use & data["enemy"]),
        ):
            ix = m[use]
            diff = setup(d, r[m])
            scores = {k: (p[ix] - y[m]) ** 2 for k, p in pred.items()}
            for model, v in scores.items():
                base = model.split("_")[0]
                ref = base if model.endswith("_current") else base + "_current" if "_" in model else "roster"
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=m.sum(),
                        brier=v.mean(),
                        **diff(scores[ref] - v),
                    )
                )
            for key, k in (("freeze_current", "direct"), ("freeze_current", "roster"), ("direct_current", "freeze")):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        ref=k,
                        n=m.sum(),
                        brier=scores[key].mean(),
                        **diff(scores[k] - scores[key]),
                    )
                )
    df = pd.DataFrame(rows)
    df.round(8).to_csv(OUT / "popvalue.csv", index=False)
    print(df.query("scope=='all' and model=='freeze_current'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
