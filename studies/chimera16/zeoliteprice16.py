"""Zeolite. Does it matter which player's forecast changed?

Use the same team-level seven-fate, direction and participant counts
as Revision. Add a contrast between that player's first-contact
outcomes and the average of their surviving teammates. Weight those
contrasts by pre-update health, equipment and original killer status.
Descriptors always frozen at the prior clock. For each fold fit one
adjustment on observed later outcomes in the training set only. Price
the held changes in forecast from the kill to +32. Swap moves the
forecast changes to other surviving teammates where available. Full
applies the entire expected logit change. Half shrinks it by half.
The primary is Half vs aggregate Revision. All 9211 eligible clocks.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from rubyscore16 import bootstrap, development, first
from scipy.special import expit, logit
from yarrowscore16 import SPLITS, read, split
from zeolitevalue16 import OUT, dataset, design, fit, intercept, load, pack, predictors, targets, update


def weights(a, z):
    hp = a["x"][:, 1, :, 5] / 100
    gear = a["x"][:, 1, :, 7] / 5000
    owner = np.arange(10) == z["i"][:, None]
    live = z["live"].reshape(-1, 2, 5)
    w = np.stack([hp, gear, owner], 2).reshape(-1, 2, 5, 3)
    avg = (w * live[..., None]).sum(2) / live.sum(2).clip(1)[..., None]
    return ((w - avg[:, :, None]) * live[..., None]).reshape(len(w), 10, 3)


def enrich(q, h, w):
    actor = q.reshape(len(q), 10, 2, 5, 7).sum(3)
    side = np.arange(10) // 5 == h[:, None] // 5
    status = np.stack([actor[..., 2:].sum(3), actor[..., 4:].sum(3), actor[..., 4], actor[..., 6]], 3)
    sign = np.where(side, 1.0, -1.0)
    parts = np.einsum("nij,nip,ni->njp", status.reshape(len(q), 10, 8), w, sign)
    return parts.reshape(len(q), -1)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    a = dataset()
    np.testing.assert_array_equal(z["kills"], a["kills"])
    _, ctrl = predictors(a)
    direct = np.c_[ctrl, update(z)]
    h = z["i"]
    win = z["frame"].win.to_numpy(float)
    sign = a["sign"]
    won = np.where(sign > 0, win, 1 - win)
    w = weights(a, z)
    truth = np.eye(141, dtype="f")[t["code"]][:, :, :140].reshape(len(h), 10, 2, 70).sum(2)
    team = pack(truth, h)
    extra = enrich(truth, h, w)
    rows = []
    for s in SPLITS:
        i, p, _ = read(z, s, "pivot")
        early, late, _ = split(p)
        now = (early + late.sum(2)).reshape(len(i), 10, 70)
        with np.load(OUT / f"xenotimenet-{s}-react-local.npz") as f:
            orig = f["idx"]
            k = np.searchsorted(orig, i)
            np.testing.assert_array_equal(i, orig[k])
            np.testing.assert_array_equal(z["kills"][i], f["kills"][k])
            old = f["pred"][k, :1410].reshape(len(i), 10, 141)[:, :, :140].reshape(len(i), 10, 2, 70).sum(2)
        with np.load(OUT / f"zeolitevalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(i, f["idx"])
            prior = f["base"]
            ref = f["corrected"]
            damage = f["full_damage"]
            full = f["full_both"]
        alt = w[i][np.arange(len(i))[:, None], rotate(z["live"][i])]
        change = pack(now, h[i]) - pack(old, h[i])
        individual = enrich(now - old, h[i], w[i])
        swapped = enrich(now - old, h[i], alt)
        shifts = np.zeros((len(i), 4))
        for tr, te in zip(z["train"][s], z["test"][s], strict=True):
            u = tr & z["active"]
            keep = te[i]
            if not keep.any():
                continue
            x = intercept(design(direct, u))[u]
            for j, arr in enumerate([team, np.c_[team, extra]]):
                raw = arr[u]
                scale = raw.std(0).clip(0.08)
                q = (raw - raw.mean(0)) / scale
                coef = fit(np.c_[x, q], won[u], 180)[-q.shape[1] :] / scale
                shifts[keep, j] = change[keep] @ coef[: team.shape[1]]
                if j:
                    shifts[keep, 2] = individual[keep] @ coef[team.shape[1] :]
                    shifts[keep, 3] = swapped[keep] @ coef[team.shape[1] :]
        total, base, player, swap = shifts.T * sign[i]
        np.testing.assert_allclose(expit(logit(prior) + 0.5 * total), ref, atol=2.0e-7)
        np.testing.assert_allclose(expit(logit(damage) + total), full, atol=2.0e-7)
        prob = dict(
            revision=ref,
            half=expit(logit(prior) + 0.5 * (base + player)),
            aggregate=expit(logit(prior) + 0.5 * base),
            swap=expit(logit(prior) + 0.5 * (base + swap)),
            full=expit(logit(damage) + base + player),
            full_swap=expit(logit(damage) + base + swap),
            both=full,
        )
        mask = z["live"][i].reshape(-1, 2, 5).sum(2)
        ids = np.arange(len(i))
        for scope, g in dict(
            all=ids,
            first=first(z["r"][i], z["tick"][i], -ids),
            crowd=ids[mask.min(1) >= 3],
            close=ids[(prior > 0.3) & (prior < 0.7)],
        ).items():
            stat = bootstrap(d, z["r"][i[g]])
            for key, ref_key in [
                ("half", "revision"),
                ("half", "swap"),
                ("half", "aggregate"),
                ("full", "both"),
                ("full", "full_swap"),
            ]:
                r = (win[i[g]] - prob[ref_key][g]) ** 2
                v = (win[i[g]] - prob[key][g]) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        split=s,
                        model=key,
                        ref=ref_key,
                        n=len(g),
                        base=r.mean(),
                        score=v.mean(),
                        **stat(r - v),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zeoliteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and model=='half' and ref=='revision'").to_string(index=False))


if __name__ == "__main__":
    main()
