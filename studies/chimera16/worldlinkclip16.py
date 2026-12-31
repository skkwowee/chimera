"""Within-demo matched clip perturbations for kill-tick development forecasts."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldlinkgear16 import OUT, fit, run, study


def actions(d, k):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    fire = np.zeros(len(k), bool)
    damage = fire.copy()
    history = np.zeros((len(k), 6))
    for j, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        mask = (tick > t) & (tick <= t + 32) & (a == k[j]) & (gun == 1)
        fire[j] = (mask & (kind == 2)).any()
        damage[j] = (mask & (kind == 0) & (hp > 0) & (b >= 0) & (b < 10) & (b // 5 != k[j] // 5)).any()
        before = (tick < t) & (a == k[j]) & (gun == 1)
        shots = before & (kind == 2)
        enemy = before & (b >= 0) & (b < 10) & (b // 5 != k[j] // 5)
        for c, window in enumerate([(tick <= t - 32) & (tick > t - 128), tick <= t - 128]):
            history[j, c] = np.log1p((window & shots).sum())
        for c, window in enumerate([tick > t - 128, tick <= t - 128]):
            history[j, 2 + c] = (window & enemy & (kind == 1)).sum()
            history[j, 4 + c] = hp[window & enemy & (kind == 0) & (hp > 0)].sum() / 100
    return fire, damage, history


def donors(d, weapon, burst, eligible, clip):
    n = len(d)
    rng = np.random.default_rng(16)
    donor = np.tile(np.arange(n), (64, 1))
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()
    key = pd.DataFrame(dict(demo=group, weapon=weapon, shot=burst[:, 0], recent=burst[:, 1], earlier=burst[:, 2]))
    for ix in key.groupby(list(key)).indices.values():
        ix = ix[eligible[ix]]
        if len(ix) > 1:
            donor[:, ix] = rng.permuted(donor[:, ix], axis=1)
    assert (group[donor] == group).all() and (weapon[donor] == weapon).all()
    assert (burst[donor] == burst).all() and (eligible[donor] == eligible).all()
    assert (np.sort(donor, axis=1) == np.arange(n)).all()
    changed = clip[donor] != clip
    print("eligible,ever changed,mean changed", eligible.sum(), changed.any(0).sum(), changed.sum(1).mean(), flush=True)
    return donor, changed


def evaluate(d, k, now, r, s, base, y, lag, gun, count, check):
    n = len(k)
    rows = np.arange(n)
    weapon = gun[rows, k]
    clip = now[rows, k, 8]
    burst = count[rows, k]
    eligible = check & (clip > 0)
    donor, changed = donors(d, weapon, burst, eligible, clip)
    pooled = np.full((n, base.shape[1]), -np.inf)
    np.maximum.at(pooled, r, base)
    exact = np.eye(len(np.unique(weapon)))[np.unique(weapon, return_inverse=True)[1]]
    baseline = np.c_[pooled, exact, check, clip <= 0]
    ammo = np.c_[clip.clip(0, 30) / 30, (clip > 0) & (clip <= 5)]
    x = np.c_[baseline, ammo]
    repeat = (y >= 10) & (y < 20)
    fire, damage, history = actions(d, k)
    tasks = dict(
        fire=fire,
        damage=damage,
        fast=repeat & (lag <= 32),
        later=repeat & (lag > 32),
        repeat=repeat,
        trade=y < 10,
        winner=d.win.to_numpy() == (k >= 5),
    )
    print("empty", (clip <= 0).sum(), "counts", {name: v.sum().item() for name, v in tasks.items()}, flush=True)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert (te[donor] == te).all() and (tr[donor] == tr).all()
            masks.append((tr, te))
        for name, label in tasks.items():
            p, co = fit(x, label, None, ids, masks=masks, coefficients=True, sample_weight=wt)
            linear = (co[:, :-2] * baseline).sum(1)
            np.testing.assert_allclose(p, expit(linear + (co[:, -2:] * ammo).sum(1)), atol=1e-10)
            scramble = expit(linear + (co[:, -2:] * ammo[donor]).sum(2))
            ablate = fit(baseline, label, None, ids, masks=masks, sample_weight=wt)
            loss = (p - label) ** 2
            hist = fit(np.c_[baseline, history], label, None, ids, masks=masks, sample_weight=wt)
            combined = fit(np.c_[x, history], label, None, ids, masks=masks, sample_weight=wt)
            bare = (ablate - label) ** 2
            long = (hist - label) ** 2
            for model, ref, current, other in [
                ("ammo", "ablated", loss, bare),
                ("ammo", "shuffle", loss, ((scramble - label) ** 2).mean(0)),
                ("history", "ablated", long, bare),
                ("combined", "history", (combined - label) ** 2, long),
                ("combined", "ammo", (combined - label) ** 2, loss),
            ]:
                diff = current - other
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=name,
                        model=model,
                        ref=ref,
                        n=n,
                        positive=label.sum(),
                        eligible=eligible.sum(),
                        changed=changed.sum(1).mean(),
                        brier=wt @ current / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinkclip16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=partial(study, extension=evaluate))
