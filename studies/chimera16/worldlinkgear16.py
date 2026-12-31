"""Kill-time weapon state and crosshair history for trades and repeats. Development only."""

import numpy as np
import pandas as pd
from worldlinkorder16 import OUT, degrees, fit, joint, rotate, run
from worldpreaim16 import OFF, ROOT


def cache(d, k, now):
    parts = []
    for j in range(4):
        with np.load(OUT / f"camelliacue-{j}-local.npz") as f:
            parts.append([f[key] for key in ("kills", "weapon", "x")])
    kills, weapon, x = [np.concatenate(v) for v in zip(*parts, strict=True)]
    key = pd.MultiIndex.from_arrays(kills[:, :3].T)
    unique = ~key.duplicated(keep=False)
    take = key[unique].get_indexer(pd.MultiIndex.from_arrays([d.trigger_row, d.trigger_tick, k]))
    assert (take >= 0).all()
    np.testing.assert_array_equal(x[unique][take, 1][:, :, [5, 8]], now[:, :, [5, 8]])
    prev = np.empty_like(now)
    old = np.empty_like(now)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as f:
            keys = pd.MultiIndex.from_arrays([f["r"], f["t"], f["p"]])
            uq = ~keys.duplicated(keep=False)
            loc = keys[uq].get_indexer(
                pd.MultiIndex.from_arrays([d.trigger_row.iloc[ix], d.trigger_tick.iloc[ix], k[ix]])
            )
            assert (loc >= 0).all()
            poses = f["x"][uq][loc]
            old[ix], prev[ix] = poses[:, OFF == -8][:, 0], poses[:, OFF == -1][:, 0]
    return weapon[unique][take], old, prev


def study(d, k, past, now, enemy, r, s, z, y, lag, clear, *, extension=None):
    n = len(k)
    idx = np.arange(n)
    weapon, old, prev = cache(d, k, now)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    count = np.zeros((n, 10, 3))
    for q, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, _, gun, kind, _ = log[lo:hi].T
        dt = t - stamp
        fire = (kind == 2) & (gun == 1) & (a >= 0) & (a < 10) & (dt >= 0) & (dt < 32)
        np.add.at(count[q], (a[fire], np.digitize(dt[fire], [1, 9])), 1)
    clip = now[:, :, 8]
    stable = (weapon[:, 0] == weapon[:, 1]) & (weapon[:, 1] != "") & (now[:, :, 9] == 0) & (prev[:, :, 9] == 0)
    check = stable[idx, k] & (count[idx, k, 0] == 1) & (prev[idx, k, 8] > 0)
    delta = prev[idx, k, 8] - clip[idx, k]
    print(
        "stable shot and decrement, unchanged, low",
        check.sum(),
        (check & (delta == 1)).sum(),
        (check & (delta == 0)).sum(),
        ((clip[idx, k] > 0) & (clip[idx, k] <= 5)).sum(),
        flush=True,
    )
    sel = s < 20
    u, i = r[sel], s[sel] % 10
    j = k[u]
    for snap in (past, old, prev):
        missing = (snap[:, :, 5] <= 0) & (now[:, :, 5] > 0)
        print("missing live history", missing.sum(), flush=True)
        snap[missing] = now[missing]
    gun = weapon[:, 1]
    kind = np.stack(
        [
            gun == "",
            gun == "awp",
            gun == "ssg08",
            gun == "ak47",
            gun == "m4a1",
            gun == "m4a1_silencer",
            np.isin(gun, ["usp_silencer", "glock", "hkp2000"]),
            gun == "deagle",
            np.isin(gun, ["mac10", "mp9"]),
        ],
        axis=2,
    )

    def weapon_state(a):
        return np.c_[kind[u, a], stable[u, a], now[u, a, 9:11], count[u, a, :]]

    def ammo(a):
        v = clip[u, a]
        return np.c_[v.clip(0, 30) / 30, (v > 0) & (v <= 5), v <= 0]

    def design(block):
        v = np.zeros((len(r), block.shape[1]))
        v[sel] = block
        return np.c_[v, v * (s < 10)[:, None]]

    fire = design(np.c_[weapon_state(i), weapon_state(j)])
    base = np.c_[z, fire]
    if extension is not None:
        return extension(d, k, now, r, s, base, y, lag, gun, count, check)
    gear = np.c_[base, design(ammo(j))]
    both = np.c_[gear, design(ammo(i))]
    peer = rotate(enemy)[u, i]
    turns = []
    for snap in (past, old, prev):
        fixed = now.copy()
        fixed[:, :, 3:5] = snap[:, :, 3:5]
        turns.append(np.exp(-degrees(fixed) / 16))

    def history(a):
        return np.column_stack([x[u, b, c] for x in turns for b, c in [(j, a), (a, j)]])

    bank = dict(
        base=base, killer=gear, both=both, aim=np.c_[both, design(history(i))], peer=np.c_[both, design(history(peer))]
    )
    # Direct winner model uses the same maximum pair features on both directions.
    pool = np.full((n, bank["aim"].shape[1]), -np.inf)
    np.maximum.at(pool, r, bank["aim"])
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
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
            masks.append((tr, te))
        pred = {name: joint(x, r, s, y, masks, slots=21) for name, x in bank.items() if name != "aim"}
        pred["aim"] = np.zeros((n, 22))
        direct = fit(pool, win, None, ids, masks=masks, sample_weight=weight)
        stack = np.full(n, np.nan)
        for tr, te in masks:
            nested = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size for a, b in nested)
            p = joint(bank["aim"], r, s, y, nested, slots=21)
            pred["aim"][te] = p[te]
            x = np.c_[pool, p[:, :10].sum(1), p[:, 10:20].sum(1), p[:, 20]]
            stack[te] = fit(x, win, None, ids, masks=[(tr, te)], sample_weight=weight)[te]
        for task in ["named", "trade", "repeat", "winner"]:
            losses = {}
            if task == "winner":
                losses = dict(direct=(direct - win) ** 2, stack=(stack - win) ** 2)
                pairs = [("stack", "direct")]
            else:
                for name, p in pred.items():
                    if task == "named":
                        losses[name] = ((p - np.eye(22)[y]) ** 2).sum(1)
                    else:
                        start = 0 if task == "trade" else 10
                        losses[name] = (p[:, start : start + 10].sum(1) - ((y >= start) & (y < start + 10))) ** 2
                pairs = [("killer", "base"), ("both", "killer"), ("aim", "both"), ("aim", "peer"), ("aim", "base")]
            for name, ref in pairs:
                loss, base_loss = losses[name], losses[ref]
                diff = loss - base_loss
                sums = np.bincount(ids, weights=weight * diff)
                total = np.bincount(ids, weights=weight)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        brier=weight @ loss / weight.sum(),
                        reference=weight @ base_loss / weight.sum(),
                        delta=weight @ diff / weight.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinkgear16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)
