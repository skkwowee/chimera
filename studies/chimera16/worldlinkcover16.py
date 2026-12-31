"""First sampled item transition before death, then teammate damage. Spectator development only."""

import numpy as np
import pandas as pd
from worldlinkitems16 import CLOCK, ITEMS
from worldlinkorder16 import OUT, degrees, fit, rotate, run


def labels(d, k, now, lag, *, detail=False):
    n = len(d)
    item = np.empty((n, len(CLOCK)), dtype="U64")
    state = np.empty((n, len(CLOCK), 3))
    end = np.empty(n, int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ITEMS / f"{series}_{demo}.npz") as f:
            np.testing.assert_array_equal(f["clock"], CLOCK)
            keys = pd.MultiIndex.from_arrays([f["r"], f["t"], f["p"]])
            uq = ~keys.duplicated(keep=False)
            loc = keys[uq].get_indexer(
                pd.MultiIndex.from_arrays([d.trigger_row.iloc[ix], d.trigger_tick.iloc[ix], k[ix]])
            )
            assert (loc >= 0).all()
            for dest, field in [(item, "item"), (state, "state"), (end, "remaining")]:
                dest[ix] = f[field][uq][loc]
    np.testing.assert_array_equal(now[np.arange(n), k][:, [5, 8, 9]], state[:, 0])
    plant = d.trigger_plant.to_numpy() - d.trigger_tick.to_numpy()
    stop = np.minimum(end, plant)
    death = np.where(lag == 0, 999, lag)
    # Codes: reload, different active item, intervening death, plant/end, missing, none.
    code = np.full(n, 5)
    onset = np.full(n, 999)
    ties = 0
    for j, t in enumerate(CLOCK[1:], 1):
        pending = code == 5
        missing = (state[:, j, 0] <= 0) | (item[:, j] == "") | (item[:, 0] == "")
        switch = item[:, j] != item[:, 0]
        reload = (state[:, j, 2] > 0) & (state[:, j - 1, 2] == 0)
        ties += np.sum(pending & (death == t) & (stop >= t) & ~missing & (switch | reload))
        decision = np.select(
            [(death <= t) & (death <= stop), stop <= t, missing, switch, reload], [2, 3, 4, 1, 0], default=5
        )
        change = pending & (decision < 5)
        code[change] = decision[change]
        onset[change] = t
    helper = np.zeros(n, bool)
    victim = np.full(n, -1)
    hitter = np.full(n, -1)
    delay = np.zeros(n, int)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for q in np.flatnonzero(code < 2):
        key = d.trigger_row.iloc[q]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - d.trigger_tick.iloc[q]
        ok = (a >= 0) & (a < 10) & (b >= 0) & (b < 10) & (a // 5 == k[q] // 5) & (b // 5 != k[q] // 5)
        hit = (
            ok
            & (dt > onset[q])
            & (dt <= min(onset[q] + 64, death[q], end[q]))
            & (dt < plant[q])
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
        )
        if hit.any():
            first = hit & (dt == dt[hit].min())
            helper[q] = not np.any(a[first] == k[q])
            if helper[q] and len(np.unique(b[first])) == 1 and len(np.unique(a[first])) == 1:
                victim[q] = b[first][0]
                hitter[q] = a[first][0]
                delay[q] = dt[first][0] - onset[q]
    print(
        "codes, ties, helpers", np.bincount(code, minlength=6), ties, np.bincount(code[helper], minlength=2), flush=True
    )
    if detail:
        return code, helper, item[:, 0], victim, hitter, delay
    return code, helper, item[:, 0]


def study(d, k, past, now, enemy, r, s, z, y, lag, clear):
    n = len(k)
    rows = np.arange(n)
    code, helper, gun = labels(d, k, now, lag)
    ally = (now[:, :, 5] > 0) & ~enemy & (np.arange(10) != k[:, None])
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    lock = clear * np.exp(-degrees(now) / 16) * ready[:, :, None]
    incoming = lock[rows, :, k] * enemy
    helpers = (lock * ally[:, :, None]).max(1) * enemy
    covered = clear & ally[:, :, None] & ready[:, :, None]
    reach = covered.any(1) & enemy
    clip = now[rows, k, 8]
    pool = np.full((n, z.shape[1]), -np.inf)
    np.maximum.at(pool, r, z)
    exact = np.eye(len(np.unique(gun)))[np.unique(gun, return_inverse=True)[1]]
    base = np.c_[pool, exact, incoming.max(1), incoming.sum(1)]
    ammo = np.c_[base, clip.clip(0, 30) / 30, clip <= 0, (clip > 0) & (clip <= 5)]
    general = np.c_[ammo, (ready & ally).sum(1), reach.sum(1), helpers.max(1), helpers.sum(1)]

    def match(i):
        h = helpers[rows[:, None], i]
        v = reach[rows[:, None], i]
        return np.c_[general, (h * incoming).max(1), (v * incoming).sum(1)]

    perm = np.where(enemy, rotate(enemy), np.arange(10))
    np.testing.assert_array_equal(np.sort(perm, axis=1), np.broadcast_to(np.arange(10), enemy.shape))
    bank = dict(base=base, ammo=ammo, general=general, aligned=match(np.arange(10)), peer=match(perm))
    tasks = dict(
        reload=code == 0, switch=code == 1, death=code == 2, helper=helper, winner=d.win.to_numpy() == (k >= 5)
    )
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
            masks.append((tr, te))
        for name, label in tasks.items():
            preds = {model: fit(x, label, None, ids, masks=masks, sample_weight=wt) for model, x in bank.items()}
            extra = []
            if name == "winner":
                # Fit all auxiliary probabilities on inner training series only.
                preds["transitions"] = np.full(n, np.nan)
                preds["handoff"] = np.full(n, np.nan)
                for tr, te in masks:
                    nested = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
                    x = bank["aligned"]
                    aux = np.column_stack(
                        [
                            fit(x, tasks[task], None, ids, masks=nested, sample_weight=wt)
                            for task in ("reload", "switch", "death", "helper")
                        ]
                    )
                    for key, size in [("transitions", 3), ("handoff", 4)]:
                        preds[key][te] = fit(
                            np.c_[x, aux[:, :size]], label, None, ids, masks=[(tr, te)], sample_weight=wt
                        )[te]
                extra = [("transitions", "aligned"), ("handoff", "transitions"), ("handoff", "aligned")]
            for model, ref in extra + [
                ("ammo", "base"),
                ("general", "ammo"),
                ("aligned", "general"),
                ("aligned", "peer"),
                ("aligned", "ammo"),
            ]:
                loss = (preds[model] - label) ** 2
                other = (preds[ref] - label) ** 2
                diff = loss - other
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
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinkcover16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)
