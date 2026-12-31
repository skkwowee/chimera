"""Independent aim and joint timing of live pairs away from the killer. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldlinkgear16 import cache
from worldlinkitems16 import ITEMS
from worldlinkorder16 import rays
from worldlinkthreat16 import OUT, degrees, fit, run, study


def prior(d, k, now, past, pair):
    _, old, prev = cache(d, k, now)
    age = np.empty(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ITEMS / f"{series}_{demo}.npz") as f:
            starts = dict(zip(f["r"], f["start"], strict=True))
            age[ix] = d.trigger_tick.to_numpy()[ix] - [starts[key] for key in d.trigger_row.iloc[ix]]
    history = []
    for t, snap in zip([16, 8, 1], [past, old, prev], strict=True):
        wall, fog = rays(d, snap, (age - t) / 64)
        valid = snap[:, :, 5] > 0
        ready = (snap[:, :, 8] > 0) & (snap[:, :, 9] == 0) & (snap[:, :, 14] < 0.1) & valid
        v = wall & ~fog & ready[:, :, None] & valid[:, None, :]
        strength = v * np.exp(-degrees(snap) / 16)
        history.append(np.stack([strength * pair, strength.transpose(0, 2, 1) * pair]))
    return np.stack(history, axis=-1)


def evaluate(d, k, now, past, enemy, ally, eligible, lock, clear, base, general, dead, helper, *, extension=None):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    shots = np.zeros_like(enemy, float)
    for q, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, _, gun, kind, _ = log[lo:hi].T
        fire = (kind == 2) & (gun == 1) & (a >= 0) & (a < 10) & (stamp <= t) & (stamp > t - 32)
        np.maximum.at(shots[q], a[fire], np.exp((stamp[fire] - t) / 12))
    pair = ally[:, :, None] & enemy[:, None, :]
    fwd = pair * lock
    back = pair * lock.transpose(0, 2, 1)
    dist = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=3)
    near = pair * np.exp(-dist / 600)

    def pool(*values):
        return np.column_stack([a for v in values for a in [v.max((1, 2)), v.sum((1, 2))]])

    fired = np.c_[
        pool(near, near * clear, near * clear.transpose(0, 2, 1)), (shots * ally).sum(1), (shots * enemy).sum(1)
    ]
    opposing = pool(back, back * shots[:, None, :])
    controls = np.c_[base, fired, opposing]
    both = np.c_[general, fired, opposing]
    if extension is not None:
        return extension(d, k, eligible, dead, controls, general, both)
    marg = np.c_[both, pool(fwd, fwd * shots[:, :, None])]
    current = np.c_[marg, pool(fwd * back)]
    left, right = prior(d, k, now, past, pair)
    print(
        "prior mutual, current mutual",
        np.sum(eligible & ((left * right) > 0).any((1, 2, 3))),
        np.sum(eligible & ((fwd * back) > 0).any((1, 2))),
        flush=True,
    )
    hist = np.c_[current, pool(left.mean(3), right.mean(3), left.mean(3) * right.mean(3))]

    def sync(offset):
        return np.c_[hist, pool((left * np.roll(right, offset, axis=3)).mean(3))]

    bank = dict(
        general=general,
        controls=controls,
        both=both,
        marg=marg,
        current=current,
        hist=hist,
        sync=sync(0),
        shift=sync(1),
    )
    tasks = dict(killer=dead == 0, ally=dead == 1, opponent=dead == 2, winner=d.win.to_numpy() == (k >= 5))
    d = d.loc[eligible].reset_index(drop=True)
    tasks = {key: a[eligible] for key, a in tasks.items()}
    bank = {key: x[eligible] for key, x in bank.items()}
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
            pairs = [
                ("both", "controls"),
                ("both", "general"),
                ("marg", "both"),
                ("current", "marg"),
                ("hist", "current"),
                ("sync", "hist"),
                ("sync", "shift"),
                ("sync", "general"),
            ]
            if name == "winner":
                for key, head in [("sync", "side"), ("both", "simple")]:
                    x = bank[key]
                    preds[head] = np.full(len(d), np.nan)
                    for tr, te in masks:
                        nested = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
                        aux = np.column_stack(
                            [
                                fit(x, tasks[task], None, ids, masks=nested, sample_weight=wt)
                                for task in ("killer", "ally", "opponent")
                            ]
                        )
                        preds[head][te] = fit(np.c_[x, aux], label, None, ids, masks=[(tr, te)], sample_weight=wt)[te]
                    pairs.append((head, key))
                pairs.append(("side", "simple"))
            for model, ref in pairs:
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
                        n=len(d),
                        rounds=rounds.max() + 1,
                        positive=label.sum(),
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(output).to_csv(OUT / "worldlinksync16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=partial(study, extension=evaluate))
