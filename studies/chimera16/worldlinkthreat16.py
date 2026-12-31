"""Kill-time shared angles and competing casualties. Offline development only."""

import numpy as np
import pandas as pd
from worldlinkcover16 import OUT, degrees, fit, labels, rotate, run


def casualty(d, k, lag, code):
    result = np.full(len(d), 3)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for q in np.flatnonzero(code == 2):
        key = d.trigger_row.iloc[q]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, _, v, _, kind, _ = log[lo:hi].T
        dead = v[(kind == 1) & (stamp == d.trigger_tick.iloc[q] + lag[q])]
        assert len(dead)
        if len(dead) == 1 and 0 <= dead[0] < 10:
            result[q] = 0 if dead[0] == k[q] else (1 if dead[0] // 5 == k[q] // 5 else 2)
    return result


def study(d, k, past, now, enemy, r, s, z, y, lag, clear, *, extension=None):
    n = len(d)
    rows = np.arange(n)
    code, helper, gun, victim, hitter, delay = labels(d, k, now, lag, detail=True)
    dead = casualty(d, k, lag, code)
    ally = (now[:, :, 5] > 0) & ~enemy & (np.arange(10) != k[:, None])
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    angle = degrees(now)
    lock = clear * np.exp(-angle / 16) * ready[:, :, None]
    incoming = lock[rows, :, k] * enemy
    threat = incoming.argmax(1)
    strength = incoming.max(1)
    unique = (strength > 0) & ((incoming == strength[:, None]).sum(1) == 1)
    eligible = enemy.sum(1) >= 2
    peer = np.where(enemy, rotate(enemy), np.arange(10))
    rival = peer[rows, threat]
    assert (rival[unique & eligible] != threat[unique & eligible]).all()
    known = victim >= 0
    assert enemy[rows[known], victim[known]].all() and ally[rows[known], hitter[known]].all()
    aimed = unique & (angle[rows, threat, k] <= 20)
    near = known & (victim == threat)
    audit = []
    for scope, mask in dict(
        all=np.ones(n, bool), multiple=eligible, ray=eligible & unique, aim=eligible & aimed, single=~eligible
    ).items():
        for mode, m in dict(any=np.ones(n, bool), reload=code == 0, switch=code == 1).items():
            ix = mask & m
            same = ix & near & unique
            audit.append(
                dict(
                    scope=scope,
                    mode=mode,
                    n=ix.sum(),
                    helper=(ix & helper).sum(),
                    ambiguous=(ix & helper & ~known).sum(),
                    unassigned=(ix & known & ~unique).sum(),
                    same=same.sum(),
                    different=(ix & known & unique & ~near).sum(),
                    rotated=(ix & known & unique & (victim == rival) & eligible).sum(),
                    fast=(same & (delay <= 32)).sum(),
                    already_aimed=(same & (lock[rows, hitter, victim] >= np.exp(-20 / 16))).sum(),
                )
            )
    print(pd.DataFrame(audit).query("mode=='any'").to_string(index=False), flush=True)
    if extension is None:
        pd.DataFrame(audit).to_csv(OUT / "worldlinkthreat16_audit.csv", index=False)
    helpers = lock * ally[:, :, None] * enemy[:, None, :]
    reach = clear & ally[:, :, None] & ready[:, :, None] & enemy[:, None, :]
    # Angular separation at each opponent between the killer and each ally.
    xyz = now[:, :, :3]
    rays = xyz[:, :, None, :] - xyz[:, None, :, :]
    rays /= np.maximum(np.linalg.norm(rays, axis=3, keepdims=True), 1)
    separation = (1 - (rays * rays[rows, k][:, None]).sum(3).clip(-1, 1)) / 2
    support = helpers.max(1)
    wide = (helpers * separation).max(1)
    pool = np.full((n, z.shape[1]), -np.inf)
    np.maximum.at(pool, r, z)
    clip = now[rows, k, 8]
    exact = np.eye(len(np.unique(gun)))[np.unique(gun, return_inverse=True)[1]]
    base = np.c_[
        pool,
        exact,
        clip.clip(0, 30) / 30,
        clip <= 0,
        (clip > 0) & (clip <= 5),
        strength,
        incoming.sum(1),
        unique,
        aimed,
    ]
    general = np.c_[
        base, (ready & ally).sum(1), reach.any(1).sum(1), support.max(1), support.sum(1), wide.max(1), wide.sum(1)
    ]

    if extension is not None:
        return extension(d, k, now, past, enemy, ally, eligible, lock, clear, base, general, dead, helper)

    def match(choice):
        return np.c_[
            general,
            unique * support[rows, choice],
            unique * wide[rows, choice],
            unique * reach.any(1)[rows, choice],
            strength * support[rows, choice],
        ]

    bank = dict(base=base, general=general, aligned=match(threat), peer=match(rival))
    # Follow-up to the rotated-opponent result. Preserve every other target.
    other = enemy & (np.arange(10) != threat[:, None]) & unique[:, None]
    bank["other"] = np.c_[
        general,
        (support * other).max(1),
        (wide * other).max(1),
        (reach.any(1) & other).any(1),
        strength * (support * other).max(1),
    ]
    bank["gated"] = np.c_[
        general, unique * support.max(1), unique * wide.max(1), unique * reach.any((1, 2)), strength * support.max(1)
    ]
    bank["spread"] = np.c_[
        general,
        (reach.any(1) & enemy).sum(1) >= 2,
        (support > 0.3).sum(1),
        np.sort(support, axis=1)[:, -2],
        (support.sum(1) - support.max(1)),
    ]
    tasks = dict(
        killer=dead == 0, ally=dead == 1, opponent=dead == 2, helper=helper, winner=d.win.to_numpy() == (k >= 5)
    )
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
            pairs = [("general", "base"), ("aligned", "general"), ("aligned", "peer")]
            pairs.extend(
                [
                    ("other", "aligned"),
                    ("other", "peer"),
                    ("other", "gated"),
                    ("other", "general"),
                    ("spread", "general"),
                ]
            )
            if name == "winner":
                x = bank["aligned"]
                preds["side"] = np.full(len(d), np.nan)
                preds["stack"] = np.full(len(d), np.nan)
                for tr, te in masks:
                    nested = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
                    aux = np.column_stack(
                        [
                            fit(x, tasks[task], None, ids, masks=nested, sample_weight=wt)
                            for task in ("killer", "ally", "opponent", "helper")
                        ]
                    )
                    for key, size in [("side", 3), ("stack", 4)]:
                        preds[key][te] = fit(
                            np.c_[x, aux[:, :size]], label, None, ids, masks=[(tr, te)], sample_weight=wt
                        )[te]
                pairs.extend([("side", "aligned"), ("stack", "side"), ("stack", "aligned")])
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
    pd.DataFrame(output).to_csv(OUT / "worldlinkthreat16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)
