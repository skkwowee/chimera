"""Do supporting angles forecast the original killer's follow-up frag?"""

import numpy as np
import pandas as pd
from worldrelaycost16 import targets
from worldrelayinstant16 import OUT, fit, readout, rotate


def exposure(*args):
    pos, lines, angles = args[-3:]
    base, (ret, extra) = targets(*args[:-3])
    best, rivals = args[3:5]
    actor = args[-4]
    u = np.arange(len(best))
    slots = np.arange(10)
    helpers = (pos[:, :, 5] > 0) & (slots != actor[:, None]) & (slots != best[:, None])
    ally = helpers & ~rivals
    enemy = helpers & rivals
    donor = rotate(helpers)
    assert helpers[u[:, None], donor][helpers].all()

    def support(mask, target):
        access = mask & lines[u, :, target]
        error = angles[u, :, target]
        near = np.exp(-np.linalg.norm(pos[:, :, :3] - pos[u, target, None, :3], axis=2) / 600)
        wide = angles[u, target, :] > 50

        def score(e):
            weight = access * np.exp(-e / 16)
            return np.c_[weight.max(1), (weight * wide).max(1)]

        assert (mask[u[:, None], donor][mask]).all()
        return (
            np.c_[access.sum(1) / 4, (near * mask).max(1), (near * access).max(1)],
            score(error),
            score(error[u[:, None], donor]),
        )

    a = support(ally, best)
    b = support(enemy, actor)
    open_enemy = lines[u, actor, :] & enemy
    log, keys, clock = args[-7:-4]
    victims = []
    for i in np.flatnonzero(extra <= 192):
        lo, hi = np.searchsorted(log[:, 0], [keys[i], keys[i] + 1])
        _, tick, p, w, gun, kind, _ = log[lo:hi].T
        v = w[
            (tick == clock[i] + extra[i])
            & (p == actor[i])
            & (kind == 1)
            & (gun == 1)
            & (w >= 0)
            & (w < 10)
            & (w // 5 != actor[i] // 5)
        ]
        victims.append([best[i] in v, open_enemy[i, v].any(), len(v) > 1, ret[i] <= 192])
    data = np.array(victims)
    print("best, exposed other, ties, traded", data.sum(0), data[data[:, 3]].sum(0))
    exposed = np.c_[open_enemy.sum(1) / 4, (open_enemy * np.exp(-angles[u, actor, :] / 16)).max(1)]
    local = np.c_[base, exposed, a[0], b[0]]
    full = np.c_[local, a[1], b[1]]
    swap = np.c_[local, a[2], b[2]]
    print(
        "cover either side, changed", ((a[0][:, 0] + b[0][:, 0]) > 0).sum(), (np.abs(full - swap) > 1e-6).any(1).sum()
    )
    return dict(base=base, exposed=np.c_[base, exposed], local=local, full=full, swap=swap), ret, extra


def run():
    d, k, delay, _, (bank, ret, extra), _ = readout(exposure, geometry=True)
    np.testing.assert_array_equal(ret <= 64, delay <= 64)
    assert (extra <= 192).sum() == 168 and (ret <= 192).sum() == 375
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(d)))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            splits.append((tr, te))
        for task, delay in [("extra", extra), ("return", ret), ("win", None)]:
            y = delay <= 192 if delay is not None else d.win.to_numpy() == (k < 5)
            preds = {key: fit(x, y, None, s, masks=splits) for key, x in bank.items()}
            for name, p in preds.items():
                ref = {"swap": "full"}.get(name, "base")
                loss = (p - y) ** 2
                diff = loss - (preds[ref] - y) ** 2
                lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
                call = p >= 0.5
                right = call & y
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(d),
                        events=y.sum(),
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        expected=p[call].sum(),
                        hits=right.sum(),
                        early=sum(right & (delay >= 16)) if delay is not None else np.nan,
                        false20=20 * sum(call & ~y) / len(d),
                        lead=np.median(delay[right]) if delay is not None else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out[out.split == "series"].to_string(index=False))
    out.to_csv(OUT / "worldrelaycover16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
