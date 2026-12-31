"""Before first opposing gun damage, does CT withdrawal into support predict survival?"""

import numpy as np
import pandas as pd
from worldpreaim16 import fit
from worldsoloclock16 import OUT, degrees, main


def study(z, meta, keep, d, design, live, rounds, first, log, sight, f, projected):
    key, t, a, b, gun, kind, hp = log.T
    hurt = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
    earliest = np.full(max(key.max(), z["r"].max()) + 1, 2**60, dtype=np.int64)
    np.minimum.at(earliest, key[hurt], t[hurt])
    q = np.flatnonzero(live.all(1) & (earliest[z["r"][keep]] > z["tick"][keep]))
    rows = np.where(keep)[0][q]
    old, now = z["x"][rows, 1], z["x"][rows, -1]
    d = d.iloc[q].reset_index(drop=True)
    n = len(d)
    r = np.arange(n)

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    pos = old[:, :, :3]
    distance = norm(pos[:, :, None] - pos[:, None])
    ix = distance[:, 5:, :5].reshape(n, -1).argmin(1)
    ct = 5 + ix // 5
    enemy = ix % 5
    helper = (np.arange(10) >= 5) & (np.arange(10) != ct[:, None])
    near = distance[r, ct, enemy]
    prev = z["wall"][rows, 0] & ~z["screen"][rows, 0]
    aim = np.exp(-degrees(old) / 16)
    line = sight[q]
    move = now[:, :, :3] - pos
    speed = norm(move)

    def away(v):
        return ((norm(pos[r, ct] + v - pos[r, enemy]) - near) / 100).clip(-1.5, 1.5)

    def toward(v):
        return ((distance[r, ct] - norm(pos[r, ct, None] + v[:, None] - pos)) / 100).clip(-1.5, 1.5)

    def cover(target):
        direct = line[r, :, target] * f[q][r, :, target]
        future = projected[q, 1][r, :, target] * f[q][r, :, target]
        return np.maximum(direct, future) * helper

    def peak(x):
        return x.max(1)

    support = cover(enemy)
    other = cover((enemy + 1) % 5)
    motion = move[r, ct]
    partner = 5 + (ct - 5 + 1) % 5
    baseline = np.c_[
        design["motion"][keep.sum() :][q],
        np.exp(-near / 600),
        prev[r, ct, enemy],
        prev[r, enemy, ct],
        aim[r, ct, enemy],
        aim[r, enemy, ct],
        line[r, ct, enemy],
        line[r, enemy, ct],
        f[q][r, ct, enemy],
        f[q][r, enemy, ct],
        speed[r, ct] / 100,
        speed[r, enemy] / 100,
        peak(helper * np.exp(-distance[r, ct] / 600)),
        peak(helper * prev[r, :, enemy] * aim[r, :, enemy]),
        peak(support),
    ]

    def withdrawal(v, s):
        retreat = away(v).clip(min=0)
        approach = toward(v).clip(min=0)
        return np.c_[retreat, peak(approach * helper), retreat * peak(s), retreat * peak(s * approach)]

    opts = {"team": design["motion"][keep.sum() :][q], "pair": baseline}
    for name, v, s in [
        ("withdraw", motion, support),
        ("reverse", -motion, support),
        ("peer", move[r, partner], support),
        ("wrong", motion, other),
    ]:
        opts[name] = np.c_[baseline, withdrawal(v, s)]
    opts["direction"] = opts["withdraw"][:, :-2]
    # Move a dummy target to the defender's previous position for teammate sight probes only.
    from estuarygrid16 import flash
    from recoverfield16 import rays

    dummy = now.copy()
    dummy[:, 0] = old[r, ct]
    wall, fog = rays(d, dummy, d.seconds.to_numpy())
    ready = wall[:, :, 0] & ~fog[:, :, 0] & ~flash(z)[rows] & helper
    lane = ready * np.exp(-degrees(dummy)[:, :, 0] / 16)
    print("prior spot covered while withdrawing", ((away(motion) > 0.25) & (peak(lane) > 0.1)).sum(), flush=True)
    opts["spot"] = np.c_[opts["direction"], peak(lane)]
    for name, v in [("fallback", motion), ("backwards", -motion)]:
        opts[name] = np.c_[opts["spot"], withdrawal(v, lane)[:, 2:]]
    dt = z["died"][rows]
    lag = dt.min(1)
    before = (lag <= 192) & (lag < meta["delay"][rows] * 64) & (lag <= z["remaining"][rows])
    unique = before & ((dt == lag[:, None]).sum(1) == 1)
    victim = dt.argmin(1)
    tasks = {
        "anchor": unique & (victim == ct),
        "ct_first": unique & (victim >= 5),
        "t_first": unique & (victim < 5),
        "ct_win": 1 - d.win.to_numpy(),
    }
    grouped = rounds[q]
    wt = 1 / np.bincount(grouped)[grouped]
    ids = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    den = np.bincount(ids, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    print(
        "clocks,rounds,ties,away25,covered",
        n,
        len(np.unique(grouped)),
        (before & ~unique).sum(),
        (away(motion) > 0.25).sum(),
        ((away(motion) > 0.25) & (peak(support) > 0.1)).sum(),
        {k: v.sum() for k, v in tasks.items()},
        flush=True,
    )
    out = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in tasks.items():
            pred = {k: fit(x, target.astype(float), None, ids, masks=masks, sample_weight=wt) for k, x in opts.items()}
            for a, b in [
                ("spot", "direction"),
                ("fallback", "spot"),
                ("fallback", "backwards"),
                ("pair", "team"),
                ("direction", "pair"),
                ("withdraw", "direction"),
                ("withdraw", "pair"),
                ("withdraw", "reverse"),
                ("withdraw", "peer"),
                ("withdraw", "wrong"),
            ]:
                loss = (pred[a] - target) ** 2
                ref = (pred[b] - target) ** 2
                diff = np.bincount(ids, weights=wt * (loss - ref))
                lo, hi = np.quantile(diff[sample].sum(1) / den, [0.025, 0.975])
                out.append(
                    dict(
                        split=split,
                        task=task,
                        model=a,
                        ref=b,
                        n=n,
                        positive=target.sum(),
                        brier=np.average(loss, weights=wt),
                        reference=np.average(ref, weights=wt),
                        delta=np.average(loss - ref, weights=wt),
                        low=lo,
                        high=hi,
                    )
                )
            if task == "anchor":
                for name, prob in pred.items():
                    # Earliest threshold crossing per round.
                    order = np.argsort(z["tick"][rows])
                    sel = order[prob[order] >= 0.1]
                    sel = sel[np.unique(grouped[sel], return_index=True)[1]]
                    hit = sel[target[sel]]
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            alerts=len(sel),
                            correct=len(hit),
                            errors=len(sel) - len(hit),
                            expected=prob[sel].sum(),
                            positive_rounds=len(np.unique(grouped[target])),
                            median_seconds=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                        )
                    )
        print(split, flush=True)
    pd.DataFrame(out).to_csv(OUT / "worldwithdraw16_scores.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "worldwithdraw16_calls.csv", index=False)


if __name__ == "__main__":
    main(extension=study, all_sizes=True)
