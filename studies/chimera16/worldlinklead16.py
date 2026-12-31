"""Minimum-lead competing kill forecasts. Development spectator only."""

import numpy as np
import pandas as pd
from worldlinkorder16 import OUT, degrees, fit, joint, rotate, run


def context(d, k, past, now, enemy, clear):
    n = len(d)
    recent = np.zeros((n, 10), bool)
    shots = np.zeros((n, 10))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for q, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        mask = (tick <= t) & (tick > t - 32) & (a >= 0) & (a < 10)
        damage = mask & (kind == 0) & (hp > 0) & (b >= 0) & (b < 10)
        recent[q, a[damage & (b == k[q])]] = True
        recent[q, b[damage & (a == k[q])]] = True
        fire = mask & (kind == 2) & (gun == 1)
        np.maximum.at(shots[q], a[fire], np.exp((tick[fire] - t) / 8))
    u, i = np.where(enemy)
    j = k[u]
    assert (past[u, i, 5] > 0).all() and (past[u, j, 5] > 0).all()
    nowaim = np.exp(-degrees(now) / 16)
    oldaim = np.exp(-degrees(past) / 16)
    engaged = recent.copy()
    engaged[u, i] |= (clear[u, i, j] & (nowaim[u, i, j] > 0.5)) | (clear[u, j, i] & (nowaim[u, j, i] > 0.5))

    def motion(a, b):
        v = (now[u, a, :2] - past[u, a, :2]).clip(-70, 70) / 64
        delta = now[u, b, :2] - now[u, a, :2]
        line = delta / np.linalg.norm(delta, axis=1).clip(1)[:, None]
        return np.c_[
            (v * line).sum(1), np.abs(v[:, 0] * line[:, 1] - v[:, 1] * line[:, 0]), nowaim[u, a, b] - oldaim[u, a, b]
        ]

    peer = rotate(enemy)[u, i]
    grid = np.full(enemy.shape, -1)
    grid[u, i] = np.arange(len(u))
    other = grid[u, peer]
    assert (other >= 0).all()
    moving = np.c_[motion(i, j), motion(j, i)]
    base = np.c_[recent[u, i], engaged[u, i], shots[u, i], shots[u, j]]
    return engaged, dict(static=base, motion=np.c_[base, moving], peer=np.c_[base, moving[other]])


def calls(p, target, lag, round, tick, engaged):
    best = p.argmax(1)
    conf = p.max(1)
    pos = len(np.unique(round[target < 20]))
    for cut in [0.1, 0.2, 0.3, "top200"]:
        # Top 200 is a retrospective equal-budget replay ranking only.
        if cut == "top200":
            idx = np.lexsort((tick, -conf, round))
            take = idx[np.unique(round[idx], return_index=True)[1]]
            take = take[np.argsort(-conf[take], kind="stable")[:200]]
        else:
            idx = np.flatnonzero(conf >= cut)
            idx = idx[np.lexsort((tick[idx], round[idx]))]
            take = idx[np.unique(round[idx], return_index=True)[1]]
        seen = engaged[take, best[take] % 10]
        for group, ix in [("all", take), ("engaged", take[seen]), ("other", take[~seen])]:
            good = ix[best[ix] == target[ix]]
            assert (lag[good] >= 32).all()
            yield dict(
                cut=cut,
                group=group,
                positive_rounds=pos,
                calls=len(ix),
                correct=len(good),
                false=len(ix) - len(good),
                expected=conf[ix].sum(),
                median_s=np.median(lag[good]) / 64 if len(good) else None,
            )


def study(d, k, past, now, enemy, r, s, z, y, lag, clear):
    n = len(d)
    engaged, extra = context(d, k, past, now, enemy, clear)
    target = np.where((y < 20) & (lag < 32), 20, y)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(rounds)[rounds]
    names = d.pair.str.split("|", regex=False)
    output = []
    alerts = []
    sel = s < 20
    u, i = r[sel], s[sel]
    # Append a second copy of each named edge for events before tick 32.
    # Slot 20 remains other death, slot 41 is the reference no-death class.
    clock_y = np.where(y == 21, 41, np.where((y < 20) & (lag < 32), y + 21, y))
    clock_r = np.r_[r, u]
    clock_s = np.r_[s, i + 21]
    clock_z = np.block([[z, np.zeros_like(z)], [z[sel], z[sel]]])
    assert np.isin(np.arange(len(y)) * 42 + clock_y, clock_r * 42 + clock_s).sum() == (y != 21).sum()
    observed = y[u] == i
    assert observed.sum() == (y < 20).sum()
    print("timely", (target < 20).sum(), flush=True)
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
            assert not np.intersect1d(ids[tr], ids[te]).size
            masks.append((tr, te))
        full = joint(z, r, s, y, masks, slots=21)[:, :20]
        direct = joint(z, r, s, target, masks, slots=21)[:, :20]
        clock = joint(clock_z, clock_r, clock_s, clock_y, masks, slots=41)[:, :20]
        bank = dict(direct=direct, clock=clock)
        scale = np.zeros(n)
        for tr, te in masks:
            scale[te] = (target[tr] < 20).sum() / (y[tr] < 20).sum()
        bank["scaled"] = full * scale[:, None]
        for name, v in dict(stage=np.empty((len(i) // 2, 0)), **extra).items():
            a = np.vstack([v, v])
            cond = fit(
                np.c_[z[sel], a, a * (i < 10)[:, None]],
                lag[u] >= 32,
                None,
                ids[u],
                masks=[(tr[u] & observed, te[u]) for tr, te in masks],
            )
            prob = np.zeros_like(full)
            prob[u, i] = full[u, i] * cond
            bank[name] = prob
        losses = {}
        for name, p in bank.items():
            assert np.isfinite(p).all() and (p.sum(1) <= 1 + 1e-8).all()
            q = np.c_[p, 1 - p.sum(1)]
            losses[name] = ((q - np.eye(21)[target.clip(max=20)]) ** 2).sum(1)
            alerts.extend(
                dict(split=split, model=name, **row)
                for row in calls(p, target, lag, rounds, d.trigger_tick.to_numpy(), engaged)
            )
        for name, ref in [
            ("stage", "scaled"),
            ("stage", "direct"),
            ("stage", "clock"),
            ("clock", "direct"),
            ("static", "stage"),
            ("motion", "static"),
            ("motion", "peer"),
            ("motion", "direct"),
            ("motion", "scaled"),
        ]:
            loss = losses[name]
            base = losses[ref]
            sums = np.bincount(ids, weights=weight * (loss - base))
            count = np.bincount(ids, weights=weight)
            low, high = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            output.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    n=n,
                    rounds=rounds.max() + 1,
                    brier=weight @ loss / weight.sum(),
                    reference=weight @ base / weight.sum(),
                    delta=weight @ (loss - base) / weight.sum(),
                    low=low,
                    high=high,
                )
            )
        print(split, flush=True)
    for tag, data in [("scores", output), ("calls", alerts)]:
        pd.DataFrame(data).to_csv(OUT / f"worldlinklead16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)
