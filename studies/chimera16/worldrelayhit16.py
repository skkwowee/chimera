"""CT teammate cover after a sampled T-to-CT sight break. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from refugegrid16 import OUT, development, read
from worldpreaim16 import degrees, fit, rays


def observations(*, race=False, reverse=False, project=None):
    z = read()
    ct = np.maximum(z["i"], z["j"])
    t = np.minimum(z["i"], z["j"])
    assert (ct >= 5).all() and (t < 5).all()
    # In the mirrored race ct denotes the focal T and t the opposing CT.
    assert race or not reverse
    if reverse:
        ct, t = t, ct
    home, away = (slice(0, 5), slice(5, 10)) if reverse else (slice(5, 10), slice(0, 5))
    old, now = [z["x"][:, z["off"] == h][:, 0] for h in (0, 32)]
    alive = now[:, :, 5] > 0
    ids = np.arange(len(ct))
    keep = (
        (z["remaining"] > 32)
        & (z["tick"] + 32 < z["plant"])
        & alive[ids, ct]
        & alive[ids, t]
        & (alive[:, home].sum(1) >= 3)
        & (alive[:, away].sum(1) >= 2)
        & ((old[:, :, 5] > 0) == alive).all(1)
    )
    keys = z["r"][keep]
    d = development()[0].iloc[keys].reset_index(drop=True)
    ct, t, old, now, alive, stamp, start, plant, end, shooter = [
        v[keep] for v in (ct, t, old, now, alive, z["tick"], z["start"], z["plant"], z["remaining"], z["i"])
    ]
    n = len(t)
    r = np.arange(n)
    before, after = [rays(d, x, (stamp - start + h) / 64) for h, x in [(0, old), (32, now)]]
    exposed = (before[0] & ~before[1])[r, t, ct] & (old[r, t, 14] < 0.1)
    broken = exposed & ~after[0][r, t, ct]
    open_now = exposed & after[0][r, t, ct] & ~after[1][r, t, ct] & (now[r, t, 14] < 0.1)
    helpers = alive & ((np.arange(10) >= 5) != reverse) & (np.arange(10) != ct[:, None])
    peer = rotate(helpers)
    assert (peer[helpers] != np.broadcast_to(np.arange(10), helpers.shape)[helpers]).all()
    other = rotate(alive)[r, t]
    assert (other != t).all()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    fire = np.zeros_like(alive, float)
    step = fire.copy()
    dealt = fire.copy()
    lead = np.full(n, 999)
    counter = lead.copy()
    exit_tick = np.minimum(plant - stamp - 32, end - 32 + 1)
    quiet = np.zeros(n, bool)
    lost = np.zeros(n, bool)
    for h, key in enumerate(keys):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, v, gun, kind, hp = log[lo:hi].T
        dt = tick - stamp[h] - 32
        recent = (dt > -32) & (dt <= 0) & (a >= 0) & (a < 10)
        hurt = (kind == 0) & (gun == 1) & (hp > 0) & (v == t[h])
        for out, mask in [(fire, (kind == 2) & (gun == 1)), (step, kind == 3), (dealt, hurt)]:
            ix = mask & recent
            np.maximum.at(out[h], a[ix], np.exp(dt[ix] / 16))
        valid = (dt > 0) & (dt <= 64) & (tick < plant[h]) & (dt <= end[h] - 32)
        death = (kind == 1) & valid
        stop = dt[death].min(initial=999)
        lost[h] = (death & (dt == stop) & (v == ct[h])).any()
        hit = valid & hurt & (dt <= stop) & (a >= 0) & (a < 10) & helpers[h, a.clip(0, 9)]
        lead[h] = dt[hit].min(initial=999)
        if race:
            back = (
                valid
                & (dt <= stop)
                & (kind == 0)
                & (gun == 1)
                & (hp > 0)
                & (a == t[h])
                & (v >= 0)
                & (v < 10)
                & helpers[h, v.clip(0, 9)]
            )
            counter[h] = dt[back].min(initial=999)
            exit_tick[h] = min(exit_tick[h], stop + 1)
        first = a[hit & (dt == lead[h])]
        quiet[h] = bool(first.size and (fire[h, first] == 0).all())

    def view(x, ray, dst):
        clear = ray[0] & ~ray[1] & (x[:, :, 14, None] < 0.1)
        return clear[r, :, dst], np.exp(-degrees(x)[r, :, dst] / 16)

    prev, prev_aim = view(old, before, t)
    line, aim = view(now, after, t)
    wrong, wrongaim = view(now, after, other)

    def peak(x):
        return (helpers * x).max(1)

    def features(line, aim):
        return np.c_[
            peak(line),
            peak(aim),
            peak(line * aim),
            peak(line * aim * fire),
            peak(line * aim * ~prev),
            peak(line * aim * prev),
        ]

    distance = np.linalg.norm(now[:, :, :3] - now[r, t, None, :3], axis=2)

    def team(s):
        return np.c_[alive[:, s].sum(1), now[:, s, 5].sum(1) / 100, now[:, s, 7].sum(1) / 5000]

    base = np.c_[
        np.ones(n),
        team(away),
        team(home),
        (stamp - start) / 6400,
        ct == shooter,
        now[r, ct, 5] / 100,
        now[r, t, 5] / 100,
        np.exp(-distance[r, ct] / 600),
        peak(np.exp(-distance / 600)),
        peak(prev),
        peak(prev * prev_aim),
        fire[r, t],
        fire[r, ct],
        peak(fire),
        peak(step),
        peak(dealt),
    ]
    opts = dict(
        base=base,
        cover=np.c_[base, features(line, aim)],
        wrong=np.c_[base, features(wrong, wrongaim)],
        swap=np.c_[base, features(line, aim[r[:, None], peer])],
    )
    if race:
        assert (helpers.sum(1) >= 2).all() and ((other // 5) == (t // 5)).all()
        mask = broken | open_now
        sub = d.loc[mask].copy()
        sub["source_row"] = np.flatnonzero(keep)[mask]
        sub["key"] = keys[mask]
        sub["stamp"] = stamp[mask]
        sub["broken"] = broken[mask]
        sub["focal_t"] = reverse
        sub["help_tick"] = lead[mask]
        sub["counter_tick"] = counter[mask]
        sub["exit_tick"] = exit_tick[mask]
        designs = {k: np.c_[x[mask], broken[mask], np.full(mask.sum(), reverse)] for k, x in opts.items()}
        if project is not None:
            past = z["x"][:, z["off"] == 16][:, 0][keep][mask]
            designs = project(sub, now[mask], past, helpers[mask], t[mask], line[mask], designs["cover"])
        return sub, designs
    return d, keys, stamp, broken, open_now, lead, lost, quiet, opts


def main():
    d, keys, stamp, broken, open_now, lead, lost, quiet, opts = observations()
    out = []
    calls = []
    for scope, mask in [("break", broken), ("open", open_now)]:
        sub = d.loc[mask].reset_index(drop=True)
        groups = np.unique(keys[mask], return_inverse=True)[1]
        wt = 1 / np.bincount(groups)[groups]
        series = np.unique(sub.series, return_inverse=True)[1]
        sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
        den = np.bincount(series, weights=wt)[sample].sum(1)
        names = sub.pair.str.split("|", regex=False)
        print(
            scope,
            mask.sum(),
            groups.max() + 1,
            (lead[mask] <= 64).sum(),
            lost[mask].sum(),
            opts["cover"][mask, -6].sum(),
            quiet[mask].sum(),
            flush=True,
        )
        for split, fold in [
            ("series", series % 5),
            ("maps", np.unique(sub["map"], return_inverse=True)[1]),
            ("teams", np.unique(sub.pair, return_inverse=True)[1]),
        ]:
            masks = []
            for val in np.unique(fold):
                te = fold == val
                tr = ~np.isin(series, series[te])
                if split == "teams":
                    tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
                masks.append((tr, te))
            for task, y in [("help", lead[mask] <= 64), ("lost", lost[mask]), ("winner", 1 - sub.win.to_numpy())]:
                pred = {
                    name: fit(x[mask], y.astype(float), None, series, masks=masks, sample_weight=wt)
                    for name, x in opts.items()
                }
                loss = (pred["cover"] - y) ** 2
                for name in ["base", "wrong", "swap"]:
                    ref = (pred[name] - y) ** 2
                    delta = np.bincount(series, weights=wt * (loss - ref))
                    low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                    out.append(
                        dict(
                            scope=scope,
                            split=split,
                            task=task,
                            model="cover",
                            ref=name,
                            n=len(y),
                            positive=y.sum(),
                            brier=np.average(loss, weights=wt),
                            reference=np.average(ref, weights=wt),
                            delta=np.average(loss - ref, weights=wt),
                            low=low,
                            high=high,
                        )
                    )
                if task == "help":
                    for name, prob in pred.items():
                        order = np.argsort(stamp[mask], kind="stable")
                        sel = order[prob[order] >= 0.2]
                        sel = sel[np.unique(groups[sel], return_index=True)[1]]
                        hits = sel[y[sel]]
                        calls.append(
                            dict(
                                scope=scope,
                                split=split,
                                model=name,
                                alerts=len(sel),
                                correct=len(hits),
                                errors=len(sel) - len(hits),
                                expected=prob[sel].sum(),
                                positive_rounds=len(np.unique(groups[y])),
                                median_seconds=np.median(lead[mask][hits]) / 64 if len(hits) else np.nan,
                            )
                        )
    pd.DataFrame(out).to_csv(OUT / "worldrelayhit16_scores.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "worldrelayhit16_calls.csv", index=False)


if __name__ == "__main__":
    main()
