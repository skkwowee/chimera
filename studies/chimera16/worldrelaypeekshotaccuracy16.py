"""Predict same-tick damage to the pre-shot crosshair candidate after a firing gap."""

import argparse

import numpy as np
import pandas as pd
from crocoiteonairraw16 import OFF, OUT, ROOT, development
from crocoiteonairray16 import FILE
from recoverfield16 import degrees
from worldrelaypeekjointfocus16 import logistic


def sample(*, motion=False, lead=1):
    meta = development()[0]
    parts = []
    offsets = {1: [-16, -8, -1], 8: [-32, -16, -8], 16: [-48, -32, -16]}[lead]
    earlier, span = map(int, np.diff(offsets))
    ix = np.searchsorted(OFF, offsets)
    np.testing.assert_array_equal(OFF[ix], offsets)
    for name in sorted((meta.series.astype(str) + "/" + meta.demo).unique()):
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            parts.append((f["r"], f["i"], f["t"], f["x"][:, ix]))
    key, i, t, poses = [np.concatenate(v) for v in zip(*parts)]
    pre, old, x = poses.transpose(1, 0, 2, 3)
    r = np.arange(len(i))
    valid = (x[:, :, 5] > 0) & (np.arange(10) // 5 != i[:, None] // 5)
    err = np.where(valid, degrees(x)[r, i], np.inf)
    j = err.argmin(1)
    keep = valid.any(1) & (x[r, i, 5] > 0) & (old[r, i, 5] > 0)
    with np.load(FILE) as f:
        for field, col in [("r", key), ("i", i), ("t", t)]:
            np.testing.assert_array_equal(f[field], col)
        k = np.flatnonzero(f["off"] == -lead).item()
        line = f["view"][r, k, i, j]
        smoke = f["veil"][r, k, i, j]
    with np.load(OUT / "popfire-local.npz") as f:
        q, tick, a, b, gun, kind, hp = f["events"].T
    good = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (a < 10) & (b >= 0) & (b < 10) & (a // 5 != b // 5)

    def match(cols, events):
        return pd.MultiIndex.from_arrays(cols).isin(pd.MultiIndex.from_arrays([v[good] for v in events]))

    hit = match([key, t, i, j], [q, tick, a, b])
    anyhit = match([key, t, i], [q, tick, a])
    print("shots,excluded", len(r), sum(~keep))
    d = meta.iloc[key].reset_index(drop=True)
    d = d.assign(
        error=err[r, j],
        distance=np.linalg.norm(x[r, i, :3] - x[r, j, :3], axis=1),
        speed=np.linalg.norm(x[r, i, :3] - old[r, i, :3], axis=1),
        scope=x[r, i, 10],
        key=key,
        shot_id=r,
        candidate=j,
        flash=x[r, i, 14],
        line=line,
        smoke=smoke,
        hit=hit,
        anyhit=anyhit,
    )
    if motion:
        keep &= (pre[r, i, 5] > 0) & (old[r, j, 5] > 0)
        print("complete history", keep.sum())

        def velocity(u, v, k, ticks):
            return (v[r, k, :2] - u[r, k, :2]) * 64 / ticks

        prior = velocity(pre, old, i, earlier)
        current = velocity(old, x, i, span)

        def norm(z):
            return np.linalg.norm(z, axis=1)

        def wrap(z):
            return (z + 180) % 360 - 180

        def offset(p):
            delta = p[r, j, :3] - p[r, i, :3]
            delta[:, 2] += 45 - 14 * p[r, j, 11] - (64 - 18 * p[r, i, 11])
            bearing = np.rad2deg(
                np.stack([np.arctan2(delta[:, 1], delta[:, 0]), -np.arctan2(delta[:, 2], norm(delta[:, :2]))], 1)
            )
            return wrap(bearing - p[r, i, 3:5])

        error = offset(x)
        change = wrap(error - offset(old)) / span
        yaw = wrap(x[r, i, 3:5] - old[r, i, 3:5]) / span
        d = d.assign(
            prior_speed=norm(prior),
            current_speed=norm(current),
            brake=norm(prior) - norm(current),
            target_speed=norm(velocity(old, x, j, span)),
            tracking=norm(change),
            rotation=norm(yaw),
            ahead=norm(wrap(error + lead * change)),
            reverse=norm(wrap(error - lead * change)),
            frozen=norm(wrap(error + lead * change + lead * yaw)),
            previous=degrees(old)[r, i, j],
        )
    return d.loc[keep].reset_index(drop=True)


def features(d, motion):
    wall = ~(d.line | d.smoke)
    blind = d.flash >= 0.1
    focus = np.exp(-d.error / 2)
    base = np.c_[
        np.ones(len(d)),
        focus,
        np.exp(-d.error / 8),
        np.exp(-d.error / 0.5),
        np.log1p(d.distance / 100),
        d.speed.clip(0, 40) / 25,
        d.scope,
        wall,
        focus * wall,
    ]
    designs = dict(base=base, utility=np.c_[base, d.smoke, blind, d.smoke * focus, blind * focus])
    if motion:
        base = designs["utility"]
        stop = np.c_[
            d.brake.clip(-250, 250) / 250,
            d.current_speed.clip(0, 250) / 250,
            d.target_speed.clip(0, 250) / 250,
            (d.current_speed < 80),
            focus * d.brake.clip(-250, 250) / 250,
        ]
        track = np.c_[np.exp(-d.previous / 4), np.exp(-d.tracking), np.exp(-d.rotation)]
        common = np.c_[base, stop, track]

        def extrapolate(error):
            return np.c_[common, np.exp(-error / 2), np.exp(-error / 0.5)]

        designs = dict(
            base=base,
            stop=np.c_[base, stop],
            track=np.c_[base, track],
            combined=common,
            forward=extrapolate(d.ahead),
            reverse=extrapolate(d.reverse),
            frozen=extrapolate(d.frozen),
        )
    return designs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion", action="store_true")
    motion = parser.parse_args().motion
    stem = "worldrelaypeekshotspeed16" if motion else "worldrelaypeekshotaccuracy16"
    d = sample(motion=motion)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    y = d.hit.to_numpy(copy=True)
    blind = d.flash >= 0.1
    wall = ~(d.line | d.smoke)
    groups = [
        ("all", d.error >= 0),
        ("clear", d.line & ~blind),
        ("smoke", d.smoke & ~blind),
        ("both", d.smoke & blind),
        ("flash", d.line & blind),
        ("wall", wall),
    ]
    if motion:
        groups = [
            groups[0],
            groups[1],
            ("braking", (d.brake >= 80) & (d.current_speed < 80)),
            ("slow", (d.prior_speed < 80) & (d.current_speed < 80)),
            ("fast", d.current_speed >= 80),
        ]
    counts = []
    for label, m in groups:
        for cap in [180, 5, 1]:
            sub = d[m & (d.error <= cap)]
            counts.append(
                dict(
                    group=label,
                    max_error=cap,
                    n=len(sub),
                    hit=sub.hit.sum(),
                    other=(sub.anyhit & ~sub.hit).sum(),
                    no_damage=(~sub.anyhit).sum(),
                )
            )
    table = pd.DataFrame(counts)
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
    print(table.to_string(index=False))
    designs = features(d, motion)
    matches = {}
    for label, m in groups:
        # Match within map and scope on alignment, range and displacement.
        pairs = []
        for _, g in d[m & (d.error <= 5)].groupby(["map", "scope"]):
            controls = g[~g.anyhit]
            if controls.empty:
                continue
            cols = ["error", "distance", "speed"]
            match_features = controls[cols].to_numpy()
            keys = controls.key.to_numpy()
            for h in g.index[g.hit]:
                cost = (((match_features - d.loc[h, cols].to_numpy(float)) / [0.5, 200, 10]) ** 2).sum(1)
                cost[keys == d.key.iloc[h]] = np.inf
                if cost.min() <= 1:
                    pairs.append((h, controls.index[cost.argmin()]))
        matches[label] = np.asarray(pairs, int).reshape(-1, 2).T
    contrasts = []
    rows = []
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {}
        for model, z in designs.items():
            p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
            loss = (p - y) ** 2
            losses[model] = loss
            if model == "base":
                ref = loss
            for label, m in groups:
                boot = np.bincount(s, (loss - ref) * m, minlength=size)[draws].sum(1) / np.bincount(
                    s, m, minlength=size
                )[draws].sum(1)
                pos, neg = matches[label]
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        group=label,
                        brier=loss[m].mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        observed=y[m].mean(),
                        forecast=p[m].mean(),
                        matched=len(pos),
                        correct_order=(p[pos] > p[neg]).sum(),
                        logloss=-np.log(np.where(y[m], p[m], 1 - p[m])).mean(),
                    )
                )
        if motion:
            for reference in ["combined", "reverse", "frozen"]:
                diff = losses["forward"] - losses[reference]
                boot = np.bincount(s, diff, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[draws].sum(1)
                contrasts.append(
                    dict(
                        split=name,
                        reference=reference,
                        delta=diff.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                    )
                )
    if motion:
        contrast = pd.DataFrame(contrasts)
        print(contrast.to_string(index=False))
        contrast.to_csv(OUT / f"{stem}_contrasts.csv", index=False)
    table = pd.DataFrame(rows)
    print(table[table.group == "all"].round(6).to_string(index=False))
    table.to_csv(OUT / f"{stem}_scores.csv", index=False)


if __name__ == "__main__":
    main()
