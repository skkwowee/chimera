"""Measure sampled lines of sight before delayed hits, keeping future poses out of forecasts."""

import numpy as np
import pandas as pd
from worldrelaypeekopeningreach16 import OUT, logistic, prepare, rays


def main():
    stem = "worldrelaypeekopeningtrace16"
    d, s, teams, pair, x, _, r, a, b, idx, stamp, late, quiet, sight, aim, basic, view, _, _ = prepare()
    eligible = quiet & ~sight
    hits = eligible & late
    assert hits.sum() == 71
    with np.load(OUT / "exactgrid-local.npz") as f:
        pos = pd.Index(f["r"]).get_indexer(d.key)
        assert (pos >= 0).all()
        np.testing.assert_array_equal(f["tick"][pos], d.tick)
        offsets = f["offsets"][6:10]
        np.testing.assert_array_equal(offsets, [0, 8, 16, 32])
        poses = f["x"][pos, 6:10]
        np.testing.assert_allclose(poses[:, 0], x)
        valid = f["remaining"][pos, None] >= offsets
        assert f["present"][pos, 6:10][valid].all()
    frame = d.iloc[np.repeat(r, 4)].reset_index(drop=True)
    wall, smoke = rays(frame, poses.reshape(-1, 10, 15), frame.age.to_numpy() + np.tile(offsets, len(d)) / 64)

    def pairs(field):
        return np.stack([field.reshape(len(d), 4, 10, 10)[idx, j, a, b] for j in range(4)], 2)

    blocked = ~pairs(wall)
    fog = pairs(smoke)
    flash = poses[idx, :, a, 14] >= 0.1
    alive = valid[:, None, :] & (poses[idx, :, a, 5] > 0) & (poses[idx, :, b, 5] > 0)
    line = alive & ~(blocked | fog | flash)
    np.testing.assert_array_equal(line[:, :, 0], sight)
    assert (line[:, :, 3] & hits).sum() == 30
    transient = line[:, :, 1:3].any(2) & ~line[:, :, 3]
    u, j = np.where(hits)
    src = a[u, j]
    dst = b[u, j]
    dt = stamp[u, j]
    with np.load(OUT / "refugegrid-local.npz") as f:
        keys = pd.MultiIndex.from_arrays([f[k] for k in ["r", "tick", "i", "j"]])
        match = keys.get_indexer(pd.MultiIndex.from_arrays([d.key.to_numpy()[u], d.tick.to_numpy()[u] + dt, src, dst]))
        found = match >= 0
        off = f["off"]
        ids = np.flatnonzero(np.isin(off, [-16, -8, -1]))
        np.testing.assert_array_equal(off[ids], [-16, -8, -1])
        pre = f["x"][match[found]][:, ids].reshape(-1, 10, 15)
    frame = d.iloc[np.repeat(u[found], 3)].reset_index(drop=True)
    t = dt[found, None] + off[ids]
    w, m = rays(frame, pre, frame.age.to_numpy() + t.ravel() / 64)
    h = np.repeat(src[found], 3)
    v = np.repeat(dst[found], 3)
    z = np.arange(len(pre))
    assert (pre[z, h, 5] > 0).all() and (pre[z, v, 5] > 0).all()
    prior = (w[z, h, v] & ~m[z, h, v] & (pre[z, h, 14] < 0.1)).reshape(-1, 3)
    counts = []
    for group, sel in [
        ("all", eligible),
        ("wall", blocked[:, :, 0]),
        ("smoke_only", ~blocked[:, :, 0] & fog[:, :, 0]),
        ("flash_only", ~blocked[:, :, 0] & ~fog[:, :, 0] & flash[:, :, 0]),
        ("transient", transient),
        ("at32", line[:, :, 3]),
        ("never_sampled", ~line.any(2)),
    ]:
        mask = sel & eligible
        sub = mask[u[found], j[found]]
        counts.append(
            dict(
                group=group,
                pairs=mask.sum(),
                hits=hits[mask].sum(),
                matched=sub.sum(),
                clear_last=prior[sub, -1].sum(),
                clear_any=prior[sub].any(1).sum(),
                clear_after32=(prior[sub] & (t[sub] > 32)).any(1).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
    base = np.concatenate([basic, view], 2)
    extra = np.stack([blocked[:, :, 0], fog[:, :, 0], flash[:, :, 0], fog[:, :, 0] * aim, flash[:, :, 0] * aim], 2)
    models = dict(
        base=base, reason=np.concatenate([base, extra], 2), swap=np.concatenate([base, np.roll(extra, 4, axis=1)], 2)
    )
    tasks = [("sampled", eligible & line.any(2)), ("late", hits)]
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "map":
                tr = ~np.isin(s, d.attrs["map_series"][f])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in tasks:
            for model, z in models.items():
                p = logistic(z, target, masks)
                p[~eligible] = 0
                loss = ((p - target) ** 2).mean(1)
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                j = p.argmax(1)
                top = np.argsort(-p[r, j])[:30]
                good = top[target[top, j[top]]]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top, j[top]].mean(),
                        top30=len(good),
                        false_calls=30 - len(good),
                        coverage=len(good) / target.sum(),
                        median_ms=np.median(stamp[good, j[good]]) * 1000 / 64
                        if len(good) and task == "late"
                        else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / f"{stem}_scores.csv", index=False)


if __name__ == "__main__":
    main()
