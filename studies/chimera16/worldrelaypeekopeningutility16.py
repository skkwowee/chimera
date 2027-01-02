"""Test continuous smoke chord length and flash history at fixed opening geometry."""

import numpy as np
import pandas as pd
from worldrelaypeekopeningbody16 import body
from worldrelaypeekopeningreach16 import OUT, logistic, prepare, rays


def main():
    stem = "worldrelaypeekopeningutility16"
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
    with np.load(OUT / "exactgrid-local.npz") as f:
        np.testing.assert_array_equal(f["offsets"][2:7], [-32, -16, -8, -1, 0])
        prev = f["x"][pos, 2:7]
        present = f["present"][pos, 2:7]
    valid_hist = (present[idx, :, a] & (prev[idx, :, a, 5] > 0)).all(2)
    duration = prev[idx, :, a, 14]
    active = duration >= 0.1
    onset = ~active[:, :, :-1] & active[:, :, 1:]
    recent = onset.any(2) & valid_hist & active[:, :, -1]
    stable = valid_hist & active.all(2) & (np.ptp(duration, axis=2) < 1e-4)
    depth = body(d, x, a, b, d.age.to_numpy(), depth_only=True)
    length = depth[:, :, 0]
    np.testing.assert_array_equal(length > 0, fog[:, :, 0])
    unobstructed = ~blocked[:, :, 0]
    smoke = unobstructed & fog[:, :, 0]
    blind = unobstructed & ~fog[:, :, 0] & flash[:, :, 0]
    sampled = eligible & line.any(2)
    counts = []
    for name, m in [
        ("smoke", smoke),
        ("shallow", smoke & (length < 100)),
        ("deep", smoke & (length >= 100)),
        ("flash", blind),
        ("recent", blind & recent),
        ("stable", blind & stable),
    ]:
        sel = m & eligible
        counts.append(dict(group=name, n=sel.sum(), sampled=sampled[sel].sum(), hits=hits[sel].sum()))
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / f"{stem}_counts.csv", index=False)
    # Match utility-screened positives to no-hit pairs from different rounds.
    dist = np.linalg.norm(x[idx, a, :3] - x[idx, b, :3], axis=2)
    err = -20 * np.log(aim.clip(min=1e-10))
    matches = []
    for group in (smoke, blind):
        for u, j in zip(*np.where(group & hits)):
            candidate = (
                group
                & eligible
                & (stamp == 999)
                & (r[:, None] != u)
                & (d["map"].to_numpy()[:, None] == d["map"].iloc[u])
            )
            cost = ((dist - dist[u, j]) / 250) ** 2 + ((err - err[u, j]) / 15) ** 2
            if np.any(candidate & (cost <= 1)):
                v, k = np.unravel_index(np.argmin(np.where(candidate, cost, np.inf)), cost.shape)
                matches.append((u, j, v, k))
    print("matched", len(matches))
    ix, jx, iy, jy = np.asarray(matches, int).reshape(-1, 4).T
    base = np.concatenate([basic, view], 2)
    extra = np.stack([blocked[:, :, 0], fog[:, :, 0], flash[:, :, 0], fog[:, :, 0] * aim, flash[:, :, 0] * aim], 2)
    base = np.concatenate([base, extra], 2)
    chord = np.stack([length / 288, depth.min(2) / 288, length * aim / 288], 2)
    history = np.stack([duration[:, :, -1].clip(0, 5) / 5, recent, stable], 2)
    both = np.concatenate([chord, history], 2)
    models = dict(
        base=base,
        **{
            key: np.concatenate([base, val], 2)
            for key, val in [("chord", chord), ("flash", history), ("both", both), ("swap", np.roll(both, 4, axis=1))]
        },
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
                        matched=len(matches) if task == "late" else 0,
                        ranked_above=int((p[ix, jx] > p[iy, jy]).sum()) if task == "late" else None,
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
