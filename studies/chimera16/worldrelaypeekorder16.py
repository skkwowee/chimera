"""40 directed next gun kills plus one fallback at observed opening death."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees
from worldrelaychoice16 import choice
from worldrelaypeekcost16 import OUT, cohort, reach


def inputs(*, resources=False):
    d, lead, _, designs, s, teams, pair, r, change = cohort(details=True, geometry=lambda *args: args)
    x, visible, angle, friends, m = designs["geometry"]
    n = len(d)
    live = friends | m
    cost = np.full(visible.shape, np.inf)

    def collect(row, i, j, side, shift, ok):
        cost[row, i, j] = np.minimum(cost[row, i, j], np.where(ok, abs(shift), np.inf))

    reach(d, x, visible, angle, friends, m, collect=collect)
    possible = (friends[:, :, None] & m[:, None, :]) | (m[:, :, None] & friends[:, None, :])
    assert (possible.sum((1, 2)) == 40).all()
    row, i, j = [v.reshape(n, 40) for v in np.where(possible)]
    target = np.full(n, 40)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u in np.flatnonzero((lead <= 192) & (change != 0)):
        key = d.key.iloc[u]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, b, gun, evt, _ = log[lo:hi].T
        (h,) = np.flatnonzero((evt == 1) & (stamp == d.tick.iloc[u] + lead[u]))
        if gun[h] == 1 and 0 <= a[h] < 10 and 0 <= b[h] < 10 and a[h] // 5 != b[h] // 5:
            match = np.flatnonzero((i[u] == a[h]) & (j[u] == b[h]))
            if len(match):
                (target[u],) = match
    print(
        "events, simultaneous, excluded",
        sum(target < 40),
        sum((lead <= 192) & (change == 0)),
        sum((lead <= 192) & (change != 0) & (target == 40)),
    )
    peer = rotate(live)
    wrong = x.copy()
    wrong[:, :, 3:8] = x[np.arange(n)[:, None], peer, 3:8]
    dist = np.linalg.norm(x[row, i, :3] - x[row, j, :3], axis=2)
    k = d.k.to_numpy()[:, None]

    def design(pose, theta, move):
        a, b = np.exp(-theta[row, i, j] / 20), np.exp(-theta[row, j, i] / 20)
        v, w = visible[row, i, j], visible[row, j, i]
        cols = [np.ones_like(a), i < 5, i == k, j == k, np.exp(-dist / 600), a, b, v, w, a * v, b * w]
        for slot in [i, j]:
            cols.extend([pose[row, slot, h] / scale for h, scale in [(5, 100), (6, 100), (7, 5000)]])
        if move:
            f, g = np.exp(-cost[row, i, j] / 100), np.exp(-cost[row, j, i] / 100)
            cols.extend([f, g, f * a, g * b])
        cols.extend([np.broadcast_to(d.age.to_numpy()[:, None] / 100, a.shape), friends[row, i]])
        return np.pad(np.stack(cols, 2), ((0, 0), (0, 1), (0, 0)))

    features = dict(
        current=design(x, angle, False), access=design(x, angle, True), swap=design(wrong, degrees(wrong), True)
    )
    if resources:
        return d, lead, s, teams, pair, target, features, i, j, np.c_[designs["pool"], r]
    return d, lead, s, teams, pair, target, features, i, j


def run():
    d, lead, s, teams, pair, y, features, i, j = inputs()
    n = len(y)
    truth = np.eye(41)[y]
    event = y < 40
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    calls = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        losses = {}
        for key, z in features.items():
            prob = choice(z, y, np.ones(n), masks)
            joint = prob[:, :40]
            p = joint.sum(1)
            cond = joint / p[:, None]
            losses[key] = dict(
                joint=((prob - truth) ** 2).sum(1),
                event=(p - event) ** 2,
                identity=((cond - truth[:, :40]) ** 2).sum(1),
            )
            for cut in [0, 0.1, 0.2, 0.3, 0.5]:
                conf = joint.max(1)
                alert = conf >= cut
                hit = alert & (joint.argmax(1) == y)
                calls.append(
                    dict(
                        split=split,
                        model=key,
                        cut=cut,
                        n=n,
                        events=event.sum(),
                        calls=alert.sum(),
                        hits=hit.sum(),
                        expected=conf[alert].sum(),
                        false=sum(alert & ~hit),
                        lead16=sum(hit & (lead >= 16)),
                        lead64=sum(hit & (lead >= 64)),
                    )
                )
        for task, err in losses["access"].items():
            keep = event if task == "identity" else np.ones(n, bool)
            for ref in ["current", "swap"]:
                delta = err - losses[ref][task]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=keep.sum(),
                        brier=err[keep].mean(),
                        baseline=losses[ref][task][keep].mean(),
                        delta=delta[keep].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    for name, records in [("scores", rows), ("calls", calls)]:
        df = pd.DataFrame(records)
        print(df.query("split=='series'").to_string(index=False))
        df.to_csv(OUT / f"worldrelaypeekorder16_{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
