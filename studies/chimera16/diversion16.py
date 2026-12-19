"""Offline spectator audit of a possible distraction pattern, development only.

After a quiet T half-second one noncarrier T fires (-95..-64 ticks).
Compare a quiet counterpart with no T fire from -127..-64. Project survivor
CT movement toward the actor's fixed pre-shot position. Compare speeds
over -2..-1.5s vs -1..0s. Require stable carrier and carrier moving away
in the response second. This conditions on behavior, not an actionable
prediction. Wrong-carrier test substitutes another T in the movement rule.
No inference of perception, intentional fakes or causal round effects.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.spatial import cKDTree


def norm(x):
    return np.linalg.norm(x, axis=-1)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :5, 0]
    stable = (c.sum(2) == 1).all(1) & (c == c[:, :1]).all((1, 2)) & (h[:, -1, 0, 13] == 0)
    owner = c[:, 0].argmax(1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -4, 5:, :5]
    keys = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    x = h[:, -4]
    alive = x[:, :5, 5] > 0
    lone = fire[:, 1, :5].sum(1) <= 1
    valid = stable & lone & ~fire[:, 0, :5].any(1) & (alive.sum(1) >= 3)
    r, i = np.where(
        valid[:, None] & alive & (owner[:, None] != np.arange(5)) & (fire[:, 1, :5] | ~fire[:, 1, :5].any(1)[:, None])
    )
    a = np.arange(len(r))
    loc = x[r, :, :3]
    source = loc[a, i]
    carry = owner[r]
    dist = norm(loc[:, :5] - source[:, None])
    prev = 2 * (loc - h[r, -5, :, :3])
    post = h[r, -1, :, :3] - h[r, -3, :, :3]
    speed = norm(prev[:, :5])
    cost = abs(dist - dist[a, carry, None]) / 400 + abs(speed - speed[a, carry, None]) / 100
    cost[~(h[r, -1, :5, 5] > 0)] = np.inf
    cost[a, i] = cost[a, carry] = np.inf
    wrong = cost.argmin(1)
    ct = h[r, -1, 5:, 5] > 0
    axis = source[:, None] - loc[:, 5:]
    gap = norm(axis)
    axis /= gap.clip(min=1)[..., None]

    def mean(v):
        return (v * ct).sum(1) / ct.sum(1).clip(min=1)

    earlier = mean((axis * prev[:, 5:]).sum(2))
    later = mean((axis * post[:, 5:]).sum(2))
    near = np.where(x[r, 5:, 5] > 0, gap, np.inf).min(1)
    z = pd.DataFrame(
        dict(
            r=r,
            rd=keys[r],
            map=d["map"].to_numpy()[r],
            split=np.where(r < n, "scored", "extra"),
            fire=fire[r, 1, i],
            near=near,
            seconds=d.seconds.to_numpy()[r],
            sight=seen[r, :, i].any(1),
            pre=earlier,
            post=later,
            net=later - earlier,
            approach=later >= 25,
            ct_speed=mean(norm(prev[:, 5:])),
            ct_fire=fire[r, 1, 5:].any(1),
            twin=d.win.to_numpy()[r],
        )
    )
    rows = []
    for name, slot in [("carrier", carry), ("wrong", wrong)]:
        direction = (loc[a, slot] - source) / dist[a, slot, None].clip(min=1)
        away = (direction * post[a, slot]).sum(1)
        z["prior_away"] = (direction * prev[a, slot]).sum(1)
        z["away"] = away
        z["separation"] = dist[a, slot]
        ok = ct.any(1) & (dist[a, slot] >= 600) & (away >= 50) & np.isfinite(cost.min(1))
        cols = ["near", "seconds", "separation", "prior_away", "away", "pre", "ct_speed"]
        for mode in ["geometry", "fight", "broad"]:
            by = ["map", "split", "sight"] + (["ct_fire"] if mode == "fight" else [])
            pairs = []
            used = set()
            for _, f in z[ok].groupby(by):
                l = f[f.fire]
                q = f[~f.fire]
                if l.empty or q.empty:
                    continue
                scale = [400, 30, 600, 100, 80, 40, 60]
                if mode == "broad":
                    scale = [700, 45, 900, 160, 125, 65, 90]
                u = l[cols].to_numpy() / scale
                v = q[cols].to_numpy() / scale
                links = cKDTree(u).sparse_distance_matrix(cKDTree(v), 1, p=np.inf, output_type="ndarray")
                left, right = links["i"], links["j"]
                for k in np.argsort(((u[left] - v[right]) ** 2).sum(1)):
                    p, b = l.index[left[k]], q.index[right[k]]
                    if keys[r[p]] == keys[r[b]] or r[p] in used or r[b] in used:
                        continue
                    pairs.append([p, b])
                    used.update([r[p], r[b]])
            for arm, ix in zip(["fire", "quiet"], np.array(pairs).T, strict=True):
                subset = z.loc[ix]
                for split in ["pooled", "scored", "extra"]:
                    f = subset if split == "pooled" else subset[subset.split == split]
                    rows.append(
                        dict(
                            actor=name,
                            mode=mode,
                            arm=arm,
                            split=split,
                            pairs=len(f),
                            **f[cols + ["post", "net", "approach", "ct_fire", "twin"]].mean().to_dict(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diversion.csv", index=False, float_format="%.6f")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
