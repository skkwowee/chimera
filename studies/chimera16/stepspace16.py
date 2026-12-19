"""Same-step spacing between a listener and another live teammate.

Pulse survivor pairs. Inside listener blocked at onset and preceding
snapshot; control listener outside nominal radius with blocked rays at
preceding snapshot (onset blocking unavailable outside). Use closest
third teammate to pair midpoint at onset. Half-second spacing gains are
positive for spreading. One pair per event selected on pre-motion and
geometry only. All three survive through response. Neither actual sound
receipt nor causal interpretation is supported.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    core = np.load(OUT / "pulsefeatures-local.npz")["core"]
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    parts = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as cache:
            p = cache["pose"]
            onset = cache["onset"]
        u, j = np.where(onset[..., 0] > 0)
        r = ix[u]
        lag = onset[u, j, 0].astype(int)
        assert ((lag > 32) & (lag <= 128)).all()
        k = 7 - lag // 32
        e = (1 - j[:, None] // 5) * 5 + np.arange(5)
        code = e * 5 + j[:, None] % 5
        flags = core[r[:, None], code]
        blocked = ~rays[r, k, :, j].any(-1)
        eligible = (flags[..., 0] > 0) & np.take_along_axis(blocked, e, axis=1)
        inside = eligible & (flags[..., 2] > 0)
        outside = eligible & (flags[..., 1] == 0)
        a, b, c = np.where(inside[:, :, None] & outside[:, None, :])
        if not len(a):
            continue
        i = e[a, b]
        o = e[a, c]
        pose = p[u[a], j[a]]
        loc = pose[:, :, :, 1:4][:, [0, 1, 3]]
        row = np.arange(len(a))
        point = onset[u[a], j[a], 2:]
        radius = onset[u[a], j[a], 1]

        def norm(v):
            return np.linalg.norm(v, axis=-1)

        left = loc[row, :, i]
        right = loc[row, :, o]
        d1 = norm(point - left[:, 1])
        d2 = norm(point - right[:, 1])
        assert ((d1 <= radius) & (d2 > radius)).all()
        mid = (left[:, 1] + right[:, 1]) / 2
        slots = np.arange(10)
        third = (slots // 5 == i[:, None] // 5) & (slots != i[:, None]) & (slots != o[:, None]) & (pose[:, 1, :, 0] > 0)
        h = np.where(third, norm(loc[:, 1] - mid[:, None]), np.inf).argmin(1)
        anchor = loc[row, :, h]
        use = third.any(1) & (pose[row, 3, h, 0] > 0)
        for role, x in [("inside", left), ("outside", right)]:
            spacing = norm(x - anchor)
            pre, post = np.diff(spacing, axis=1).T
            axis = (anchor[:, 1] - x[:, 1]) / spacing[:, 1, None].clip(min=1)
            push = -(np.diff(x, axis=1) * axis[:, None]).sum(2)
            parts.append(
                pd.DataFrame(
                    dict(
                        event=r[a] * 10 + j[a],
                        pair=np.arange(len(a)) + ix.min() * 1000,
                        role=role,
                        side=i // 5,
                        r=r[a],
                        band=np.maximum(radius - d1, d2 - radius),
                        gap=spacing[:, 1],
                        move=norm(x[:, 1] - x[:, 0]),
                        pre=pre,
                        post=post,
                        net=post - pre,
                        push_pre=push[:, 0],
                        push_post=push[:, 1],
                        spread=post >= 25,
                    )
                )[use]
            )
    df = pd.concat(parts, ignore_index=True)
    x = df[df.role == "inside"].reset_index(drop=True)
    y = df[df.role == "outside"].reset_index(drop=True)
    assert x.event.equals(y.event) and x.pair.equals(y.pair)
    cost = (x[["gap", "move", "pre"]] - y[["gap", "move", "pre"]]).abs() / [300, 40, 40]
    rows = []
    for name, mask in [
        ("all", x.band >= 0),
        ("matched", cost.max(axis=1) <= 1),
        ("near", (cost.max(axis=1) <= 1) & (x.band <= 300)),
        ("push", (cost.max(axis=1) <= 1) & ((x.push_pre - y.push_pre).abs() <= 15)),
        ("push_near", (cost.max(axis=1) <= 1) & ((x.push_pre - y.push_pre).abs() <= 15) & (x.band <= 300)),
    ]:
        take = cost.sum(axis=1)[mask].sort_values().index
        a = x.loc[take].drop_duplicates("event").index
        for split, g in [
            ("pooled", x.r >= 0),
            ("scored", x.r < n),
            ("extra", x.r >= n),
            ("T", x.side == 0),
            ("CT", x.side == 1),
        ]:
            for frame in [x, y]:
                sub = frame.loc[a[g.loc[a]]]
                if not len(sub):
                    continue
                rows.append(
                    dict(
                        scope=name,
                        split=split,
                        arm=sub.role.iloc[0],
                        events=len(sub),
                        **sub[["gap", "move", "pre", "post", "net", "push_pre", "push_post", "spread"]]
                        .mean()
                        .to_dict(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stepspace.csv", index=False, float_format="%.6f")
    print(out[(out.scope == "matched") | (out.split == "pooled")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
