"""Can the second nearest opponent punish a shooter while the nearest disengages?"""

import numpy as np
import pandas as pd
from forkmix16 import fit
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from social16 import peer_index


def design(d, h):
    live = h[:, -1, :, 5] > 0
    shots = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    r, j = np.where(live & shots[:, 2])
    idx = np.arange(5)[None] + 5 * (1 - j[:, None] // 5)
    rows = r[:, None]
    pos = h[r, -2, j, :3]
    gap = np.linalg.norm(h[rows, -2, idx, :3] - pos[:, None], axis=2)
    rank = np.argsort(np.where(live[rows, idx], gap, np.inf), axis=1)
    slots = np.take_along_axis(idx, rank, axis=1)
    keep = live[r, slots[:, 1]]
    r, j, slots = r[keep], j[keep], slots[keep]
    a, b = slots[:, :2].T
    assert (a != b).all()
    view = np.load(OUT / "pastview-local.npz")["possible"]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")

    def pair(i, target, stamp=-2):
        v = h[r, stamp, target, :3] - h[r, stamp, i, :3]
        dist = np.linalg.norm(v, axis=1)
        unit = v / dist.clip(min=1)[:, None]
        bearing = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        yaw = h[r, -4:, i, 3]
        err = abs((yaw - bearing[:, None] + 180) % 360 - 180)

        def movement(t):
            retreat = -np.sum((h[r, t, i, :3] - h[r, t - 1, i, :3]) * unit, axis=1) / 125
            turn = (err[:, t - 1] - err[:, t]) / 45
            return np.c_[retreat.clip(-1, 1), turn.clip(-1, 1), shots[r, t, i]]

        base = np.c_[
            np.exp(-dist / 800),
            err[:, -2] / 180,
            view[r, -3:, i, target],
            view[r, -3:, target, i],
            hit[r, -2:, i, target] > 0,
            hit[r, -2:, target, i] > 0,
        ]
        return base, movement(-1), movement(-3)

    x, p, oldp = pair(a, j)
    z, q, oldq = pair(b, j)
    k = peer_index(live)[r, j]
    alt = pair(b, k)[1]
    state = context(d, h)[0]
    base = np.c_[
        state[r],
        j // 5,
        h[r, -1, j, 5] / 100,
        h[r, -1, a, 5] / 100,
        h[r, -1, b, 5] / 100,
        x,
        z,
        shots[r, -1, j],
        shots[r, :2, j].any(1),
    ]

    def interaction(u, v):
        return np.c_[u[:, 0, None].clip(0) * v, u[:, 1, None] * v, u[:, 2, None] * v]

    single = np.c_[base, p, q]
    from competition16 import degrees

    aim = degrees(h[r, -1])[np.arange(len(r)), b, j]
    knd, clip, reload = np.load(OUT / "readystate-local.npy")[r, -1, b].T
    ready = (knd >= 4) & (clip > 0) & (reload == 0)
    lined = np.exp(-aim / 15) * ready
    strong = np.c_[single, oldp, oldq, lined, ready, lined * view[r, -1, b, j]]
    first, second = pair(a, j, -3)[2], pair(b, j, -3)[2]
    early = interaction(first, second)
    other = np.where(live[r, slots[:, 2]], slots[:, 2], b)
    third = pair(other, j, -3)[2]
    strong = np.c_[strong, first[:, :2], second[:, :2], third, other != b]

    fields = dict(
        frozen=np.c_[strong, early],
        substitute=np.c_[strong, interaction(first, third)],
        motion=np.c_[strong, early[:, [0, 1, 3, 4]]],
        shooting=np.c_[strong, early[:, [2, 5, 6, 7, 8]]],
        strong=strong,
        pre=np.c_[strong, interaction(oldp, oldq)],
        post=np.c_[strong, interaction(p, q)],
        combined=np.c_[strong, interaction(oldp, oldq), interaction(p, q)],
        base=base,
        single=single,
        cover=np.c_[single, interaction(p, q)],
        prior=np.c_[single, interaction(oldp, oldq)],
        alternate=np.c_[single, interaction(p, alt)],
    )
    ticks = np.load(OUT / "outcomes-local.npz")["damage"][r, b, j]
    return r, j, (ticks > 0) & (ticks <= 128), fields


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, j, y, x = design(d, h)
    sub = r < n
    f = dev.iloc[r[sub]].reset_index(drop=True)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        pred = {k: np.full(len(r), np.nan) for k in x}
        swing = np.full(len(r), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(r, tr)
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            for key, v in x.items():
                pred[key][b] = fit(v, y, a, b)
            win = abs(d.win.to_numpy()[r].astype(float) - j // 5)
            base = np.c_[x["base"], y]
            base[b, -1] = 1
            hi = fit(base, win, a, b)
            base[b, -1] = 0
            swing[b] = (hi - fit(base, win, a, b)) * np.where(j[b] < 5, 1, -1)
        assert np.isfinite(swing[sub]).all()
        for model, key in [("cover", k) for k in ("base", "single", "prior", "alternate")] + [
            ("strong", "single"),
            ("pre", "strong"),
            ("frozen", "strong"),
            ("frozen", "substitute"),
            ("motion", "strong"),
            ("shooting", "strong"),
            ("post", "strong"),
            ("combined", "pre"),
        ]:
            for task in ("damage", "win"):
                u, v = pred[key][sub], pred[model][sub]
                frame, target = f, y[sub].astype(float)
                if task == "win":
                    shift = np.bincount(r[sub], weights=(v - u) * swing[sub], minlength=n)
                    frame, target = dev, dev.win.to_numpy()
                    u, v = ref, (ref + 0.5 * shift).clip(0, 1)
                w = weights(frame)
                loss = (u - target) ** 2
                new = (v - target) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        control=key,
                        n=len(frame),
                        positive=target.sum(),
                        baseline=w @ loss,
                        brier=w @ new,
                        ece=score(v, target, w)["ece"],
                        **interval(frame, w, loss - new),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "cueassist.csv", index=False)


if __name__ == "__main__":
    main()
