"""Next unique enemy firearm HP interaction within 2 s of each cutoff.

Match two living opponents of the same listener at the same cutoff.
Use latest recorded step in each 32-tick bin, with interpolated 8 Hz
listener position and nominal radius. No claim of actual reception.
Tied first opponents count for neither. No conditioning on a future duel.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    sound = np.load(OUT / "demosound-local.npz")
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")["possible"]
    fire = np.load(OUT / "fireclock-local.npz")["age"]
    live = pose[:, -1, :, 5] > 0
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    valid = live[:, :, None] & live[:, None] & rival & sound["available"][:, None, None]
    steps = sound["events"][:, -2:, :, 1]
    possible = (steps[..., 0] > 0).any(1)
    has = (valid & possible[:, None]).any(2)
    r, i, j = np.where(valid & has[:, :, None])
    s = steps[r, :, j]
    delay = s[..., 1].astype(int) + [32, 0]
    t = 16 - delay // 8
    a = pose[r[:, None], t, i[:, None], :3]
    b = pose[r[:, None], t - 1, i[:, None], :3]
    listener = a + (b - a) * ((delay % 8) / 8)[..., None]
    inside = (s[..., 0] > 0) & (np.linalg.norm(listener - s[..., 3:], axis=2) <= s[..., 2])
    diff = pose[r, -1, j, :3] - pose[r, -1, i, :3]
    dist = np.linalg.norm(diff, axis=1)
    prev = np.linalg.norm(pose[r, -5, j, :3] - pose[r, -5, i, :3], axis=1)
    angle = np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0]))
    err = abs((angle - pose[r, -1, i, 3] + 180) % 360 - 180)
    x = pose[r, :, j, :2]
    lag = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    gun = np.where((lag > 0) & (lag <= 128), lag, 999)
    first = np.minimum(gun, gun.transpose(0, 2, 1))
    best = first.min(2)
    unique = (best <= 128) & ((first == best[..., None]).sum(2) == 1)
    chosen = unique[r, i] & (first[r, i, j] == best[r, i])
    return pd.DataFrame(
        dict(
            event=r * 10 + i,
            series=d.series.to_numpy()[r],
            scored=r < len(scored),
            step=possible[r, j],
            reach=inside.any(1),
            recent=inside[:, 1],
            visible=view[r, -1, i, j],
            reverse=view[r, -1, j, i],
            seen=view[r, -3:-1, i, j].any(1),
            seen_by=view[r, -3:-1, j, i].any(1),
            fired=(fire[r, j] >= 0) & (fire[r, j] < 64),
            speed=np.linalg.norm(x[:, -1] - x[:, -5], axis=1) * 2,
            prior=np.linalg.norm(x[:, -5] - x[:, -9], axis=1) * 2,
            baseline=np.linalg.norm(x[:, -9] - x[:, -13], axis=1) * 2,
            angle=err,
            dist=dist,
            closing=2 * (prev - dist),
            chosen=chosen,
            dealt=chosen & (gun[r, i, j] == best[r, i]),
            taken=chosen & (gun[r, j, i] == best[r, i]),
            any_duel=unique[r, i],
            tie=(best[r, i] <= 128) & ~unique[r, i],
        )
    )


def match(f, mode):
    source = f.reach if mode != "outside" else f.step & ~f.reach
    keys = ["event", "visible", "reverse", "seen", "seen_by", "fired"]
    left = f.loc[source, keys].reset_index()
    right = f.loc[~f.step, keys].reset_index()
    links = left.merge(right, on=keys)
    a, b = links.index_x.to_numpy(), links.index_y.to_numpy()
    scales = dict(dist=180, angle=25, baseline=80)
    if mode != "baseline":
        scales.update(speed=60, prior=75)
    if mode == "strict":
        scales.update(dist=100, closing=80, speed=40, prior=50)
    cost = np.zeros(len(a))
    keep = np.ones(len(a), bool)
    for col, bound in scales.items():
        v = f[col].to_numpy()
        delta = abs(v[a] - v[b]) / bound
        keep &= delta <= 1
        cost += delta
    links["cost"] = cost
    result = links[keep].sort_values("cost").drop_duplicates("event")
    return f.loc[result.index_x].reset_index(drop=True), f.loc[result.index_y].reset_index(drop=True)


def main():
    f = observations()
    rows = []
    for mode in ["baseline", "speed", "strict", "outside"]:
        a, b = match(f, mode)
        for scope, mask in dict(
            all=a.dist >= 0,
            scored=a.scored,
            extra=~a.scored,
            recent=a.recent,
            hidden=~(a.visible | a.reverse | a.seen | a.seen_by),
            near=a.dist <= 900,
        ).items():
            p, q = a[mask], b[mask]
            if not len(p):
                continue
            assert (p.event == q.event).all() and not (p.chosen & q.chosen).any()
            delta = p.chosen.astype(int) - q.chosen.astype(int)
            by = delta.groupby(p.series).agg(["sum", "size"]).to_numpy()
            ids = np.random.default_rng(16).integers(len(by), size=(3000, len(by)))
            num, den = by[ids].sum(1).T
            lo, hi = np.quantile(num / den, [0.025, 0.975])
            row = dict(
                mode=mode,
                scope=scope,
                pairs=len(p),
                series=len(by),
                any_duel=p.any_duel.sum(),
                ties=p.tie.sum(),
                steps=p.chosen.sum(),
                quiet=q.chosen.sum(),
                delta=delta.mean(),
                lower=lo,
                upper=hi,
                positive=(by[:, 0] > 0).sum(),
            )
            for name, g in [("step", p), ("quiet", q)]:
                for col in ["dist", "baseline", "prior", "speed", "angle", "closing", "dealt", "taken"]:
                    row[name + "_" + col] = g[col].mean()
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mutualstep.csv", index=False)
    print(out.iloc[:, :12].round(4).to_string(index=False))
    print(out[out.scope == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
