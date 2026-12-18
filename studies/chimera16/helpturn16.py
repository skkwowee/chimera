"""Following a teammate firearm hit, compare an observer's yaw and movement
to the shooter vs a matched enemy at the same moment. Fixed bearings and
positions from the last 8 Hz sample strictly before hit. Half-second spans
on either side omit straddling interval. No hearing or intent inferred.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def wrap(y):
    return (y + 180) % 360 - 180


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    p = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    lag, victim, _, fatal = np.load(OUT / "spraypast-local.npy").transpose(2, 0, 1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    ray = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, -5:]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:, -5:]
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    eligible = (lag >= 33) & (lag <= 96)
    r, j, i = np.where(eligible[:, :, None] & rival & (victim[:, :, None] != np.arange(10)))
    age = lag[r, j] - 1
    b = 15 - age // 8
    t = b + 1
    k = np.arange(len(i))
    v = victim[r, j]
    times = np.stack([b - 4, b, t, t + 2, t + 4], 1)
    listener = p[r[:, None], times, i[:, None]]
    enemy = p[r, b]
    stable = listener[:, 0, 5] == listener[:, -1, 5]
    other = np.arange(10)[None, :]
    valid = (other // 5 == j[:, None] // 5) & (other != j[:, None]) & (enemy[..., 5] > 0)
    ok = (listener[..., 5] > 0).all(1) & (enemy[k, j, 5] > 0) & (enemy[k, v, 5] > 0)
    diff = enemy[..., :3] - listener[:, 1:2, :3]
    dist = np.linalg.norm(diff, axis=2)
    theta = np.rad2deg(np.arctan2(diff[..., 1], diff[..., 0]))
    error = abs(wrap(listener[:, None, :, 3] - theta[:, :, None]))
    radial = np.linalg.norm(enemy[:, :, None, :3] - listener[:, None, :, :3], axis=3)
    ratio = abs(np.log(dist.clip(min=1) / dist[k, j, None].clip(min=1)))
    angle = abs(error[:, :, 1] - error[k, j, None, 1])
    sep = abs(wrap(theta - theta[k, j, None]))
    # Most recent visibility sample strictly before hit. Also inspect
    # complete blocked segment across bracketing snapshots as sensitivity.
    q = b // 4
    visible = seen[r, q, i]
    blocked = ~ray[r, q, i].any(-1)
    valid &= (ratio <= np.log(1.33)) & (angle <= 30) & (sep >= 15)
    valid &= (visible == visible[k, j, None]) & (blocked == blocked[k, j, None])
    cost = ratio / np.log(1.33) + angle / 30
    alt = np.where(valid, cost, np.inf).argmin(1)
    ok &= valid.any(1)
    both = blocked[k, j] & ~ray[r, q + 1, i, j].any(1) & ~ray[r, q + 1, i, alt].any(1)
    other_shot = fire[r, q, alt] > 0
    same_bin = fire[r, q, j] > 0
    local = dist[k, v] <= 900
    frame = pd.DataFrame(
        dict(
            series=d.series.to_numpy()[r],
            scored=r < len(scored),
            window=r,
            listener=i,
            age=age,
            fatal=fatal[r, j] > 0,
            stable=stable,
            blocked=both,
            local=local,
            other_shot=other_shot,
            shot=same_bin,
            sep=sep[k, alt],
        )
    )
    for name, target in [("source", j), ("alt", alt)]:
        yaw = error[k, target]
        gap = radial[k, target]
        frame[name + "_dist"] = dist[k, target]
        frame[name + "_err"] = yaw[:, 1]
        frame[name + "_prior"] = yaw[:, 0] - yaw[:, 1]
        frame[name + "_move"] = gap[:, 0] - gap[:, 1]
        for u in [3, 4]:
            frame[name + "_turn" + str(u)] = yaw[:, 2] - yaw[:, u]
            frame[name + "_close" + str(u)] = gap[:, 2] - gap[:, u]
    return frame[ok].sort_values(["age", "source_dist"]).drop_duplicates(["window", "listener"])


def main():
    f = observations()
    rows = []
    for name, g in dict(
        all=f,
        scored=f[f.scored],
        extra=f[~f.scored],
        local=f[f.local],
        blocked=f[f.blocked],
        stable=f[f.stable],
        fatal=f[f.fatal],
        nonfatal=f[~f.fatal],
        local_scored=f[f.local & f.scored],
        local_extra=f[f.local & ~f.scored],
        local_fatal=f[f.local & f.fatal],
        local_nonfatal=f[f.local & ~f.fatal],
        tight=f[(abs(f.source_err - f.alt_err) < 15) & (abs(f.source_dist - f.alt_dist) < 180)],
        isolated=f[f.shot & ~f.other_shot & f.stable & f.blocked],
        local_blocked=f[f.local & f.blocked],
    ).items():
        if not len(g):
            continue
        for k in [3, 4]:
            row = dict(
                scope=name,
                span_ms=250 * (k - 2),
                links=len(g),
                series=g.series.nunique(),
                windows=g.window.nunique(),
                separation=g.sep.mean(),
            )
            for label in ["source", "alt"]:
                for key in ["dist", "err", "prior", "move", "turn" + str(k), "close" + str(k)]:
                    row[label + "_" + key.rstrip("34")] = g[label + "_" + key].mean()
            for metric, baseline in [("turn", "prior"), ("close", "move")]:
                delta = g["source_" + metric + str(k)] - g["alt_" + metric + str(k)]
                change = delta - (k - 2) * 0.5 * (g["source_" + baseline] - g["alt_" + baseline])
                by = change.groupby(g.series).agg(["sum", "size"]).to_numpy()
                ids = np.random.default_rng(16).integers(len(by), size=(3000, len(by)))
                num, den = by[ids].sum(1).T
                row[metric + "_diff"] = delta.mean()
                row[metric + "_gain"] = change.mean()
                row[metric + "_lower"], row[metric + "_upper"] = np.quantile(num / den, [0.025, 0.975])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "helpturn.csv", index=False)
    print(out[out.span_ms == 500].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
