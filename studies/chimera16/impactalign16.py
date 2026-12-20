"""Identify alignment before impact conditional on a later helper hit.
Pair each returning helper to one nonreturner at the same injury with
closest 250 ms baseline aim error. Optionally require the same quiet and
coarse sight flags. Quiet uses prior 32 ticks. Sight is 1..32 ticks old.
Aim is a 3D facing proxy at 1..8 ticks before impact and 250 ms earlier.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def angle(axis, delta):
    yaw, pitch = np.deg2rad(axis[:, 3:5]).T
    vec = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    return np.degrees(np.arccos(((vec * delta).sum(1) / np.linalg.norm(delta, axis=1).clip(min=1)).clip(-1, 1)))


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, prior = candidates(d, h)
    e = r[idx]
    age, src = np.load(OUT / "retaliate-local.npz")["event"][e, j[idx], :2].T
    t = 15 - age // 8
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    a, b = pose[e, t, k], pose[e, t, src]
    c, f = pose[e, t - 2, k], pose[e, t - 2, src]
    assert (t >= 2).all() and (np.stack([a, b, c, f])[:, :, 5] > 0).all()
    old = angle(c, f[:, :3] - c[:, :3])
    now = angle(a, b[:, :3] - a[:, :3])
    fixed = angle(a, f[:, :3] - c[:, :3])
    seen = np.load(OUT / "pastview-local.npz")["possible"][e, 7 - age // 32, k, src]
    quiet = ~prior.any(1)
    rows = []
    for mode in ("same_injury", "same_sight_quiet", "within5"):
        pairs = []
        for u in np.flatnonzero(hit):
            mask = (idx == idx[u]) & ~hit
            if mode == "same_sight_quiet":
                mask &= (seen == seen[u]) & (quiet == quiet[u])
            if mode == "within5":
                mask &= abs(old - old[u]) <= 5
            options = np.flatnonzero(mask)
            if len(options):
                pairs.append((u, options[np.argmin(abs(old[options] - old[u]))]))
        helper, control = np.array(pairs).T
        for split, g in dict(scored=e < n, extra=e >= n).items():
            for cohort, m in dict(
                all=g, quiet=quiet, active=~quiet, sight=seen, unseen=~seen, quiet_unseen=quiet & ~seen
            ).items():
                for delay, z in dict(all=g, through6=lag <= 6, after6=lag > 6, after16=lag > 16).items():
                    use = g & m & z
                    u = helper[use[helper]]
                    v = control[use[helper]]
                    if not len(u):
                        continue
                    row = dict(
                        split=split,
                        match=mode,
                        cohort=cohort,
                        delay=delay,
                        returns=(use & hit).sum(),
                        pairs=len(u),
                        injuries=len(np.unique(idx[u])),
                        closer=(now[u] < now[v]).sum(),
                    )
                    for key, i in dict(helper=u, control=v).items():
                        row.update(
                            {
                                key + "_prior": np.median(old[i]),
                                key + "_now": np.median(now[i]),
                                key + "_gain": np.median(old[i] - now[i]),
                                key + "_turn_gain": np.median(old[i] - fixed[i]),
                                key + "_prior10": (old[i] <= 10).sum(),
                                key + "_now10": (now[i] <= 10).sum(),
                                key + "_sight": seen[i].sum(),
                            }
                        )
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactalign.csv", index=False)
    print(out.query("delay=='all' and cohort in ['all','quiet_unseen']").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
