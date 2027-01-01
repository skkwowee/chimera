"""Pre-opening shots and alignment with prior opponent. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldrelayahead16 import OUT, evaluate, run, score
from worldrelayland16 import read


def project(frame, base, now, prev, dt, v, k, reverse, aim, label, when, s, sample):
    n = len(frame)
    t = np.arange(n)
    z = read()
    src = frame.source_row.to_numpy()
    fallen = z["j"][src]
    np.testing.assert_array_equal(z["i"][src], k)
    start = frame.contact_tick.to_numpy() - np.rint(base[:, 1] * 128).astype(int)
    ix = np.searchsorted(z["off"], start - z["tick"][src], side="left") - 1
    old = z["x"][src, ix, fallen]
    assert (old[:, 5] > 0).all() and (z["tick"][src] + z["off"][ix] < start).all()
    eye = now[t, k, :3].astype(float)
    eye[:, 2] += 64 - 18 * now[t, k, 11]

    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-8)

    def bearing(p):
        a = p[:, :3].astype(float) - eye
        a[:, 2] += 45 - 14 * p[:, 11]
        return unit(a)

    def angle(a, b):
        return np.rad2deg(np.arccos(np.clip((a * b).sum(1), -1, 1)))

    origin = bearing(old)
    new = bearing(now[t, v])
    yaw, pitch = np.deg2rad(now[t, k, 3:5].astype(float)).T
    look = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    mirrored = 2 * (look * new).sum(1, keepdims=True) * new - look
    np.testing.assert_allclose(angle(mirrored, new), angle(look, new), atol=1e-5)
    delta = angle(origin, new)
    error = angle(look, origin)
    age = np.full(n, 999)
    shots = np.zeros((n, 3))
    shot = np.full(n, 2)
    wait = np.full(n, 999)
    linked = np.zeros(n, bool)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for j, key in enumerate(frame.key):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        lag = tick - frame.contact_tick.iloc[j]
        fire = (kind == 2) & (gun == 1)
        past = lag[fire & (a == k[j]) & (lag <= 0)]
        age[j] = -past.max(initial=-999)
        shots[j] = [(past == 0).any(), (past > -16).sum() / 4, (past > -32).sum() / 8]
        # All future data below are used only for retrospective counts.
        live = (lag > 0) & (tick <= frame.contact_stop.iloc[j])
        times = np.array([lag[fire & live & (a == slot)].min(initial=999) for slot in [v[j], k[j]]])
        if times[1] >= times[0]:
            continue
        shot[j] = 1
        wait[j] = times[1]
        next_shot = lag[fire & live & (a == k[j]) & (lag > wait[j])].min(initial=999)
        hit = live & (kind == 0) & (gun == 1) & (hp > 0) & (a == k[j]) & (b == v[j])
        linked[j] = (hit & (lag >= wait[j]) & (lag <= wait[j] + 2) & (lag < next_shot)).any()
    assert (shot == 1).sum() == 325 and linked.sum() == 51
    rows = []
    for cutoff in [8, 16]:
        for short in [True, False]:
            for group, groupmask in [
                ("all", np.ones(n, bool)),
                ("old_closer", error < angle(look, new)),
                ("new_closer", error >= angle(look, new)),
            ]:
                sel = (shot == 1) & ((age + wait <= cutoff) == short) & groupmask
                rows.append(
                    dict(
                        cutoff=cutoff,
                        short=short,
                        group=group,
                        n=sum(sel),
                        same_tick=sum(sel & (age == 0)),
                        linked=sum(sel & linked),
                        helper_first=sum(sel & (label == 0)),
                        killer_first=sum(sel & (label == 1)),
                    )
                )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False), flush=True)
    out.to_csv(OUT / "worldrelayswitch16_counts.csv", index=False)
    tight = aim[:, :2] ** (16 / 5)
    common = np.c_[base, aim, tight, np.exp(-delta / 16), delta / 180]

    def alignment(err):
        return np.c_[np.exp(-err / 16), np.exp(-err / 16) * (age <= 8)]

    x = np.c_[common, shots, alignment(error), alignment(angle(mirrored, origin))]
    names = ["current", "tight", "separation", "shots", "switch", "mirror"]
    masks = np.ones((len(names), x.shape[1]))
    masks[0, -11:] = 0
    masks[1, -9:] = 0
    masks[2, -7:] = 0
    masks[3, -4:] = 0
    masks[4, -2:] = 0
    masks[5, -4:-2] = 0
    score(frame, x, names, masks, label, when, s, sample, "worldrelayswitch16", "switch")


if __name__ == "__main__":
    run(partial(evaluate, project=project))
