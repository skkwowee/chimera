"""Last observed weapon and recent discharge spacing at a kill. Development only."""

from functools import partial

import numpy as np
from history16 import OUT
from worldkillbrake16 import main, movement, pose, trigger


def rhythm(d, r, q, tick, current, prior, past, matched, peer, u, i, j, bank, base, earlier, *, extension=None):
    original, context, _, _ = movement(d, r, q, tick, current, prior, past, matched, peer, u, i, j, bank, base, earlier)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    demo = d.series.astype(str) + "/" + d.demo
    keys = sorted(demo.unique())
    lag = np.full((len(q), 10), 129)
    gap = np.full_like(lag, 129)
    weapon = np.full(lag.shape, "", dtype="U32")
    for name, ids in d.iloc[r].groupby(demo.to_numpy()[r]).indices.items():
        with np.load(OUT / "laurelcue_local" / f"gun-{keys.index(name)}.npz") as z:
            lookup = dict(zip(z["tick"], z["weapon"], strict=True))
        for row in ids:
            lo, hi = np.searchsorted(log[:, 0], [r[row], r[row] + 1])
            _, stamp, source, _, gun, kind, _ = log[lo:hi].T
            dt = tick[row] - stamp
            fire = (kind == 2) & (gun == 1) & (dt >= 0) & (dt <= 128) & (source >= 0)
            for actor in np.unique(source[fire]):
                shots = np.unique(stamp[fire & (source == actor)])
                last = shots[-1]
                lag[row, actor] = tick[row] - last
                item = lookup.get(last, "")
                weapon[row, actor] = item
                if item and len(shots) > 1 and lookup.get(shots[-2]) == item:
                    gap[row, actor] = last - shots[-2]
    players = np.zeros_like(lag, bool)
    players[u, i] = True
    same = gap <= 128
    observed = lag <= 128
    known = weapon != ""
    assert (gap[same] > 0).all() and (lag[observed] >= 0).all()
    print(
        "survivors, fired, identified, matched gap",
        players.sum(),
        (players & observed).sum(),
        (players & known).sum(),
        (players & same).sum(),
        flush=True,
    )
    recent = np.stack([observed, known, np.exp(-lag / 16) * observed, lag <= 4], 2)
    bolt = np.isin(weapon, ["awp", "ssg08"])
    rifle = np.isin(weapon, ["ak47", "m4a1", "m4a1_silencer", "aug", "famas", "galilar", "sg556"])
    pistol = np.isin(
        weapon,
        ["glock", "deagle", "p250", "hkp2000", "usp_silencer", "elite", "cz75a", "fiveseven", "tec9", "revolver"],
    )
    types = np.stack([bolt, rifle, pistol, bolt * np.exp(-lag / 32)], 2)
    timing = np.stack([np.exp(-gap / 12) * same, np.maximum(gap - lag, 0).clip(0, 32) * same / 32], 2)

    def pair(*items):
        v = np.concatenate(items, 2)
        return np.c_[original["weapon"], v[u, i], v[u, j]]

    available = same[:, :, None]
    features = {key: original[key] for key in ("refresh", "updated", "frozen", "weapon", "both")}
    features.update(
        recent=pair(recent),
        family=pair(recent, types),
        matched=pair(recent, types, available),
        rhythm=pair(recent, types, available, timing),
        spacing=pair(recent, available, timing),
        peer=pair(recent, types[q[:, None], peer], available, timing),
        wrong=pair(recent, types, available, timing[q[:, None], peer] * available),
    )
    tests = [("rhythm", key) for key in ("weapon", "recent", "family", "matched", "spacing", "peer", "wrong")] + [
        ("recent", "weapon"),
        ("family", "recent"),
        ("family", "weapon"),
        ("spacing", "recent"),
    ]
    values = [("rhythm", "direct"), ("rhythm", "weapon"), ("family", "direct")]
    summary = np.zeros((len(q), 11))
    np.maximum.at(summary, u, np.concatenate([recent, types, available, timing], 2)[u, i])
    if extension is not None:
        return extension(q, current, matched, peer, u, i, j, players, lag, bolt, rifle, features, context)
    return features, np.c_[context, summary], tests, values


if __name__ == "__main__":
    main(partial(trigger, pose=partial(pose, history=True, extension=rhythm), output="worldkillrhythm16"), edges=True)
