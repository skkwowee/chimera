"""Does pre-kill firing and aim history distinguish the next damage pair? Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, core, development
from worlddamagegate16 import causes
from worlddamagepath16 import main as run


def emissions(tick, u):
    d = development()[0]
    r = core()["r"]
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    with np.load(OUT / "demosound-local.npz") as f:
        available = f["available"][r]
    cue = np.zeros((len(tick), 10, 4))
    for k in np.unique(u):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, _, gun, kind, _ = log[lo:hi].T
        age = tick[k] - stamp
        legal = (a >= 0) & (age >= 1) & (age <= 32)
        shot = legal & (kind == 2) & (gun == 1)
        np.add.at(cue[k], (a[shot], np.searchsorted([4, 16], age[shot])), 1)
        cue[k, a[legal & (kind == 3)], 3] = 1
    return cue, available


def study(
    rows,
    split,
    meta,
    g,
    use,
    u,
    s,
    v,
    tick,
    first,
    z,
    rev,
    swap,
    one,
    prob,
    conv,
    total,
    race,
    score,
    losses,
    wins,
    poses,
    current,
    audit,
    extension=None,
    value_inputs=None,
    value_extension=None,
):
    raw, available = emissions(tick, u)
    print(split, "missing footstep coverage", (use & ~available).sum(), flush=True)
    cue = raw[u, s]
    _, _, delay = causes(tick, u, s, v, first, offset=0)
    seconds = total(delay) / 64
    old = z[:, 11]
    now = z[:, 13]
    moving = np.c_[one, np.abs(one - old), np.abs(now - one), np.maximum(one - old, 0) * z[:, 15]]

    def fire(c):
        return np.c_[c[:, :3], c[:, :2] * now[:, None], c[:, 0] * z[:, 16]]

    def both(m):
        return np.c_[m, m[rev]]

    recent = fire(cue)
    fresh = ~z[:, 7:11].any(1)
    quiet = (cue[:, :2].sum(1) + cue[rev, :2].sum(1)) == 0
    extra = {}

    def assess(name, p):
        if name != "flash":
            score(name, p, conv)
        err = p - first
        extra[name] = np.c_[
            total((err + err[rev]) ** 2) / 2 + total(err) ** 2, total(fresh * err) ** 2, total(fresh * quiet * err) ** 2
        ]
        for key, sel in [("pair", np.ones(len(u), bool)), ("fresh", fresh), ("quiet", fresh & quiet)]:
            conf = (p + p[rev]) * sel
            order = np.argsort(-conf, kind="stable")
            ix, take = np.unique(u[order], return_index=True)
            chosen = order[take]
            for cut in [0.5, 0.7]:
                k = chosen[use[ix] & (conf[chosen] >= cut)]
                k = k[np.argsort(tick[u[k]], kind="stable")]
                _, i = np.unique(g[u[k]], return_index=True)
                call = k[i]
                ok = call[first[call] | first[rev[call]]]
                lead = seconds[u[ok]]
                audit.append(
                    dict(
                        split=split,
                        model=name,
                        group=key,
                        threshold=cut,
                        rounds=len(np.unique(g[use])),
                        calls=len(call),
                        hits=len(ok),
                        errors=len(call) - len(ok),
                        expected=conf[call].sum(),
                        half=(lead >= 0.5).sum(),
                        median_s=np.median(lead) if len(ok) else np.nan,
                    )
                )

    assess("flash", prob)
    for name, mat in [
        ("fire", recent),
        ("motion", moving),
        ("joint", np.c_[moving, recent]),
        ("wrong", np.c_[moving, fire(cue[swap])]),
        ("coverage", np.c_[moving, recent, available[u]]),
        ("steps", np.c_[moving, recent, available[u], cue[:, 3], cue[:, 3] * z[:, 6]]),
    ]:
        assess(name, race(np.c_[z, both(mat)]))
    tests = [("joint", k) for k in ["flash", "fire", "motion", "wrong"]] + [
        ("steps", "coverage"),
        ("fire", "flash"),
        ("motion", "flash"),
    ]
    if value_extension is not None:
        return value_extension(
            rows,
            split,
            meta,
            g,
            use,
            u,
            s,
            v,
            z,
            rev,
            swap,
            poses,
            current,
            np.c_[moving, recent, available[u]],
            both,
            race,
            total,
            conv,
            wins,
            value_inputs,
        )
    if extension is not None:
        return extension(
            rows,
            split,
            meta,
            g,
            use,
            u,
            s,
            v,
            z,
            swap,
            poses,
            current,
            cue,
            np.c_[moving, recent, available[u]],
            both,
            assess,
            race,
            extra,
            losses,
            wins,
        )
    compare(rows, meta, g, use, 0, "burst", split, extra, tests, ["pair", "fresh", "quiet"])
    compare(rows, meta, g, use, 0, "directed", split, losses, tests, ["edge", "fatal", "winner"])
    compare(
        rows,
        meta,
        g,
        use,
        0,
        "control_burst",
        split,
        dict(wins, joint=losses["joint"][:, 2:]),
        [("joint", "direct")],
        ["winner"],
    )
    print(split, audit[-17], flush=True)


if __name__ == "__main__":
    audit = []
    run(prefix="worlddamageburst16", at_kill=True, offset=0, burst=partial(study, audit=audit))
    pd.DataFrame(audit).to_csv(OUT / "worlddamageburst16_calls.csv", index=False, float_format="%.10f")
