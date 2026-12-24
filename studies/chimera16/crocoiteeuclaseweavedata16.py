"""Scheduled postplant risk sets for the first death and a possible firearm return."""

import numpy as np
from crocoiteeuclaseheddlefield16 import OUT, read
from crocoiteeuclaseheddlefield16 import store as heddle
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclasewarpgrow16 import data, folds, setup
from crocoiteeuclasewarpsample16 import relay
from crocoiteeuclasewarpsample16 import store as warp


def store(k):
    return OUT / ("crocoiteeuclaseweave" + k + "-local.npz")


def targets(r, tick, g):
    rr, t, actor, victim, gun, kind, damage = events()
    death = (kind == 1) & (victim >= 0) & (victim < 10)
    key = rr * 10**7 + t
    order = np.flatnonzero(death)
    order = order[np.argsort(key[order])]
    times = key[order]
    start = r.astype(np.int64) * 10**7 + tick
    left = np.searchsorted(times, start, "right")
    first = order[left.clip(max=len(order) - 1)]
    dt = (np.r_[times, 10**17][left] - start).clip(max=9999)
    np.testing.assert_array_equal(dt, g["delay"].min(1))
    tied = np.searchsorted(times, start + dt, "right") > left + 1
    a = actor[first]
    v = victim[first]
    yes = (dt <= 128) & ~tied & (gun[first] == 1) & (a >= 0) & (a < 10) & (a // 5 != v // 5)
    i = np.flatnonzero(yes)
    assert (g["live"][i, a[i]] & g["live"][i, v[i]]).all()
    reply = np.full(len(r), 9999)
    responder = np.full(len(r), -1)
    for h in i:
        look = order[left[h] + 1 : np.searchsorted(times, start[h] + dt[h] + 128, "right")]
        hit = look[
            (gun[look] == 1)
            & (victim[look] == a[h])
            & (actor[look] >= 0)
            & (actor[look] < 10)
            & (actor[look] // 5 == v[h] // 5)
            & (actor[look] != v[h])
        ]
        if len(hit):
            reply[h] = t[hit[0]] - t[first[h]]
            responder[h] = actor[hit[0]]
            assert g["live"][h, responder[h]]
    print(
        "first,eligible,early,traded,within",
        sum(dt <= 128),
        len(i),
        sum(yes & (dt <= 64)),
        sum(reply <= 128),
        sum(dt + reply <= 128),
    )
    return dict(
        dt=dt, yes=yes, actor=np.where(yes, a, -1), victim=np.where(yes, v, -1), reply=reply, responder=responder
    )


def main():
    b, d, src, n, f, a, count, route = data()
    at, source, r, y, train, test = setup(b, d, src, n, f, a)
    g = read("grid", heddle)
    np.testing.assert_array_equal(r, g["r"])
    extra = read("expand", warp)
    tick = np.r_[n["tick"], extra["tick"]]
    result = targets(r, tick, g)
    x = np.concatenate([n["x"], extra["x"]]).astype(float)
    cues = np.concatenate([n["cue"], extra["cue"]])
    gear = np.vstack([a["gear"], extra["equipment"]])
    kit = np.vstack([a["kit"], extra["kit"]])
    old = read("ray", relay)
    more = read("ray", warp)
    rays = {k: np.concatenate([old[k], more[k]]) for k in more if k != "ref"}
    live = g["live"]
    i, u, v = np.where(live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5))
    print("pairs", len(i), gear.shape, kit.shape, rays.keys(), np.percentile(gear, [0, 50, 99, 100]))
    for _k, tr, te in folds(b, source):
        print(_k, tr.shape)
        assert not tr[te, np.arange(len(te))].any()
        for fold, mask in enumerate(tr):
            assert not np.intersect1d(r[mask], r[te == fold]).size
    np.savez(
        store("data"),
        r=r,
        tick=tick,
        src=source,
        size=len(src),
        x=x,
        cues=cues,
        gear=gear,
        kit=kit,
        rich=train["rich"],
        win=y,
        i=i,
        u=u,
        v=v,
        **rays,
        **result,
    )


if __name__ == "__main__":
    main()
