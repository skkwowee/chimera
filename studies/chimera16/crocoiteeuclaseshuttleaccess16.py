"""Who starts the first defuse? Form past-only CT risk sets on the full development grid."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseshuttlelaw16 import data, heddle, read, store, weave
from crocoiteeuclasevanesector16 import OUT
from crocoiteeuclasewarpsample16 import store as warp


def main():
    b, d, src, n, f, a, count, route = data()
    h = read("data", weave)
    g = read("grid", heddle)
    extra = read("expand", warp)
    with np.load(OUT / "fuseclock-local.npz") as labels:
        r = h["r"]
        ix = np.searchsorted(labels["r"], r)
        np.testing.assert_array_equal(labels["r"][ix], r)
        np.testing.assert_array_equal(labels["tick"][ix] + g["age"], h["tick"])
        wait = labels["wait"][ix]
        who = labels["ct"][ix]
        contact = labels["contact"][ix]
        delay = np.where(wait >= 0, wait - g["age"], 9999)
    assert (delay > 0).all()
    live = g["live"]
    hit = who >= 0
    row = np.arange(len(r))
    print(
        "totals,attempts,CT wins without tap,dead first CT",
        len(r),
        sum(hit),
        sum(~hit & (h["win"] == 0)),
        sum(hit & ~live[row, who]),
    )
    print(
        "rounds",
        np.unique(r).size,
        np.unique(r[hit]).size,
        np.unique(r[hit & contact]).size,
        np.unique(r[h["win"] == 0]).size,
    )
    assert live[row[hit], who[hit]].all()
    bomb = np.vstack([n["bomb"], extra["bomb"]])
    path = np.vstack([a["route"], extra["path"]])
    np.testing.assert_allclose(path[:, -1], g["path"])
    x = h["x"]
    d0 = np.linalg.norm(bomb[:, None, None] - x[:, :, :, 2:5], axis=3)
    reach = np.exp(-path[:, -1] / 650)
    close = np.exp(-d0[:, -1] / 200)
    closing = ((path[:, 0] - path[:, -1]) / 125).clip(-1, 1)
    toward = ((d0[:, 0] - d0[:, -1]) / 125).clip(-1, 1)
    move = (np.linalg.norm(x[:, 0, :, 2:5] - x[:, -1, :, 2:5], axis=2) / 125).clip(0, 1)
    recent = ((d0[:, 1] - d0[:, -1]) / 63).clip(-1, 1)
    ref = unit(bomb[:, None] - x[:, -1, :, 2:5] - [0, 0, 55])
    face = np.exp(-project(axis(x[:, -1]), ref) / 25)
    pressure = np.exp(-h["angle0"] / 15) * (1 - h["flash0"][:, :, None] / 2).clip(0, 1)
    enemy = live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    press = pressure * enemy
    clear = press * h["wall0"] * ~h["smoke0"]
    cue = h["cues"].any(1)
    team = rotate(live)
    stat = np.stack([h["kit"], reach, close, x[:, -1, :, 0] / 100, h["gear"], g["slack"].clip(-5, 8) / 8], 2)
    rates = np.stack([closing, toward, move, recent, face, close * face], 2)
    gaze = np.stack([press.max(1), press.max(2), clear.max(1), clear.max(2)], 2)

    def ct(z):
        return z[:, 5:]

    def wrong(z):
        return z[row[:, None], team[:, 5:]]

    print("tap by 2,4,8", [(int((delay <= t).sum()), np.unique(r[delay <= t]).size) for t in (128, 256, 512)])
    np.savez(
        store("access"),
        delay=delay,
        who=who,
        contact=contact,
        live=ct(live),
        stat=ct(stat),
        rates=ct(rates),
        gaze=ct(gaze),
        cue=ct(cue),
        wrong=wrong(rates),
        other=wrong(gaze),
        fake=wrong(cue),
        dist=ct(d0[:, -1]),
        move=move,
        toward=toward,
        closing=closing,
        reach=reach,
    )


if __name__ == "__main__":
    main()
