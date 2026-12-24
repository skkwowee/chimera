"""At each real defuse start or approach, test forecastable attacker and CT outcomes."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasekeelclock16 import folds, predict, rotate
from crocoiteeuclaseweftdata16 import data, read, store
from scipy.special import expit


def inputs(o, q, s):
    i, g, j = [s[k] for k in ["i", "g", "j"]]
    x = o["x"][:, 32]
    live = x[:, :, 0] > 0
    hp = x[:, :, 0] / 100
    count = live.reshape(-1, 2, 5).sum(2)
    time = o["age"] / 2624
    gap = np.linalg.norm(x[i, g, 2:5] - x[i, j, 2:5], axis=1)
    ct = np.c_[time, o["kit"][np.arange(len(x)), o["j"]], count, hp[:, :5].sum(1), hp[:, 5:].sum(1)]
    base = np.c_[ct[i], hp[i, j], hp[i, g], gap / 1000, o["actual"][i]]
    yield "base", base
    clear = q["wall0"][i, g, j] & ~q["smoke0"][i, g, j]
    alt = rotate(live)[i, g]

    def info(w, lag):
        a = q["angle" + lag][i, w, j]
        f = q["flash0"][i, w]
        focus = np.exp(-a / 15) * (1 - f / 2).clip(0, 1)
        return np.c_[base, clear, q["smoke0"][i, g, j], f, a / 90, focus, focus * clear]

    aim = info(g, "0")
    yield "aim", aim
    yield "wrong", info(alt, "0")
    yield "stale", info(g, "-16")

    def cover(swap):
        available = live[i, 5:] & (np.arange(5, 10) != j[:, None])
        who = np.broadcast_to(np.arange(5, 10), available.shape)
        if swap:
            who = rotate(live)[i, 5:]
        line = q["wall0"][i, 5:, g] & ~q["smoke0"][i, 5:, g] & available
        ang = q["angle0"][i[:, None], who, g[:, None]]
        flash = q["flash0"][i[:, None], who]
        focus = np.exp(-ang / 15) * (1 - flash / 2).clip(0, 1)
        return np.c_[line.any(1), (line * focus).max(1), (available * focus).max(1)]

    yield "cover", np.c_[aim, cover(False)]
    yield "swap", np.c_[aim, cover(True)]
    for tag, w in [("cue", g), ("fake", alt)]:
        yield tag, np.c_[aim, o["cue"][i, 17:33, w, :2].any(1), o["cue"][i, 17:33, j, :2].any(1)]


def main():
    b, d, src, n, f, a, count, route = data()
    o = read("tap", store)
    q = read("ray", store)
    s = read("answer", store)
    i = s["i"]
    actual = np.where(o["actual"])[0]
    side = d.win.to_numpy()[o["r"]] == 0
    hold = o["active"][:, 32:65].all(1)
    death = np.zeros(len(side), bool)
    death[i] = s["death"] <= 128
    fire = s["fire"] <= 64
    angle = s["error"]
    align = ((angle[:, 33:65] <= 10) & s["live"][:, 33:65] & s["defender"][:, 33:65]).any(1)
    out = dict(fire=fire, align=align, hold=hold[actual], death=death[actual], win=side[actual], actual=actual)
    print(len(actual), side[actual].sum(), hold[actual].sum(), death[actual].sum(), align[o["actual"][i]].sum())
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    np.testing.assert_array_equal(i[start], np.arange(len(side)))
    for tag, x in inputs(o, q, s):
        team = np.c_[np.maximum.reduceat(x, start), np.minimum.reduceat(x, start)[:, 7:]][actual]
        for k, tr, te in folds(b, o["src"]):
            for label, y in [("fire", fire), ("align", align)]:
                out[k + tag + label] = predict(x, y, tr[:, i], te[i], 30)
            mask = tr[:, actual]
            fold = te[actual]
            for label in ["hold", "win"]:
                out[k + tag + label] = predict(team, out[label], mask, fold, 20)
            w = fit(np.c_[team, out["hold"]], out["win"], mask, 20)[fold]
            off = w[:, 0] + (team * w[:, 1:-1]).sum(1)
            prob = out[k + tag + "hold"]
            out[k + tag + "mix"] = expit(off) * (1 - prob) + expit(off + w[:, -1]) * prob
        print(tag)
    np.savez(store("probe"), **out)


if __name__ == "__main__":
    main()
