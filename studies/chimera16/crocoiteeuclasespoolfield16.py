"""As-of player and team features with independent controls for position and gaze."""

import numpy as np
from crocoiteeuclasebobbingrid16 import labels
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclasekeelroute16 import build
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasespooldata16 import bobbin, read, store


def bearings(x):
    eye = x[:, :, 2:5].copy()
    target = eye.copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 7]
    target[:, :, 2] += 45 - 14 * x[:, :, 7]
    return unit(target[:, None] - eye[:, :, None])


def hits(o, i, j, p):
    rr, t, a, v, _, kind, hp = events()
    legal = (kind == 0) & (hp > 0) & (a >= 0) & (v >= 0) & (a < 10) & (v < 10) & (a // 5 != v // 5)

    def key(r, a, v, t):
        return (r.astype(np.int64) * 100 + a * 10 + v) * 10**7 + t

    bank = np.sort(key(rr, a, v, t)[legal])
    end = key(o["r"][i], j, p, o["tick"][i])
    last = np.searchsorted(bank, end, "right")
    before = last > np.searchsorted(bank, end - 32, "right")
    delay = np.r_[bank, 10**17][last] - end
    return before, delay.clip(max=9999)


def main():
    o = read("data", store)
    ray = read("ray", store)
    x = o["x"].astype(float)
    live = o["live"]
    r = o["r"]
    row = np.arange(len(r))
    alt = rotate(live)
    base = build(live, o["age"], x[:, -1], o["gear"], o["kit"], o["path"])
    targets = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    clear = ray["wall"] & ~ray["smoke"] & targets
    avail = (1 - ray["flash"] / 2).clip(0, 1)
    pos = bearings(x[:, -1])
    aim = axis(x[:, -1])
    i, j = np.where(live & (np.arange(10) // 5 == o["v"][:, None] // 5))
    u = o["u"][i]

    def dist(z):
        return np.linalg.norm(z, axis=-1)

    def nearness(z):
        return np.exp(-dist(z) / 650)

    out = dict(base=base, i=i, j=j, code=labels(o))
    for tag, gaze, location in [
        ("now", aim, pos),
        ("old", axis(x[:, 2]), pos),
        ("pre", axis(x[:, 0]), pos),
        ("fixed", aim, bearings(x[:, 2])),
        ("swap", aim[row[:, None], alt], pos),
        ("side", aim[:, :, [1, 0, 2]] * [1, -1, 1], pos),
    ]:
        angle = project(gaze[:, :, None], location)
        if tag == "now":
            np.testing.assert_allclose(angle[targets], ray["angle"][targets], atol=0.03)
            angle = ray["angle"]
        elif tag in ["old", "fixed"]:
            angle = angle.astype(ray["angle"].dtype)
            angle[o["lag"] == 0] = ray["angle"][o["lag"] == 0]
        focus = np.exp(-angle / 15) * targets * avail[:, :, None]
        features = np.stack([focus, focus * clear, clear, focus * focus.transpose(0, 2, 1)], 3)
        out[tag] = np.c_[base, features[:, :5].max((1, 2)), features[:, 5:].max((1, 2))]
        out[tag + "aim"] = np.c_[focus[i, j, u], focus[i, j, u] * clear[i, j, u]]
        out[tag + "error"] = angle[i, j, u]
    same = o["lag"] == 0
    np.testing.assert_allclose(out["old"][same], out["now"][same])
    np.testing.assert_allclose(out["fixed"][same], out["now"][same])
    count = live.reshape(-1, 2, 5).sum(2)
    own = x[i, -1, j]
    source = x[i, -1, u]
    gap = source[:, 2:5] - own[:, 2:5]
    speed = (own[:, 2:5] - x[i, -2, j, 2:5]) / 32
    out["state"] = np.c_[
        j >= 5,
        count[i],
        o["age"][i] / 2624,
        own[:, 0] / 100,
        source[:, 0] / 100,
        o["gear"][i, j],
        o["gear"][i, u],
        nearness(gap),
        dist(speed),
        (speed * unit(gap)).sum(1),
        avail[i, j],
        avail[i, u],
        clear[i, j, u],
        clear[i, u, j],
    ]
    out["risk"] = np.exp(-ray["angle"][i, u, j] / 15) * avail[i, u]
    before, delay = hits(o, i, j, u)
    taken, _ = hits(o, i, u, j)
    out["damage"] = np.c_[before, taken]
    out["delay"] = delay
    out["cues"] = np.c_[o["cue"][i, :, j].any(1), o["cue"][i, :, u].any(1)]
    out["wrong"] = np.c_[o["cue"][i, :, alt[i, j]].any(1), o["cue"][i, :, alt[i, u]].any(1)]
    out["reply"] = o["who"][i] == j
    out["multiple"] = count[i, j // 5] > 1
    original = read("task", bobbin)
    np.testing.assert_array_equal(out["reply"][o["lag"][i] == 32], (original["reply"] <= 96)[original["ally"]])
    print("candidates", len(i), "replies", out["reply"].sum())
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
