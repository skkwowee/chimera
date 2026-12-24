"""Live-slot survival features from opposing crosshairs and the slot's own response."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasewanelaw16 import data, read, relay, store


def main():
    b, d, src, n, f, a, count, route = data()
    ray = read("ray", relay)
    live = f["live"]
    i, v = np.where(live)
    j = i[:, None]
    h = v[:, None]
    g = 5 * (1 - h // 5) + np.arange(5)
    alt = rotate(live)
    legal = live[j, g]
    x = n["x"].astype(float)
    pos = x[:, -1, :, 2:5]

    def best(q):
        return (q * legal).max(1)

    def speed(s):
        return np.linalg.norm(pos[j, s] - x[j, -2, s, 2:5], axis=-1).clip(0, 40) / 32

    gap = np.linalg.norm(pos[j, h] - pos[j, g], axis=-1)
    near = np.exp(-gap / 800)
    hp = x[i, -1, v, 0] / 100
    loss = (x[i, 0, v, 0] - x[i, -1, v, 0]) / 100
    k = v // 5
    base = np.c_[
        k,
        count[i, k],
        count[i, 1 - k],
        n["age"][i] / 2624,
        hp,
        a["gear"][i, v],
        a["kit"][i, v],
        np.exp(-a["route"][i, 1, v] / 700),
    ]
    move = np.c_[
        speed(h),
        best(near),
        best(near * speed(g)),
        (a["route"][i, 0, v] - a["route"][i, 1, v]).clip(-150, 150) / 100,
        x[i, -1, v, 7],
    ]

    def sight(key, swapped=False):
        u = alt[j, g] if swapped else g
        w = alt[j, h] if swapped else h

        def focus(s, t):
            return np.exp(-ray["angle" + key][j, s, t] / 10) * (1 - ray["flash" + key][j, s] / 2).clip(0, 1)

        seen = ray["wall" + key][j, g, h] & ~ray["smoke" + key][j, g, h]
        back = ray["wall" + key][j, h, g] & ~ray["smoke" + key][j, h, g]
        danger = focus(u, h)
        ready = focus(w, g)
        risk = danger * seen
        peak = best(risk)
        return np.c_[
            best(seen),
            best(back),
            best(danger),
            best(ready),
            peak,
            best(ready * back),
            best(risk * near),
            best(risk * ready),
            best(risk) * (1 - hp),
            (risk * legal).sum(1) - peak,
            (seen & legal).sum(1),
        ]

    activity = n["cue"].reshape(len(live), 2, 16, 10, 2).any(2)

    def history(fake):
        u = alt[j, g] if fake else g
        w = alt[j, h] if fake else h

        def aim(s, t, lag):
            return np.exp(-ray["angle" + str(lag)][j, s, t] / 12)

        def closing(s, t):
            return (aim(s, t, 0) - aim(s, t, 16)).clip(0)

        seen = ray["wall0"][j, g, h] & ~ray["smoke0"][j, g, h]
        q = [
            best(closing(u, h) * seen),
            best(closing(w, g) * seen),
            best(aim(u, h, 8) * seen),
            best(aim(w, g, 8) * seen),
        ]
        for channel in range(2):
            old = activity[j, 0, u, channel]
            now = activity[j, 1, u, channel]
            q.extend(
                [
                    activity[j, 1, w, channel].ravel(),
                    best(now * near),
                    best(old * near * closing(w, g)),
                    best(now * aim(u, h, 0)),
                ]
            )
        return np.column_stack(q)

    out = dict(
        i=i,
        v=v,
        base=base,
        move=move,
        sight=sight("0"),
        lag=sight("32"),
        swap=sight("0", True),
        history=history(False),
        fake=history(True),
        loss=loss,
        delay=f["delay"][i, v],
    )
    assert all(np.isfinite(v).all() for v in out.values())
    print(len(v), np.count_nonzero(loss))
    np.savez(store("slot"), **out)


if __name__ == "__main__":
    main()
