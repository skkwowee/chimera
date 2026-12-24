"""One row per possible directed opening kill. No realized victim input."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasespurdata16 import relay, store

G = np.repeat(np.arange(10), 5)
V = (1 - G // 5) * 5 + np.arange(50) % 5


def features(n, f, a, r):
    live = f["live"]
    x = n["x"].astype(float)
    hp = x[:, -1, :, 0] / 100
    speed = np.linalg.norm(x[:, -1, :, 2:5] - x[:, -2, :, 2:5], axis=2).clip(0, 40) / 32
    site = np.exp(-a["route"][:, 1] / 900)
    change = (a["route"][:, 0] - a["route"][:, 1]).clip(-180, 180) / 120
    act = n["cue"].reshape(len(x), 2, 16, 10, 2).any(2).transpose(0, 2, 1, 3).reshape(len(x), 10, 4)
    i, j = np.where(live[:, G] & live[:, V])
    g, v = G[j], V[j]
    alt = rotate(live)
    pos = x[:, -1, :, 2:5]

    def pair(q):
        return np.c_[q[i, g], q[i, v]]

    def dist(b, c):
        return np.linalg.norm(pos[i, b] - pos[i, c], axis=1)

    def view(s, t, lag=0, wrong=False):
        key = str(lag)
        u = alt[i, s] if wrong else s
        sight = r["wall" + key][i, s, t] & ~r["smoke" + key][i, s, t]
        aim = np.exp(-r["angle" + key][i, u, t] / 10)
        clear = (1 - r["flash" + key][i, u] / 2).clip(0, 1)
        return np.c_[sight, aim, clear, sight * aim * clear]

    def help(s, t, lag=0, wrong=False):
        h = i[:, None]
        key = str(lag)
        mate = np.arange(5)[None] + 5 * (s[:, None] // 5)
        valid = live[h, mate] & (mate != s[:, None])
        u = mate.copy()
        if wrong:
            for k in range(4, 0, -1):
                w = (mate + k) % 5 + s[:, None] // 5 * 5
                u = np.where(live[h, w] & (w != s[:, None]), w, u)
        sight = r["wall" + key][h, mate, t[:, None]] & ~r["smoke" + key][h, mate, t[:, None]]
        focus = np.exp(-r["angle" + key][h, u, t[:, None]] / 10)
        clear = (1 - r["flash" + key][h, u] / 2).clip(0, 1)
        near = np.exp(-np.linalg.norm(pos[h, mate] - pos[i, t, None], axis=2) / 900)
        follow = np.exp(-np.linalg.norm(pos[h, mate] - pos[i, s, None], axis=2) / 700)

        def best(q):
            return (q * valid).max(1)

        return np.c_[
            best(near),
            best(follow),
            best(near * follow),
            best(sight),
            best(focus),
            best(sight * focus * clear),
            best(near * act[h, u, 3]),
            best(follow * act[h, u, 2]),
        ]

    base = np.c_[g < 5, pair(hp), pair(a["gear"]), pair(a["kit"]), n["age"][i] / 2624]
    distance = np.c_[np.exp(-dist(g, v) / 900), np.exp(-dist(g, v) / 300), pair(site)]
    return dict(
        i=i,
        j=j,
        base=base,
        distance=distance,
        move=np.c_[pair(speed), pair(change)],
        view=np.c_[view(g, v), view(v, g)],
        lag=np.c_[view(g, v, 32), view(v, g, 32)],
        swap=np.c_[view(g, v, wrong=True), view(v, g, wrong=True)],
        act=pair(act),
        fake=np.c_[act[i, alt[i, g]], act[i, alt[i, v]]],
        backup=help(v, g),
        attack=help(g, v),
        wrong=help(v, g, wrong=True),
        past=help(v, g, 32),
    )


def main():
    with (
        np.load(relay("grid")) as a,
        np.load(relay("roster")) as f,
        np.load(store("data")) as d,
        np.load(relay("ray")) as r,
    ):
        fields = features(dict(a), dict(f), dict(d), dict(r))
        assert all(np.isfinite(x).all() for x in fields.values())
        print(len(fields["i"]))
        np.savez(store("field"), **{k: v.astype("f") if v.ndim > 1 else v for k, v in fields.items()})


if __name__ == "__main__":
    main()
