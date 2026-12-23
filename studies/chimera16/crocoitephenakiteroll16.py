"""Rolling half-second forecasts for every surviving player at
+32, +64, +96 and +128. Future poses and contacts are labels only."""

import numpy as np
from crocoiteazuriteduel16 import degrees
from crocoitebondscore16 import OUT
from crocoitecostnet16 import rotate
from crocoitefeedten16 import events
from crocoitephenakitenet16 import RAW, ROOT, development, fit, g, sample, torch, valid
from crocoitephenakitestate16 import RAY

FILE = ROOT / "crocoitephenakiteroll-local.npz"
NAMES = ["loss", "dead", "damage", "kill", "safe", "traded", "see", "seen", "multiple", "new", "leave", "turn"]


def data(z):
    with np.load(RAW) as b, np.load(RAY) as a:
        s = b["s"]
        np.testing.assert_array_equal(s, a["s"])
        x = b["x"]
        seen = a["seen"]
        line = a["line"]
    ok = valid(z, s)
    r, j, u = np.where((x[:, :16:4, :, 5] > 0) & ok[:, :, None])
    t = 4 * j
    off = 32 + 8 * t
    i = s[r]
    now = x[r, t]
    live = now[:, :, 5] > 0
    row = np.arange(len(r))
    p = row, u
    enemy = live & (u[:, None] // 5 != np.arange(10) // 5)
    mate = live & ~enemy & (np.arange(10) != u[:, None])
    start = now[p]
    end = x[r, t + 4, u]
    watch = seen[r, t, u]
    threat = seen[r, t, :, u]
    ahead = seen[r[:, None], t[:, None] + np.arange(1, 5), u[:, None]]
    inbound = seen.transpose(0, 1, 3, 2)[r[:, None], t[:, None] + np.arange(1, 5), u[:, None]]
    future = ahead.any(1)
    share = (ahead.sum(2) > 1).any(1)
    turn = np.abs((end[:, 3] - start[:, 3] + 180) % 360 - 180) >= 20
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, tick, src, dst, gun, kind, hp = f["events"].T
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    ref = (100 * z["r"][i].astype(np.int64) + u) * 10**7 + z["t"][i] + off

    def lookup(mask, actor, after):
        select = legal & mask
        keys = np.sort((100 * rnd[select].astype(np.int64) + actor[select]) * 10**7 + tick[select])
        return np.r_[keys, 10**18][np.searchsorted(keys, ref + after, "right")] - ref

    hit = lookup((kind == 0) & (hp > 0), src, 0)
    kill = lookup(kind == 1, src, 0)
    lag = lookup(kind == 1, dst, kill.clip(max=32))
    traded = (kill <= 32) & (lag <= kill + 128)
    y = np.c_[
        1 - end[:, 5] / start[:, 5],
        end[:, 5] == 0,
        hit <= 32,
        kill <= 32,
        (kill <= 32) & ~traded,
        traded,
        future.any(1),
        inbound.any((1, 2)),
        share,
        (future & ~watch).any(1),
        (watch & ~seen[r, t + 4, u]).any(1),
        turn & (end[:, 5] > 0),
    ]
    prev = x[r, np.maximum(t - 1, 0)].copy()
    prev[j == 0] = z["x"][i[j == 0], 7]
    gap = np.linalg.norm(now[:, :, :3] - start[:, None, :3], axis=2)
    oldgap = np.linalg.norm(prev[:, :, :3] - prev[p][:, None, :3], axis=2)
    theta = degrees(now)
    oldtheta = degrees(prev)
    count = events(z)
    clock = (100 * z["r"][i, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][i, None] + off[:, None]
    perm = rotate(live)
    own = np.c_[
        start[:, 5:8],
        start[:, 8].clip(0, 30),
        start[:, 9:12],
        start[:, 14] > 0,
        u < 5,
        u == z["p"][i],
        j,
        enemy.sum(1),
        mate.sum(1),
    ]

    def design(mode):
        block = []
        for side in (enemy, mate):
            block.extend([(now[:, :, 5] * side).sum(1), np.where(side, gap, 1e5).min(1)])
        for target, prior, look, ray in (
            (theta[p], oldtheta[p], watch, line[r, t, u]),
            (theta[row, :, u], oldtheta[row, :, u], threat, line[r, t, :, u]),
        ):
            aim = np.exp(-target / 12) * enemy
            velocity = oldgap - gap
            spin = prior - target
            if mode == "still":
                velocity = velocity * 0
                spin = spin * 0
            if mode == "reverse":
                velocity = -velocity
                spin = -spin
            block.extend(
                [aim.max(1), (aim * ray).max(1), look.sum(1), ray.sum(1), (aim * velocity).sum(1), (aim * spin).sum(1)]
            )
        link = seen[r, t]
        cover = (link & mate[:, :, None]).sum(1)
        support = np.c_[(cover * watch).sum(1), (cover * threat).sum(1), cover.max(1), cover.sum(1)]
        if mode == "solo":
            support *= 0
        cues = []
        for h in (0, -16):
            for key in ("shot", "step", "take"):
                stop = h - 16 if mode == "stale" else h
                cue = count(key, stop - 16, stop, clock) > 0
                if mode in ("no_" + key, "no_self_" + key, "no_other_" + key):
                    discard = {
                        "no_" + key: True,
                        "no_self_" + key: np.arange(10) == u[:, None],
                        "no_other_" + key: np.arange(10) != u[:, None],
                    }[mode]
                    cue = cue & ~np.asarray(discard)
                if mode == "wrong":
                    cue = np.take_along_axis(cue, perm, 1)
                if mode == "mute" or (mode == "silent" and key != "take"):
                    cue[:] = False
                cues.extend(
                    [
                        cue[p],
                        (cue * enemy * np.exp(-gap / (500 if key == "step" else 1300))).max(1),
                        (cue * mate).sum(1),
                    ]
                )
        return np.c_[own, np.column_stack(block), support, np.column_stack(cues)].astype("f")

    return dict(s=s, q=r, j=j, u=u, y=y.astype("f"), ok=ok), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    i = a["s"][a["q"]]
    print(len(i), a["y"].mean(0), flush=True)
    inputs = {name: make(name) for name in ("full", "still", "reverse", "solo", "mute", "silent", "wrong", "stale")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*inputs.items(), ("direct", inputs["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 2:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 853, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
