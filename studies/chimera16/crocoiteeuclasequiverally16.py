"""Who hits the opponent of a wounded pair? Separate support before and after loss."""

import numpy as np
from crocoiteeuclasequiverland16 import OUT, store


def next_damage(a, i, j, h):
    with np.load(OUT / "popfire-local.npz") as log:
        r, t, g, v, gun, kind, damage = log["events"].T
    ok = (g >= 0) & (v >= 0) & (gun == 1) & (kind == 0) & (damage > 0) & (g // 5 != v // 5)
    keys = np.sort((100 * r[ok].astype(np.int64) + 10 * g[ok] + v[ok]) * 10**7 + t[ok])
    start = (100 * a["r"][i].astype(np.int64) + 10 * j + h) * 10**7 + a["tick"][i]
    return np.minimum(9999, np.r_[keys, 10**17][np.searchsorted(keys, start, "right")] - start)


def main():
    with np.load(store("land")) as f, np.load(store("ray")) as ray:
        a = dict(f)
        x = a["pose"].astype(float)
        live = x[:, -1, :, 0] > 0
        slot = np.arange(10)
        mask = live & (slot != a["v"][:, None]) & (slot != a["g"][:, None])
        i, j = np.where(mask)
        defensive = j // 5 == a["v"][i] // 5
        ally = np.where(defensive, a["v"][i], a["g"][i])
        target = np.where(defensive, a["g"][i], a["v"][i])
        delay = next_damage(a, i, j, target)
        delay[delay > 128] = 9999
        dead = a["lost"][i, ally]
        support = (delay < dead) & (delay <= 128)
        later = (delay > dead) & (delay <= 128)
        assert (delay >= 1).all()
        group = 2 * i + defensive
        count = np.bincount(group, minlength=2 * len(x))[group]
        alt = j.copy()
        for shift in range(4, 0, -1):
            index = (j + shift) % 5 + 5 * (j // 5)
            alt = np.where(mask[i, index], index, alt)
        np.testing.assert_array_equal(alt != j, count > 1)

        def feature(lag, actor):
            z = str(lag)
            wall = ray["wall" + z][i, actor, target]
            clear = wall & ~ray["smoke" + z][i, actor, target]
            aim = np.exp(-ray["angle" + z][i, actor, target] / 10)
            awake = 1 - (ray["flash" + z][i, actor] / 2).clip(0, 1)
            back = np.exp(-ray["angle" + z][i, target, actor] / 10)
            return np.c_[wall, clear, aim, awake, aim * clear * awake, back * clear]

        def dist(actor, h, time):
            return np.linalg.norm(x[i, time, actor, 2:5] - x[i, time, h, 2:5], axis=1)

        def travel(actor):
            first = dist(actor, target, -1)
            second = dist(actor, ally, -1)
            return np.c_[np.exp(-first / 800), np.exp(-second / 800), first.clip(max=3500) / 2000]

        def act(actor):
            return a["cues"][i, :, actor].reshape(len(i), 4).clip(0, 2)

        def move(actor):
            return np.c_[
                (dist(actor, target, -3) - dist(actor, target, -1)) / 64,
                (dist(actor, ally, -3) - dist(actor, ally, -1)) / 64,
                np.linalg.norm(x[i, -1, actor, 2:5] - x[i, -3, actor, 2:5], axis=1) / 64,
            ].clip(-2, 2)

        hp = x[:, -1, :, 0] / 100
        y = np.c_[support, later, delay <= 128]
        print(len(i), y.sum(0), ((delay == dead) & (delay <= 128)).sum())
        for attack, key in [(True, "aid"), (False, "backup")]:
            m = defensive == attack
            check = np.full(len(x), 9999)
            np.minimum.at(check, i[m], delay[m])
            np.testing.assert_array_equal(check, a[key])
        base = np.c_[
            defensive, count, j < 5, hp[i, ally], hp[i, target], hp[i, j], a["now"][i] / 1280, a["lag"][i] / 32
        ]
        np.savez(
            store("ally"),
            i=i,
            j=j,
            defensive=defensive,
            y=y,
            delay=delay,
            count=count,
            base=base,
            range=travel(j),
            rotate=travel(alt),
            motion=move(j),
            action=act(j),
            wrong=act(alt),
            view=feature(0, j),
            past=feature(16, j),
            swap=feature(0, alt),
        )


if __name__ == "__main__":
    main()
