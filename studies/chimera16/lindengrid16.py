"""Round histories at development preplant pauses, strictly earlier rounds.

Represent each completed round with ten anonymous players. Record the
earliest available pose and sampled preplant activity through the last regular
pause. Kill and survival tasks refer to the following five seconds,
including a possible plant. Hit proxies refer to three seconds. Use
the exact prior-round outcome only after completion. Windows are last
round, two, three, four, five through eight and all earlier rounds.
Summary windows take the mean over available rounds. At side switches
an identity follows the original demo slot, with side changes encoded.
No team ID, map ID, score of a future event or demo length enters.
"""

import numpy as np
from history16 import OUT, development
from islegrid16 import FILE as GRID
from islegrid16 import I, J
from oaknet16 import SPLITS, read
from reefgrid16 import read as roster

FILE = OUT / "lindengrid-local.npz"


def rounds(z, d):
    r = z["r"]
    f = d.iloc[r].reset_index(drop=True)
    _, start, idx = np.unique(z["group"], return_index=True, return_inverse=True)
    np.testing.assert_array_equal(f.seconds.to_numpy()[start], f.groupby(z["group"]).seconds.min().to_numpy())
    rd = f["round"].to_numpy()[start]
    series = f.groupby(["series", "demo"]).ngroup().to_numpy()[start]
    ids = roster()[r]
    order = ids[start]
    np.testing.assert_array_equal(order[idx], ids)
    for s in SPLITS:
        for label in ("train", "test"):
            flags = z[s + "_" + label]
            np.testing.assert_array_equal(flags[:, start][:, idx], flags)
            for key in np.unique(series):
                j = start[series == key]
                assert (flags[:, j] == flags[:, j[:1]]).all()
    live = z["live"]

    def total(v):
        a = np.zeros((len(start), 10))
        np.add.at(a, idx, v * live)
        return a

    times = total(live)

    def mean(v):
        return total(v) / times.clip(min=1)

    a = z["action"]
    base = z["base"]
    gear = base[:, :, 10]
    weak = gear < 0.6
    with np.load(GRID) as g:
        np.testing.assert_array_equal(r, g["r"])
        first, _, second = g["pos"].T
        answer = g["reply"] == 2
        when = g["delay"][:, 0]

    def who(y, src=True):
        return np.r_[I if src else J, -1][y, None] == np.arange(10)

    opening = who(first)
    assert (opening == z["aux"][:, :, 2]).all()
    dead = z["aux"][:, :, 1]
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, :, 0]
    hit = (gun > 0) & (gun <= 192) & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    sign = np.where(np.arange(10) < 5, 1, -1)
    win = (2 * f.win.to_numpy(dtype=int)[start, None] - 1) * sign
    alert = (a[:, :, 0] > 0) | (a[:, :, 6] > 0) | (a[:, :, 4] > 0)
    retreat = z["move"][:, :, 0] < -0.2
    body = [
        live[start],
        gear[start],
        base[start, :, 8],
        base[start, :, 9],
        times / 12,
        mean(gear),
        mean(weak),
        mean(base[:, :, 8]),
        mean(z["carrier"]),
        mean(base[:, :, 5]),
        mean(base[:, :, 6]),
        mean(z["crowd"][:, :, 0]),
        mean(z["move"][:, :, 0]),
        mean(z["move"][:, :, 4]),
        mean(z["move"][:, :, 6]),
        mean((a[:, :, 0] + a[:, :, 1]) > 0),
        mean((a[:, :, 2] + a[:, :, 3]) > 0),
        mean(a[:, :, 6]),
        mean(a[:, :, 8]),
        mean(a[:, :, 9]),
        mean(a[:, :, 10]),
        mean(a[:, :, 11]),
        mean(alert & retreat),
        mean(alert & hit.any(2)),
    ]
    outcome = [
        total(dead),
        total(dead & weak),
        total(opening),
        total(who(first, False)),
        total(who(second)),
        total(opening & (when[:, None] < 64)),
        total(opening & ~dead),
        total(who(second) & answer[:, None]),
        total(opening & answer[:, None]),
        total(hit.any(2)),
        total(hit.any(1)),
        win,
    ]
    v = np.stack(body + outcome, 2).clip(-3, 3).astype("f")
    assert v.shape == (len(rd), 10, 36)
    return v, series, rd, order, idx


def history(x, demo, rd, order, mode="player"):
    out = np.zeros((len(x), 10, 6, 40), "f")
    for key in np.unique(demo):
        rows = np.flatnonzero(demo == key)
        rows = rows[np.argsort(rd[rows])]
        assert (np.diff(rd[rows]) > 0).all()
        for n, current in enumerate(rows):
            earlier = rows[:n]
            age = rd[current] - rd[earlier]
            if mode == "skip":
                age = age - 1
            valid = age > 0
            align = order[earlier, 0] // 5 == order[current, 0] // 5
            if mode == "same":
                valid &= align
            h = earlier[valid]
            age = age[valid]
            same = align[valid]
            if not len(h):
                continue
            if mode == "side":
                values = x[h]
            else:
                perm = np.argsort(order[h], axis=1)[:, order[current]]
                values = x[h[:, None], perm]
                np.testing.assert_array_equal(order[h[:, None], perm], np.broadcast_to(order[current], perm.shape))
            window = np.searchsorted([1, 2, 3, 4, 8], age)
            for slot in np.unique(window):
                k = window == slot
                out[current, :, slot, :36] = values[k].mean(0)
                out[current, :, slot, 36:] = [1, same[k].mean(), slot / 5, min(k.sum(), 10) / 10]
    return out


def main():
    z = read()
    d = development()[0]
    x, demo, rd, order, idx = rounds(z, d)
    result = {key: history(x, demo, rd, order, key) for key in ("player", "same", "side", "skip")}
    assert not result["player"][rd == 1].any()
    for n in (3, 9, 14, 21):
        changed = x.copy()
        changed[rd >= n] *= -1
        alt = history(changed, demo, rd, order)
        np.testing.assert_array_equal(result["player"][rd <= n], alt[rd <= n])
    np.testing.assert_array_equal(result["player"][rd <= 12], result["side"][rd <= 12])
    print(len(rd), len(np.unique(demo)), len(idx), rd.max(), flush=True)
    np.savez(FILE, r=z["r"], idx=idx, **result)


if __name__ == "__main__":
    main()
