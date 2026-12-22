"""Rhenite. Half-second augmentation using all available injuries.

No constraint on deaths between injury and +32 except both teams must
still have someone alive at the pause. Estimate rays at 0,8,16,24,32
and hold last pose and screen for between-tick features. Sounds use
the preceding sampled positions. First quiet damage is only supervised
at the exact +38 clocks. No held game appears in any training window.
No enemy ID enters prediction. The horizon is the original +128.
"""

import numpy as np
import pandas as pd
from citrinebank16 import folds
from history16 import development
from onyxcue16 import angle, frame, norm, rays
from peridotbank16 import OUT
from peridotbank16 import load as original
from refugegrid16 import read
from rhenitebank16 import load as bank

BANK = OUT / "rhenitewide-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def screens(z, x, own):
    valid = (x[:, :, :, 5] > 0).any(2)
    i, t = np.where(valid)
    pos = x[i, t]
    d = development()[0].iloc[z["r"][i]].reset_index(drop=True)
    a, b = rays(d, pos, z["clock"][i] + t / 8)
    possible = np.concatenate([frame(q, q[:, :, 10] > 0)[1] for q in np.array_split(pos, 32)])
    opp = np.arange(10)[None, None, :] // 5 != z["side"][i, None, None]
    clear = a & ~b & possible & (pos[:, :, 14, None] <= 0) & opp
    result = np.zeros((len(x), 5, 5), bool)
    result[i, :, t] = clear.any(2)[np.arange(len(i))[:, None], own[i]]
    return result


def events(z, x, own):
    n = len(x)
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    cnt = hi - lo
    r = np.repeat(np.arange(n), cnt)
    rows = raw[np.arange(len(r)) + (lo + cnt - cnt.cumsum())[r]]
    lag = rows[:, 1] - z["tick"][r]
    use = (lag >= 0) & (lag <= 128)
    r, dt = r[use], lag[use]
    i, j, gun, kind, hp = rows[use, 2:].T
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    step = (kind == 3) & (i >= 0)
    death = (kind == 1) & (j >= 0)
    opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
    hit = opp & (kind == 0) & (hp > 0)
    kill = opp & death
    shot = z["k"][r]

    def first(ok, slot, start=32):
        out = np.full((n, 10), 999)
        m = ok & (dt > start)
        np.minimum.at(out, (r[m], slot[m]), dt[m])
        return out

    u = np.arange(n)
    fall = first(kill & (i == shot), j, -1)[u, z["v"]]
    d = first(death, j)
    labels = {}
    for key, ok, who in [
        ("shot", fire, i),
        ("given", hit, i),
        ("damage", hit, j),
        ("lost", death, j),
        ("frag", kill, i),
        ("hit", hit & (j == shot), i),
        ("finish", kill & (j == shot), i),
    ]:
        labels[key] = first(ok, who)[u[:, None], own]
    labels["trade"] = (labels["finish"] < 999) & (fall[:, None] < labels["finish"]) & (labels["lost"] > 128)
    alive = x[:, -1, :, 5] > 0
    ally = np.arange(10)[None] // 5 == z["side"][:, None]
    labels.update(fall=fall, us=((d <= 128) & alive & ally).sum(1), them=((d <= 128) & alive & ~ally).sum(1))
    bins = np.searchsorted([0, 8, 16, 24, 32, 38], dt)
    history = np.zeros((n, 5, 6, 3), "f")
    for col, (ok, actor) in enumerate([(fire, i), (step, i), (hit, j)]):
        m = (dt <= 32) & ok & (actor // 5 == z["side"][r])
        np.add.at(history, (r[m], actor[m] % 5, bins[m], col), 1)
    m = (dt <= 32) & (fire | step)
    a = r[m]
    source = i[m]
    pose = x[a, dt[m] // 8]
    listen = own[a]
    row = np.arange(len(a))
    me = pose[row[:, None], listen]
    delta = pose[row, source, None, :3] - me[:, :, :3]
    ok = (norm(delta) <= np.where(fire[m], 2000, 1100)[:, None]) & (me[:, :, 5] > 0) & (listen != source[:, None])
    tag = ((a * 6 + bins[m]) * 2 + fire[m]) * 5
    code = tag[:, None] + np.arange(5)
    friendly = listen // 5 == source[:, None] // 5
    masked = np.bincount(code[ok & friendly], minlength=n * 60) > 0
    a0, slot = np.where(ok & ~masked[code])
    yaw = x[a[a0], 0, listen[a0, slot], 3]
    sector = (((angle(delta[a0, slot]) - yaw + 15) // 30) % 12).astype(int)
    sound = np.zeros((n, 6, 2, 5, 12), bool)
    sound.reshape(-1, 12)[code[a0, slot], sector] = True
    labels.update(history=history, sound=sound.transpose(0, 3, 1, 2, 4))
    return labels


def main():
    b = read()
    q = bank()
    m = q["age"] == 0
    a = {k: v[m] for k, v in q.items() if k in ("r", "tick", "side", "v", "win", "ten_k")}
    i = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "v")])
    )
    assert i.min() >= 0
    np.testing.assert_array_equal(a["ten_k"], b["i"][i])
    x = b["x"][i, 5:10]
    np.testing.assert_array_equal(b["off"][5:10], np.arange(0, 33, 8))
    keep = (x[:, -1, :, 5] > 0).reshape(len(i), 2, 5).any(2).all(1)
    x = x[keep]
    n = len(x)
    z = {k: v[keep] for k, v in a.items()}
    z["k"] = z.pop("ten_k")
    z["clock"] = (z["tick"] - b["start"][i[keep]]) / 64
    own = z["side"][:, None] * 5 + np.arange(5)
    u = np.arange(n)
    at = np.minimum(4, np.arange(39) // 8)
    z["x"] = x[u[:, None], :, own][:, :, at]
    z["counts"] = (
        (x[:, :, :, 5] > 0).reshape(n, 5, 2, 5).sum(3)[u[:, None], :, np.c_[z["side"], 1 - z["side"]]][:, :, at]
    )
    z.update(events(z, x, own))
    z["screen"] = screens(z, x, own)[:, :, at]
    z["live"] = z["x"][:, :, -1, 5] > 0
    z["quiet"] = np.zeros_like(z["live"])
    base = original()
    common = {k: np.concatenate([z[k], v]) for k, v in base.items() if not k.startswith(("train_", "test_"))}
    common["exact"] = np.arange(len(common["r"])) >= n
    common.update(folds(development()[0], common["r"]))
    for s in ("strict", "teams", "maps"):
        for tr, te in zip(common["train_" + s], common["test_" + s], strict=True):
            assert not np.intersect1d(common["r"][tr], common["r"][te]).size
    print(n, z["live"].sum(), z["trade"].sum(), (z["hit"] < 999).sum())
    if BANK.exists():
        prev = load()
        assert set(prev) == set(common)
        for k, v in common.items():
            np.testing.assert_array_equal(v, prev[k])
    else:
        np.savez(BANK, **common)


if __name__ == "__main__":
    main()
