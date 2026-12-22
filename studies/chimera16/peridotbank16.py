"""Peridot. Every friendly player at the Onyx +38 checkpoint.

Start with all 1676 wounds containing an initial quiet helper.
Require a player alive on each side at +38. Count outcomes from +39
through +128 or earlier round end. Keep early casualties as context.
Repeat damage to the gun attacker counts. A trade requires their kill
on the wounded player before the reply kill and survival through +128.
Potential screens apply wall, smoke, flash and scope every tick.
Gun and step sectors use 30 degrees and ranges 2000 and 1100. Mask
a listener bin when an ally could account for the sound. Only expose
friendly poses, public counts, anonymous cues and friendly actions.
Attacker identity is used for labels only. All clocks are development.
"""

import numpy as np
from citrinebank16 import folds
from history16 import development
from onyxcue16 import OUT, angle, frame, initial, norm, rays

BANK = OUT / "peridotbank-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def screens(z, x, own):
    valid = (x[:, :, :, 5] > 0).any(2)
    i, t = np.where(valid)
    pos = x[i, t]
    d = development()[0].iloc[z["r"][i]].reset_index(drop=True)
    a, b = rays(d, pos, z["clock"][i] + t / 64)
    possible = np.concatenate([frame(q, q[:, :, 10] > 0)[1] for q in np.array_split(pos, 32)])
    opp = np.arange(10)[None, None, :] // 5 != z["side"][i, None, None]
    clear = a & ~b & possible & (pos[:, :, 14, None] <= 0) & opp
    result = np.zeros((len(x), 5, 39), bool)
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

    def first(ok, slot, start=38):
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
        m = (dt <= 38) & ok & (actor // 5 == z["side"][r])
        np.add.at(history, (r[m], actor[m] % 5, bins[m], col), 1)
    m = (dt <= 38) & (fire | step)
    a = r[m]
    source = i[m]
    pose = x[a, dt[m]]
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
    t, c, ids, g, x, cue = initial()
    _, ix = np.unique(g, return_index=True)
    w = c["g"][ids[ix]]
    z = {k: t[k][w] for k in ("r", "tick", "side", "k", "v", "win", "clock")}
    n = len(w)
    assert n == 1676
    own = z["side"][:, None] * 5 + np.arange(5)
    u = np.arange(n)
    z["x"] = x[u[:, None], :, own]
    z["counts"] = (x[:, :, :, 5] > 0).reshape(n, 39, 2, 5).sum(3)[u[:, None], :, np.c_[z["side"], 1 - z["side"]]]
    z.update(events(z, x, own))
    z["screen"] = screens(z, x, own)
    initial_mask = np.zeros((n, 5), bool)
    j = c["j"][ids] % 5
    initial_mask[g, j] = True
    assert initial_mask.sum() == len(ids)
    now = z["sound"][g, j, 0, 1]
    assert now.sum(1).max() == 1
    np.testing.assert_array_equal((now.argmax(1) * 30 + 180) % 360 - 180, cue)
    z["live"] = z["x"][:, :, -1, 5] > 0
    z["quiet"] = initial_mask & z["live"] & ~z["screen"].any(2) & ~z["history"][:, :, :, 0].any(2)
    assert z["quiet"].sum() == 3194
    for k, q in [("hit", c["hit"][ids]), ("shot", c["shot"][ids]), ("trade", c["y"]["trade"][ids])]:
        mask = z["quiet"][g, j]
        np.testing.assert_array_equal(z[k][g, j][mask], q[mask])
    keep = z["counts"][:, :, -1].min(1) > 0
    del z["k"]
    z = {k: v[keep] for k, v in z.items()}
    z.update(folds(development()[0], z["r"]))
    print(len(z["r"]), z["quiet"].sum(), z["live"].sum(), z["trade"].sum(), (z["hit"] < 999).sum())
    if BANK.exists():
        old = load()
        assert set(old) == set(z)
        for k, v in z.items():
            np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(BANK, **z)


if __name__ == "__main__":
    main()
