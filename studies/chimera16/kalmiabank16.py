"""Kalmia. Merge regular postplant samples with active gun kills.

Full-tick CT transitions, future labels only. At every ongoing pause
with at least one CT alive and no current defuse, name the next CT
observed defusing alive. Three start windows, through two seconds,
through six and later. Conditional outcomes are first hold finishes,
later CT victory and T victory. No attempt is its own category.
Allow a one-tick gap between the last observed hold and the completion
event. Count the lowest slot on a tied start. Duplicate scheduled and
event clocks stay in the same outer fold. Positions, resource flags,
cues and navigation opportunities all stop at the decision time.
"""

import numpy as np
from dahlianet16 import OUT, SPLITS, load
from elderberryvalue16 import CACHE_LINE, ITEM
from fuseclock16 import rounds
from history16 import development
from perception16 import frame

BANK = OUT / "kalmiabank-local.npz"


def data():
    with np.load(BANK) as f:
        return dict(f)


def build():
    d = development()[0]
    z = load()
    with np.load(OUT / "fusepulse-local.npz") as f:
        m = dict(f)
    with np.load(OUT / "fuseupdate-local.npz") as f:
        np.testing.assert_array_equal(m["tick"], f["tick"])
        m["clock"] = f["clock"]
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        kit = f["fields"][:, :, 3]
    a = np.flatnonzero(z["plant"] & (z["remaining"] > 0))
    with np.load(CACHE_LINE) as f:
        np.testing.assert_array_equal(z["kills"][a], f["kills"])
        route = f["site"]
        bomb = f["bomb"]
    x0 = m["x"][:, -2:, :, :15]
    x = np.concatenate([z["x"][a], x0])
    live = x[:, 1, :, 5] > 0
    lens = len(m["r"])
    visible = frame(x0[:, 1], x0[:, 1, :, 10] > 0)[1]
    smoke = m["wall"] & m["smoke"]
    view = visible & m["wall"] & ~smoke & (x0[:, 1, :, 14, None] <= 0)
    extra = dict(
        x=x,
        live=live,
        hero=np.r_[z["i"][a], np.full(lens, -1)],
        idx=np.r_[a, np.full(lens, -1)],
        tick=np.r_[z["tick"][a], m["tick"]],
        r=np.r_[z["r"][a], m["r"]],
        clock=np.r_[z["seconds"][a], m["clock"]],
        active=np.r_[z["active"][a], np.full(lens, False)],
        bomb=np.concatenate([bomb, m["bomb"]]),
        kit=np.concatenate([kit[a], m["x"][:, -1, :, 15] > 0]) & live,
        route=np.concatenate([route, m["route"][:, -1]]),
        view=np.concatenate([z["geom"][a, 1, :, :, 3], view]),
        smoke=np.concatenate([z["geom"][a, 1, :, :, 2], smoke]),
        wall=np.concatenate([z["geom"][a, 1, :, :, 1], m["wall"]]),
    )
    n = len(live)
    tick, r = extra["tick"], extra["r"]
    with np.load(OUT / "islegrid-local.npz") as f:
        ids = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][ids], r)
        for s in SPLITS:
            for p in ("train", "test"):
                q = f[s + "_" + p][:, ids]
                extra[p + "_" + s] = q.T
                np.testing.assert_array_equal(q[:, : len(a)], z[p][s][:, a])
    win = d.win.to_numpy(int)[r]
    age = np.full(n, -1)
    who = np.full(n, 10)
    lag = np.full(n, 9999)
    holding = np.zeros(n, int)
    finish = np.zeros(n, bool)
    wonby = np.full(n, 10)
    switched = np.zeros(n, bool)
    history = np.zeros((n, 10, 4, 6), "f")
    targets = np.zeros((n, 10, 5), int)
    contested = np.zeros(n, bool)
    for row, start, loc, f, e in rounds(d):
        missing = np.flatnonzero((f == 0).all((1, 2)))
        for t in missing:
            assert t > 0
            f[t] = f[t - 1]
        ct = (f[:, 5:, 1] > 0) & (f[:, 5:, 0] > 0)
        complete, closer = np.where(e[:, :, 2])
        for j in np.flatnonzero(r == row):
            t = tick[j] - start
            age[j] = t
            assert 0 <= t < len(f) - 1
            np.testing.assert_array_equal(x[j, 1, :, 5], f[t, :, 0])
            np.testing.assert_allclose(extra["bomb"][j], loc, atol=0.01)
            for u in range(4):
                end = t - 8 * (3 - u)
                if end < 0:
                    continue
                q = slice(max(0, end - 7), end + 1)
                history[j, :, u, :3] = e[q][:, :, [4, 6, 5]].any(0)
                history[j, :, u, 3] = f[max(end - 8, 0), :, 0] > f[end, :, 0]
                for chan, dist, ix in ((4, 2000, 4), (6, 1100, 5)):
                    dt, source = np.where(e[q, :, chan])
                    if len(dt):
                        pos = f[q][dt, :, 2:5]
                        near = np.linalg.norm(pos - pos[np.arange(len(dt)), source, None, :], axis=2) <= dist
                        team = source[:, None] // 5 == np.arange(10) // 5
                        near &= np.arange(10) != source[:, None]
                        history[j, :, u, ix] = (near & ~team).any(0) & ~(near & team).any(0)
            recent = f[t + 1 : t + 129]
            hp = recent[:, :, 0]
            delta = np.linalg.norm(f[t, :, 2:5] - loc, axis=-1) - np.linalg.norm(recent[:, :, 2:5] - loc, axis=-1)
            for col, flag in enumerate(
                [
                    hp[-1] <= 0,
                    hp[-1] < f[t, :, 0],
                    e[t + 1 : t + 129, :, 4].any(0),
                    ((delta >= 120) & (hp > 0)).any(0),
                    ((delta <= -120) & (hp > 0)).any(0),
                ]
            ):
                targets[j, :, col] = flag & live[j]
            if len(complete):
                assert len(complete) == 1
                wonby[j] = closer[0]
            if ct[t].any():
                continue
            next_tick = np.flatnonzero(ct[t + 1 :].any(1))
            if not len(next_tick):
                continue
            b = t + 1 + next_tick[0]
            k = ct[b].argmax()
            stop = np.flatnonzero(~ct[b:, k])
            end = b + stop[0] if len(stop) else len(f)
            who[j] = k + 5
            lag[j] = b - t
            holding[j] = end - b
            contested[j] = (f[b, :5, 0] > 0).any()
            finish[j] = len(complete) > 0 and closer[0] == k + 5 and b <= complete[0] <= end
            switched[j] = ct[end:].any()
    assert (age >= 0).all()
    valid = live[:, 5:].any(1) & ~((x[:, 1, :, 12] > 0) & live).any(1)
    chosen = valid & (who < 10)
    assert live[chosen, who[chosen]].all()
    assert not win[finish].any()
    phase = (lag > 128).astype(int) + (lag > 384)
    value = np.where(finish, 0, 1 + win)
    code = np.where(who == 10, 45, ((who - 5) * 3 + phase) * 3 + value)
    extra.update(
        win=win,
        age=age,
        who=who,
        lag=lag,
        hold=holding,
        finish=finish,
        wonby=wonby,
        switched=switched,
        contested=contested,
        history=history,
        targets=targets,
        code=code,
        valid=valid,
    )
    for name, flag in [
        ("kill", extra["active"]),
        ("regular", extra["idx"] < 0),
        ("wipe", (extra["idx"] >= 0) & ~extra["active"]),
    ]:
        b = flag & valid
        print(
            name,
            flag.sum(),
            b.sum(),
            (b & chosen).sum(),
            (b & finish).sum(),
            (b & ~chosen & (win == 0)).sum(),
            (b & contested).sum(),
            flush=True,
        )
    if BANK.exists():
        prior = data()
        for k, val in extra.items():
            np.testing.assert_array_equal(val, prior[k])
    else:
        np.savez(BANK, **extra)


if __name__ == "__main__":
    build()
