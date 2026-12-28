"""Post-kill emissions and damage on a matched survivor cohort. Development only."""

from functools import partial

import numpy as np
from history16 import OUT
from worldkillreact16 import main, select, trigger


def cues(log, old, new, delay, r, q, tick, shooter, peer, u, i, j, features, context, *, extension=None, cutoff=None):
    cutoff = delay // 2 if cutoff is None else cutoff
    assert 0 < cutoff < delay
    with np.load(OUT / "demosound-local.npz") as z:
        audio = z["available"][r].astype(bool)
    live = new[:, :, 5] > 0
    emit = np.zeros((len(q), 10, 2, 2))
    damage = np.zeros((len(q), 10, 10, 2))
    swap = np.broadcast_to(np.arange(10), live.shape).copy()
    for n in q:
        for team in (0, 1):
            actors = np.flatnonzero(live[n] & (np.arange(10) // 5 == team) & (np.arange(10) != shooter[n]))
            assert len(actors) >= 2
            swap[n, actors] = np.roll(actors, 1)
        lo, hi = np.searchsorted(log[:, 0], [r[n], r[n] + 1])
        _, stamp, s, h, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[n]
        window = (dt > 0) & (dt <= delay)
        assert not (window & (kind == 1)).any()
        source = window & (s >= 0) & (s < 10) & live[n, s.clip(0, 9)]
        for channel, m in enumerate([(kind == 2) & (gun == 1), (kind == 3) & audio[n]]):
            x = source & m
            actor, time = np.unique(np.c_[s[x], dt[x]], axis=0).T
            np.add.at(emit[n, :, channel], (actor, (time > cutoff).astype(int)), 1)
        x = (
            source
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (h >= 0)
            & (h < 10)
            & live[n, h.clip(0, 9)]
            & (h // 5 != s // 5)
        )
        np.add.at(damage[n], (s[x], h[x], (dt[x] > cutoff).astype(int)), hp[x] / 100)
    assert (swap[q, shooter] == shooter).all() and live[u, swap[u, i]].all()
    assert not emit[~audio, :, 1].any()
    print(
        "available,fire,step,damage reads",
        audio.sum(),
        *[x.reshape(len(q), -1).any(1).sum() for x in (emit[:, :, 0], emit[:, :, 1], damage)],
        flush=True,
    )

    def encode(a, b, part=None):
        f, g = (emit.sum(-1), damage.sum(-1)) if part is None else (emit[..., part], damage[..., part])
        return np.c_[
            np.log1p(f[u, a, 0]),
            np.log1p(f[u, b, 0]),
            np.log1p(f[u, a, 1]),
            np.log1p(f[u, b, 1]),
            g[u, a, b],
            g[u, b, a],
            g.sum(1)[u, a],
            g.sum(1)[u, b],
        ]

    x = encode(i, j)
    other = encode(swap[u, i], swap[u, j])
    early, late = encode(i, j, 0), encode(i, j, 1)

    def equipment(state):
        v = np.stack([state[:, :, 5] / 100, state[:, :, 8].clip(0, 30) / 30, state[:, :, 9]], 2)
        return np.c_[v[u, i], v[u, j]]

    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "origin", "reaction")}
    geom = bank["reaction"]
    ready = np.c_[geom, equipment(new)]
    full = np.c_[ready, x]
    bank.update(
        raw=np.c_[geom, x],
        ready=ready,
        old=np.c_[geom, equipment(old)],
        fire=np.c_[ready, x[:, :2]],
        step=np.c_[ready, x[:, 2:4]],
        damage=np.c_[ready, x[:, 4:]],
        sound=np.c_[ready, x[:, :4]],
        nostep=np.c_[ready, x[:, :2], x[:, 4:]],
        full=full,
        wrong=np.c_[ready, other],
        early=np.c_[ready, early],
        late=np.c_[ready, late],
        timed=np.c_[ready, early, late],
    )
    tests = (
        [("full", k) for k in ("reaction", "ready", "fire", "step", "damage", "sound", "nostep", "wrong", "raw")]
        + [(k, "ready") for k in ("fire", "step", "damage")]
        + [("raw", "reaction"), ("ready", "reaction"), ("ready", "old"), ("late", "early"), ("timed", "full")]
    )
    summary = np.zeros((len(q), 14))
    np.maximum.at(summary, u, np.c_[equipment(new), x])
    values = [("full", "direct"), ("full", "reaction"), ("ready", "direct"), ("raw", "direct")]
    if extension is not None:
        return extension(bank, np.c_[context, summary], shooter, u, i, j, swap, encode, early, late)
    return bank, np.c_[context, summary], tests, values


if __name__ == "__main__":
    main(partial(trigger, landmark=partial(select, extension=cues), output="worldkillcue16"), edges=True)
