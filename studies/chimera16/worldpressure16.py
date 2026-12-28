"""Do other living teammates threaten the same opponent? Spectator development only."""

import numpy as np
from worldburstpair16 import events, main, rotate, tempo
from worldkillrays16 import elapsed
from worldopenrisk16 import degrees, rays


def extension(frame, now, g, a, b, hard, emit, clear, aligned):
    shots, hp = events(frame, emit)
    live = now[:, :, 5] > 0
    slots = np.arange(10)
    mates = live[g] & (slots // 5 == a[:, None] // 5) & (slots != a[:, None])
    assert not mates[np.arange(len(a)), a].any()
    peer = rotate(live)
    h = peer[g, a]
    j = peer[g, b]
    assert live[g, h].all() and live[g, j].all()

    def damage(i, t):
        return np.c_[hp[g, i, t], hp[g, t, i]]

    def support(t):
        return np.c_[(hp[g, :, t] * mates).sum(1), (hp[g, t, :] * mates).sum(1)]

    own = damage(a, b)
    same = support(b)
    away = support(j)
    np.testing.assert_allclose(own + same, np.c_[hp[g, :, b].sum(1), hp[g, b, :].sum(1)])
    rhythm = tempo(shots)
    common = np.c_[hard, rhythm[g, a], rhythm[g, b]]
    full = np.c_[common, own]
    pressure = np.c_[full, same]
    recent = (emit[g, :, 1] & mates).sum(1)
    dist = np.linalg.norm(now[g, :, :3] - now[g, a, None, :3], axis=2)
    context = np.c_[full, mates.sum(1), recent, (np.exp(-dist / 500) * mates).max(1)]
    _, age = elapsed(frame, np.arange(len(frame)), frame.trigger_tick.to_numpy() + 32)
    wall, fog = rays(frame, now, age / 64)
    np.testing.assert_array_equal(clear, wall[g, a, b] & ~fog[g, a, b])
    aim = np.exp(-degrees(now) / 16)
    ready = wall & ~fog & (now[:, :, 14, None] < 0.1)

    def angle(t):
        delta = now[g, :, :3] - now[g, t, None, :3]
        direction = delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(1)
        dot = (direction * direction[np.arange(len(a)), a, None]).sum(2).clip(-1, 1)
        available = mates & ready[g, :, t]
        weight = available * aim[g, :, t]
        return np.c_[available.sum(1), weight.max(1), (weight * (1 - dot)).max(1)]

    cover = angle(b)
    wrong = angle(j)
    bank = dict(
        hard=hard,
        full=full,
        pressure=pressure,
        away=np.c_[full, away],
        peer=np.c_[common, damage(h, b)],
        other=np.c_[common, damage(a, j)],
        context=context,
        cover=np.c_[context, cover],
        wrong=np.c_[context, wrong],
        combined=np.c_[context, cover, same],
    )
    refs = dict(
        pressure="full",
        away="pressure",
        peer="full",
        other="full",
        context="full",
        cover="context",
        wrong="cover",
        combined="cover",
    )
    groups = dict(
        all=np.ones(len(a), bool),
        own=own.sum(1) > 0,
        support=same.sum(1) > 0,
        shared=(own.sum(1) > 0) & (same.sum(1) > 0),
        changed_peer=(own != damage(h, b)).any(1),
        changed_enemy=(own != damage(a, j)).any(1),
        changed_support=(same != away).any(1),
        multi=clear & ready[g, a, b] & (cover[:, 0] > 0),
        alternate=j != b,
        other_fire=recent > 0,
    )
    return bank, groups, refs


if __name__ == "__main__":
    main(extension=extension, output="worldpressure16")
