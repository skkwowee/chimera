"""One row per survivor. Compare threats, overlapping fire and developing support."""

import numpy as np
from crocoiteeuclasejaderole16 import ACTION, OUT, load
from crocoiteeuclasekiteguard16 import links, rotate
from crocoitefeednet16 import events

FILE = OUT / "crocoiteeuclasemistdata-local.npz"


def main():
    b, z, _, _ = load()
    s = b["s"]
    live = b["alive"]
    q, p = np.where(live)
    i = np.arange(10)
    u = z["x"][s, 4]
    rivals = i // 5 != p[:, None] // 5
    peers = (~rivals) & (i != p[:, None]) & live[q]
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    recent = count("shot", -17, -1) > 0
    old = count("shot", -49, -33) > 0
    step = count("step", -17, -1) > 0
    give = count("give", -17, -1) > 0

    def snap(h, clear=False):
        x = z["x"][s, h]
        vis = z["view"][s, h - 1]
        if clear:
            vis = vis | z["veil"][s, h - 1]
        a = links(x, vis, live & (x[:, :, 5] > 0))
        return a, vis

    a, v = snap(4)
    before, pv = snap(1)
    dry, dv = snap(4, True)
    dist = np.linalg.norm(u[q, p, None, :3] - u[q, :, :3], axis=2)
    near = np.exp(-dist / 700) * rivals * live[q]
    risk = a[q, :, p] * rivals
    attack = a[q, p] * rivals
    score = risk + 0.5 * attack + 0.25 * near
    j = np.argmax(score, 1)
    assert live[q, j].all() and (p // 5 != j // 5).all()
    swap = rotate(live)
    bad = swap[q, j]

    def top(x):
        return x.max(1)

    def agg(x):
        return np.c_[top(x), x.sum(1) - top(x)]

    with np.load(ACTION) as f:
        move = f["base"][:, :, :7]
        cue = f["recent"]
    base = np.c_[
        np.ones(len(q)),
        p < 5,
        b["killer"][q] == p,
        u[q, p, 5] / 100,
        u[q, p, 6] / 100,
        u[q, p, 7] / 4500,
        u[q, p, 14] > 0,
        peers.sum(1) / 4,
        (rivals * live[q]).sum(1) / 5,
        agg(near),
        top(np.exp(-dist / 700) * peers),
    ]

    def sight(a, v):
        return np.c_[
            agg(a[q, :, p] * rivals),
            agg(a[q, p] * rivals),
            agg(v[q, :, p] * rivals * live[q]),
            agg(v[q, p] * rivals * live[q]),
        ]

    def support(a, j):
        toward = a[q, :, j] * peers
        back = a[q, j] * peers
        return np.c_[agg(toward), agg(back), top(toward) * top(risk), top(back) * top(risk)]

    def activity(flag):
        return np.c_[flag[q, p], top(flag[q] * risk), top(flag[q] * attack), top(flag[q] * a[q, :, j] * peers)]

    toward = a[q, :, j] * peers
    prior = before[q, :, j] * peers
    silence = ~recent[q]
    opening = toward * (prior == 0) * silence
    active = toward * recent[q]
    terms = np.c_[
        top(opening),
        top(active),
        top(prior),
        top(toward * silence),
        top(prior * (toward == 0)),
        top(opening) * top(risk),
    ]
    lost = b["y"].any(2)
    assert not lost[~live].any()
    lag = b["lag"][q, p]
    assert np.array_equal(lost[q, p], lag <= 128) and (lag > 0).all()
    target = lost[q, p]
    offender = (1 - p // 5) * 5 + b["y"][q, p].argmax(1)
    killed = b["lag"][q, offender]
    reply = (lag <= 64) & (killed > lag) & (killed <= lag + 64) & (killed <= 128)
    print(len(q), target.sum(), (lag <= 64).sum(), reply.sum(), (top(opening) > 0).sum(), cue.shape, lag.max())
    np.savez(
        FILE,
        q=q,
        p=p,
        j=j,
        lag=lag,
        reply=reply,
        base=base,
        view=sight(a, v),
        dry=sight(dry, dv),
        stale=sight(before, pv),
        support=support(a, j),
        wrong=support(a, bad),
        prior=support(before, j),
        motion=move[q, p],
        cue=cue[q, p],
        terms=terms,
        shot=activity(recent),
        old=activity(old),
        step=activity(step),
        damage=activity(give),
        peer=activity(recent[np.arange(len(s))[:, None], swap]),
    )


if __name__ == "__main__":
    main()
