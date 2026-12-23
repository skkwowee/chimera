"""Select one current opponent per exposed player without consulting outcomes."""

import numpy as np
from crocoiteeuclasejaderole16 import ACTION, OUT, load
from crocoiteeuclasekiteguard16 import degrees, links, rotate

FILE = OUT / "crocoiteeuclaselarchdata-local.npz"


def main():
    b, z, d, plan = load()
    s = b["s"]
    x = z["x"][s, 4]
    live = b["alive"]
    q, p = np.where(live)
    ct = (1 - p[:, None] // 5) * 5 + np.arange(5)
    dist = np.linalg.norm(x[q[:, None], ct, :3] - x[q, p, None, :3], axis=2)
    vision = z["view"][s, 3]
    aim = links(x, vision, live)
    threat = aim[q[:, None], ct, p[:, None]]
    response = aim[q[:, None], p[:, None], ct]
    rank = (threat + 0.5 * response + 0.25 * np.exp(-dist / 600)) * live[q[:, None], ct]
    pick = rank.argmax(1)
    ix = np.arange(len(p))
    active = (threat[ix, pick] >= 0.25) | (response[ix, pick] >= 0.25) | (dist[ix, pick] <= 650)
    rival = ct[ix, pick][active]
    q, p, pick = q[active], p[active], pick[active]
    assert live[q, rival].all()
    ally = p[:, None] // 5 * 5 + np.arange(5)
    peers = (ally != p[:, None]) & live[q[:, None], ally]
    back = b["give"][q, rival]
    incoming = b["give"][q, p, pick]
    outgoing = b["take"][q, p, pick]
    np.testing.assert_array_equal(back[np.arange(len(p)), p % 5], outgoing)
    np.testing.assert_array_equal(b["take"][q, rival, p % 5], incoming)
    support = np.where(peers, back, 129).min(1)
    down = np.where(b["y"][q, p, pick], b["lag"][q, p], 129)
    dropped = b["lag"][q, rival]
    retaliation = (down <= 64) & (dropped > down) & (dropped <= down + 64)
    cover = (support <= 128) & (support < incoming)
    race = np.stack([support, incoming, outgoing], 1)
    best = race.min(1)
    tied = (best <= 128) & ((race == best[:, None]).sum(1) > 1)
    first = (race == best[:, None]) & ~tied[:, None] & (best[:, None] <= 128)
    print(
        "rows, allies, support, incoming, direct death, reply, ties, first",
        len(q),
        peers.any(1).sum(),
        cover.sum(),
        (incoming <= 128).sum(),
        (down <= 128).sum(),
        retaliation.sum(),
        tied.sum(),
        first.sum(0),
    )

    def snapshot(h, wall=False):
        a = z["x"][s, h]
        v = z["view"][s, h - 1]
        if wall:
            v = v | z["veil"][s, h - 1]
        valid = live & (a[:, :, 5] > 0)
        aligned = links(a, v, valid)
        angle = degrees(a)
        delta = np.linalg.norm(a[q, p, :3] - a[q, rival, :3], axis=1)
        core = np.c_[
            np.ones(len(q)),
            np.log1p(delta / 500),
            np.exp(-delta / 750),
            a[q, p, 5] / 100,
            a[q, rival, 5] / 100,
            a[q, p, 7] / 4500,
            a[q, rival, 7] / 4500,
            peers.sum(1) / 4,
            b["killer"][q] == p,
            b["killer"][q] == rival,
            a[q, p, 14] > 0,
            a[q, rival, 14] > 0,
            aligned[q, p, rival],
            aligned[q, rival, p],
            v[q, p, rival],
            v[q, rival, p],
            np.exp(-angle[q, p, rival] / 25),
            np.exp(-angle[q, rival, p] / 25),
        ]

        def support_to(target):
            j = target[:, None]
            r = q[:, None]
            near = np.exp(-np.linalg.norm(a[r, ally, :3] - a[r, j, :3], axis=2) / 750) * peers
            direct = aligned[r, ally, j] * peers
            rev = aligned[r, j, ally] * peers
            return np.c_[near.max(1), direct.max(1), direct.sum(1), rev.max(1), rev.sum(1)]

        return core, support_to(rival), support_to(rotate(live)[q, rival])

    base, full, wrong = snapshot(4)
    prior, stale, _ = snapshot(1)
    wall, dry, _ = snapshot(4, True)
    with np.load(ACTION) as f:
        motion = f["base"][:, :, :7]
        recent = f["recent"]
        old = f["past"]
    swap = rotate(live)
    out = dict(
        q=q,
        p=p,
        rival=rival,
        peers=peers,
        support=support,
        incoming=incoming,
        outgoing=outgoing,
        down=down,
        retaliation=retaliation,
        cover=cover,
        tied=tied,
        first=first,
        base=base,
        full=full,
        wrong=wrong,
        prior=prior,
        stale=stale,
        wall=wall,
        dry=dry,
        swap=swap[q, rival] != rival,
    )
    for key, u in dict(move=motion, recent=recent, old=old).items():
        out[key] = np.c_[u[q, p], u[q, rival]]
        out[key + "_wrong"] = np.c_[u[q, swap[q, p]], u[q, swap[q, rival]]]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
