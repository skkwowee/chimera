"""Landmark triplets. Fresh snapshots supply outcome labels only."""

from crocoiteeuclaseberylgatejoint16 import MAP
from crocoiteeuclasesphenenet16 import ANGLE
from crocoiteeuclasesphenepulse16 import FILE as PULSE

FILE_NAME = "crocoiteeuclaseazuritedata-local.npz"
import numpy as np
from crocoiteeuclasesphenenet16 import links
from crocoiteeuclasesphenescore16 import OUT, graph, labels, load


def main():
    b, z, d, _ = load()
    y, v, t, _, tie = labels(b, z)
    f, g, _, _, normal, reply, again = graph(b)
    ix = f.argmax(1)
    n = np.arange(len(ix))
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    start = z["t"][s]

    key = r.astype(np.int64) * 10**8 + start
    uniq, loc, num = np.unique(key, return_index=True, return_counts=True)
    pos = np.searchsorted(uniq, key + t[:, 0]).clip(max=len(uniq) - 1)
    nxt = loc[pos]
    valid = (t[:, 0] <= 128) & ~tie
    ok = valid & (num[pos] == 1) & (key[nxt] == key + t[:, 0])
    i, j, h, rr, ss = links()
    assert (b["killer"][nxt[ok]] == j[ix[ok]]).all()
    follow = g.any(1)
    check = t[nxt, 0] + t[:, 0] <= 128
    assert np.all(check[ok] == follow[ok])
    assert np.all(g[ok & follow] == f[nxt[ok & follow]])
    print(valid.sum(), ok.sum(), np.unique(r[ok]).size)
    from crocoitefeednet16 import degrees

    u = z["x"][s, 4]
    prev = z["x"][s, 1]
    live = b["mask"].reshape(len(n), 50)
    a, l = np.nonzero(live)
    row = np.full(live.shape, -1)
    row[a, l] = np.arange(len(a))
    obs = row[n, ix]
    assert (obs[valid] >= 0).all()
    mask = live[a[:, None], rr[l]] & (h[l] != i[l, None])
    k = h[l]
    p = j[l, None]
    victim = i[l, None]
    q = a[:, None]
    deg = degrees(u)
    cone = (deg <= 55) & (u[:, :, 14, None] <= 0) & z["view"][s, 3]
    before = cone[q, k, p] & mask
    future = cone[nxt[:, None], h[ix], j[ix, None]] & b["mask"][nxt, j[ix]]
    minus = z["x"][s, 3]
    assert z["off"][3] == -1
    prior = (degrees(minus) <= 55) & (minus[:, :, 14, None] <= 0) & z["view"][s, 2]
    earlier = prior[nxt[:, None], h[ix], j[ix, None]] & mask[obs]
    answer = g[n[:, None], rr[ix]]
    assert np.array_equal(answer.any(1), y)

    def distance(x, x1, x2):
        return np.linalg.norm(x[q, x1, :3] - x[q, x2, :3], axis=2)

    d0 = distance(u, k, p)
    dv = distance(u, k, victim)

    def gain(a, b):
        return np.tanh((a - b) / 60)

    aim = np.exp(-deg[q, k, p] / 30)
    oldaim = np.exp(-degrees(prev)[q, k, p] / 30)
    with np.load(MAP) as m:
        side = m["side"].any(-1).reshape(-1, 50)[q, rr[l]]
    with np.load(ANGLE) as m:
        arc = m["angle"][a, l]
    fixed = [
        np.ones_like(d0),
        np.exp(-d0 / 650),
        np.exp(-dv / 450),
        np.broadcast_to(np.exp(-distance(u, victim, p) / 650), d0.shape),
        aim,
        np.exp(-deg[q, p, k] / 30),
        before,
        z["view"][s, 3][q, k, p],
        side,
        z["veil"][s, 3][q, k, p],
        u[q, k, 14] > 0,
        np.broadcast_to((u[q, p, 14] > 0), d0.shape),
        arc,
        np.exp(-deg[q, k, victim] / 30),
    ]
    move = [gain(distance(prev, k, p), d0), gain(distance(prev, k, victim), dv), aim - oldaim]

    def speed(who):
        return np.broadcast_to(np.tanh(np.linalg.norm(u[q, who, :3] - prev[q, who, :3], axis=-1) / 50), d0.shape)

    move.extend([speed(k), speed(p), speed(victim)])

    def stack(parts):
        return np.stack(parts, axis=-1).astype("f")

    with np.load(PULSE) as m:
        cues = {key: m[key][a, l] for key in m.files}
    perm = np.broadcast_to(np.arange(5), mask.shape).copy()
    for jump in range(4, 0, -1):
        tmp = (np.arange(5) + jump) % 5
        perm = np.where(mask[:, tmp], tmp, perm)
    print(
        len(a),
        mask.sum(),
        ok.sum(),
        (future & ~before[obs] & ok[:, None]).sum(),
        (future & ok[:, None] & ~mask[obs]).sum(),
    )
    np.savez(
        FILE,
        a=a,
        l=l,
        obs=obs,
        ok=ok,
        valid=valid,
        mask=mask,
        before=before,
        future=future,
        earlier=earlier,
        answer=answer,
        fixed=stack(fixed),
        motion=stack(move),
        perm=perm,
        **cues,
    )


FILE = OUT / FILE_NAME
if __name__ == "__main__":
    main()
