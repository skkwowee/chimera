"""Cassiterite. Link the first two opposing gun kills after each pause.

Mark the second distinct tick only when the first and second gun kills
are both unique within five seconds. Other causes of death still enter
the five-second casualty margin. Identify the second killer taking the
first killer out within 96 ticks and surviving that tick, and whether
the same side scored twice. Keep ambiguous and empty reads as nulls.
Development only.
"""

import numpy as np
from lazulitescore16 import OUT, setup

FILE = OUT / "cassiteriteflow-events-local.npz"


def build():
    z, b, u, _, _ = setup()
    n = len(u)
    r = z["r"][u]
    t = z["tick"][u]
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    _, tick, s, v, gun, kind, _ = raw.T
    event = raw[(gun == 1) & (kind == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)]
    lo, hi = np.searchsorted(event[:, 0], [r, r + 1])
    who = np.full(n, 10)
    gone = np.full(n, 10)
    lag = np.full(n, 999)
    tie = np.zeros(n, bool)
    for i, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, v, *_ = event[l:h].T
        dt = tick - t[i]
        ok = (dt > 0) & (dt <= 320)
        if b["a"][i] >= 10:
            continue
        hit = dt[ok].min()
        assert hit == b["lag"][i] and (dt == hit).sum() == 1
        more = ok & (dt > hit)
        if not more.any():
            continue
        second = dt[more].min()
        select = dt == second
        if select.sum() != 1:
            tie[i] = True
            continue
        who[i] = s[select][0]
        gone[i] = v[select][0]
        lag[i] = second
    valid = who < 10
    assert not (valid & ((who == b["v"]) | (gone == b["v"]))).any()
    edge = who * 5 + gone % 5
    pair = edge[:, None] == np.arange(50)
    assert not (pair & ~b["possible"]).any()
    same = (who // 5 == b["a"] // 5) & valid
    repeat = (who == b["a"]) & valid
    fall = (gone == b["a"]) & valid
    trade = fall & (who == b["reply"])
    back = valid & ~same
    assert not (trade & (lag > b["lag"] + 96)).any()
    y = np.stack(
        [
            pair,
            pair & trade[:, None],
            pair & same[:, None],
            pair & back[:, None],
            pair & fall[:, None],
            pair & repeat[:, None],
        ],
        -1,
    )
    kept = b["y"][..., 3].any(1)
    first = b["a"] < 10
    print("reads second ties", n, valid.sum(), tie.sum())
    for name, mask in dict(
        single=first & ~valid,
        repeat=repeat,
        other=same & ~repeat,
        trade=trade,
        late=fall & ~trade,
        elsewhere=back & ~fall,
    ).items():
        print(
            name,
            mask.sum(),
            kept[mask].sum(),
            ((b["a"][mask] < 5) == b["win_t"][mask]).sum(),
            (b["action"][mask] >= 64).sum(),
        )
    return dict(u=u, who=who, gone=gone, lag=lag, tie=tie, y=y)


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
