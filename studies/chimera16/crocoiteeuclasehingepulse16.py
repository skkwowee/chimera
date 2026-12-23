"""Test detailed cue order and resource thresholds as direction predictors."""

import numpy as np
from crocoiteeuclasedriftslot16 import rotate
from crocoiteeuclasehingeduel16 import OUT, SPLITS, G, R, T, V, contrasts, data, load, predict, store


def histories(b, z, f, lag):
    with np.load(OUT / "popfire-local.npz") as hist:
        r, t, src, dst, gun, kind, _ = hist["events"].T
    u = b["s"]
    read = z["t"][u] + 224 - lag
    rid = z["r"][u].astype(np.int64)

    def times(mask, who, pair=False):
        scale = 100 if pair else 10
        actor = src * 10 + dst if pair else who
        ix = 10 * G + V if pair else np.arange(10)
        key = (scale * rid[:, None] + ix) * 10**7 + read[:, None]
        valid = mask & (who >= 0) & (who < 10)
        if pair:
            valid &= (dst >= 0) & (dst < 10)
        events = np.sort((scale * r[valid].astype(np.int64) + actor[valid]) * 10**7 + t[valid])
        pos = np.searchsorted(events, key, "right")
        delay = np.where(pos > 0, key - events[pos - 1], 999)
        prev = np.where(pos > 1, key - events[pos - 2], 999)
        return delay.clip(0, 256), prev.clip(0, 256)

    shot, last = times(kind == 2, src)
    step, _ = times(kind == 3, src)
    hurt, _ = times(kind == 0, dst)
    deal, _ = times((kind == 0) & (gun == 1), src)
    hit, _ = times((kind == 0) & (gun == 1), src, True)

    def signal(x):
        return np.exp(-x / 12)

    burst = (last - shot <= 10) * signal(shot)
    response = (shot <= step) * (step - shot <= 20) * signal(shot)
    own = np.stack(
        [
            signal(shot),
            signal(step),
            signal(hurt),
            signal(deal),
            np.exp(-shot / 3),
            np.exp(-hurt / 3),
            burst,
            response,
            signal(shot) * (hurt < shot),
            signal(shot) * (deal == shot),
        ],
        2,
    )
    alive = f["mask"].reshape(len(read), 10, 5).any(2)
    anyshot = signal(shot) * alive
    ally = anyshot.reshape(-1, 2, 5).sum(2).repeat(5, 1) - anyshot
    directed = np.stack(
        [
            signal(hit),
            signal(shot[:, G]) * (hit > shot[:, G]),
            signal(hit) * (shot[:, V] < hit),
            signal(hit) * ally[:, G],
            signal(step[:, V]) * (shot[:, G] <= step[:, V]),
            signal(shot[:, V]) * (shot[:, G] < shot[:, V]),
        ],
        2,
    )
    p = rotate(alive)
    row = np.arange(len(read))[:, None]
    return own[:, G[T]] - own[:, V[T]], directed[:, T] - directed[:, R], own[row, p[:, G[T]]] - own[row, p[:, V[T]]]


def main():
    b, z, _, _ = load()
    f = data()
    base = dict(contrasts(f))["full"]
    state = f["state"]
    hp = state[:, :, 4]
    gear = state[:, :, 5]
    armor = state[:, :, 6]
    v = np.stack(
        [np.sqrt(hp), hp < 0.2, hp < 0.35, hp < 0.6, gear < 0.25, gear > 0.8, armor > 0, hp * gear, hp * armor], 2
    )
    threshold = v[:, T] - v[:, R]
    own, edge, wrong = histories(b, z, f, 0)
    old, stale, _ = histories(b, z, f, 32)
    out = {}
    for name, extra in (
        ("threshold", threshold),
        ("pulse", own),
        ("misplaced", wrong),
        ("order", np.dstack([own, edge])),
        ("past", np.dstack([old, stale])),
        ("blend", np.dstack([own, edge, threshold])),
    ):
        for split in SPLITS:
            out[split + "_" + name] = predict(b, f, np.dstack([base, extra]), split, 100)
        print(name)
    np.savez(store("pulse"), **out)


if __name__ == "__main__":
    main()
