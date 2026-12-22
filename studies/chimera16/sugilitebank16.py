"""Sugilite. Which living players get closer to the objective together?

Freeze one target at each Iolite read. Before a plant use the bomb
site with greater T access, summed exp(-route/700) over live Ts. After
the plant use distance to the bomb marker. Route to site footprints
uses nav mesh with Euclidean fallback. Before the read sample 1s,
0.5s and 0.25s ago plus the present. Compare to carrying horizontal
momentum for another half second. No future movement enters inputs.

At 1.5s or the last sampled frame before round end a live player
must change access distance by at least 120 units AND move 96 units
in space to count as advancing or withdrawing. Join requires arriving
within 600 with at least one other living teammate there. Hold requires
occupying that radius at both endpoints. Push two means two living
advancers including this player. Casualties use all events up to the
horizon. These are positioning proxies. Development only.
"""

import numpy as np
from anatasebank16 import load, tracks
from grovegrid16 import routes
from history16 import OUT, development
from iolitenet16 import data

FILE = OUT / "sugilitebank-dev-local.npz"
TASK = ("advance", "withdraw", "join", "hold", "push_two", "near", "dead", "break")


def build(z):
    d = development()[0]
    e, _ = load()
    index = {(r, t): i for i, (r, t) in enumerate(zip(e["r"], e["tick"], strict=True))}
    keys, u, rev = np.unique(
        [index[r, t - 32] for r, t in zip(z["r"], z["tick"], strict=True)], return_index=True, return_inverse=True
    )
    n = len(keys)
    row = np.arange(n)
    r = z["r"][u]
    t = z["tick"][u]
    x = tracks(e)[keys]
    now = x[:, 7]
    live = now[:, :, 5] > 0
    order = z["order"]
    np.testing.assert_array_equal(now[rev[:, None], order], z["pos"][:, 2])
    post = now[:, :, 13].max(1) > 0
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant = np.full(len(d), np.inf)
        loc = np.zeros((len(d), 3))
        plant[f["r"]] = f["tick"]
        loc[f["r"]] = f["bomb"]
    np.testing.assert_array_equal(post, t >= plant[r])
    age = np.maximum(0, (t - plant[r]) / 64)
    marker = np.where(post[:, None], loc[r], 0)
    with np.load(OUT / "dahliavalue-items-local.npz") as f:
        lookup = {tuple(k): j for j, k in enumerate(f["kills"])}
        idx = [lookup[k] for k in zip(r, t - 32, z["initiator"][u], z["fallen"][u], strict=True)]
        items = f["fields"][idx] & live[:, :, None]
    assert not items[:, 5:, 0].any()
    # The last observed frame is used only to construct labels.
    off = np.where((x[:, 7:, :, 5] > 0).any(2), np.arange(13), 0).max(1)
    end = x[row, 7 + off]
    alive = live & (z["dead_ext"][u] > 96)
    print(
        "active,post,short,missing",
        live.sum(),
        post.sum(),
        (off < 12).sum(),
        (alive & (end[:, :, 5] == 0)).sum(),
        flush=True,
    )
    assert not (alive & (end[:, :, 5] == 0)).any()
    pace = now[:, :, :2] - x[:, 5, :, :2]
    pace *= np.minimum(1, 62.5 / np.linalg.norm(pace, axis=2).clip(1))[..., None]
    ahead = now.copy()
    ahead[:, :, :2] += pace * 2
    past = x[:, [0, 3, 5, 7]]
    arr = np.concatenate([past, ahead[:, None], end[:, None]], 1)
    dist = routes(d, r, arr)
    score = (np.exp(-dist[:, 3, :5] / 700) * live[:, :5, None]).sum(1)
    site = score.argmax(1)
    chosen = dist[row, :, :, site]
    other = dist[row, :, :, 1 - site]
    bomb = np.linalg.norm(arr[:, :, :, :3] - marker[:, None, None, :], axis=3)
    main = np.where(post[:, None, None], bomb, chosen)
    a, b = main[:, 3], main[:, 5]
    start = (a <= 600) & live
    finish = (b <= 600) & alive
    shift = np.linalg.norm(end[:, :, :3] - now[:, :, :3], axis=2)
    move = (shift >= 96) & alive
    advance = (a - b >= 120) & move
    leave = (b - a >= 120) & move

    def several(flag):
        return np.repeat(flag.reshape(n, 2, 5).sum(2) >= 2, 5, axis=1)

    join = ~start & finish & several(finish)
    hold = start & finish
    push = advance & several(advance)
    threat = finish.reshape(n, 2, 5).any(2)[:, ::-1].repeat(5, axis=1)
    breach = join & threat
    y = np.stack([advance, leave, join, hold, push, finish, live & ~alive, breach], -1)
    assert not (y & ~live[..., None]).any()
    print(TASK, y.sum((0, 1)), flush=True)

    def align(v):
        return v[rev[:, None], order]

    return dict(
        r=z["r"],
        tick=z["tick"],
        site=site[rev],
        post=post[rev],
        age=age[rev].astype("f"),
        items=align(items),
        main=align(main[:, :5].transpose(0, 2, 1)).astype("f"),
        alt=align(other[:, :5].transpose(0, 2, 1)).astype("f"),
        actions=align(y),
        finish=align(b).astype("f"),
        duration=off[rev] * 8,
    )


if __name__ == "__main__":
    np.savez_compressed(FILE, **build(data()))
