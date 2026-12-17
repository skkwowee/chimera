"""Test whether held-item transitions forecast which player damages which opponent."""

import numpy as np
from firstrike16 import I, J, main
from gazeedge16 import attention
from history16 import OUT
from perception16 import builder, peer_index


def recipes(h):
    valid, models = builder(h)
    base = models["both"]
    del models
    focus, _ = attention(h)
    state = np.load(OUT / "readystate-local.npy")
    assert state.shape == (*h[:, -5:, :, 5].shape, 3)
    live = h[:, -1, :, 5] > 0
    assert not state[:, -1][~live].any()
    kind, ammo, reload = state.transpose(3, 0, 1, 2)
    assert np.isin(reload, [-1, 0, 1]).all()
    item = kind[:, -1]
    clip = ammo[:, -1]
    now = np.stack(
        [*(item == i for i in range(5)), clip < 0, clip == 0, (clip > 0) & (clip <= 3), clip.clip(0, 30) / 30], -1
    ).astype("f")
    extra = np.stack(
        [
            reload[:, -1] == 1,
            reload[:, -1] < 0,
            (reload[:, :-1] == 1).any(1),
            item != kind[:, -2],
            (item >= 4) & (kind[:, -2] == 2),
            (item >= 4) & (kind[:, :-1] == 2).any(1),
            (item == kind[:, -2]) & (clip < ammo[:, -2]),
        ],
        -1,
    ).astype("f")
    perm = np.broadcast_to(np.arange(10), live.shape).copy()
    for k in range(6):
        mask = live & (item == k)
        perm[mask] = peer_index(mask)[mask]
    np.testing.assert_array_equal(np.take_along_axis(item, perm, 1), item)
    alt = np.take_along_axis(extra, perm[..., None], 1)
    fixed = np.dstack([base, focus, now[:, I], now[:, J]])
    return valid, dict(
        held=fixed, ready=np.dstack([fixed, extra[:, I], extra[:, J]]), peer=np.dstack([fixed, alt[:, I], alt[:, J]])
    )


if __name__ == "__main__":
    main(recipes, "readyhit", horizon=320)
