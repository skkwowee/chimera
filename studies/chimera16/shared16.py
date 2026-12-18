"""Separate simultaneous coverage of a predicted victim from teammate-only sight."""

import numpy as np
from covervalue16 import main
from firstrike16 import I, J
from history16 import OUT


def recipes(h, support):
    yield "direct", None
    yield "support", support
    rest = support[..., [1, 3, 4, 5, 6, 7]]
    yield "omit", rest
    view = np.load(OUT / "pastview-local.npz")["possible"]
    visible = view[:, -2:, I, J].transpose(0, 2, 1)
    ally = support[..., [0, 2]]
    common = ally * visible
    alone = ally * ~visible
    np.testing.assert_array_equal(common + alone, ally)
    yield "common", np.dstack([rest, common])
    yield "alone", np.dstack([rest, alone])
    yield "separate", np.dstack([rest, common, alone])
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    ids = np.broadcast_to(np.arange(50), valid.shape)
    for mode in ("rotate", "matched"):
        alt = ids.copy()
        for k in (4, 3, 2, 1):
            dest = I * 5 + (J + k) % 5
            ok = valid & valid[:, dest]
            if mode == "matched":
                ok &= (visible == visible[:, dest]).all(2)
            alt = np.where(ok, dest, alt)
        np.testing.assert_array_equal(np.sort(alt, axis=1), ids)
        moved = np.take_along_axis(ally, alt[..., None], 1)
        np.testing.assert_array_equal(
            (moved * valid[..., None]).reshape(-1, 10, 5, 2).sum(2),
            (ally * valid[..., None]).reshape(-1, 10, 5, 2).sum(2),
        )
        if mode == "matched":
            np.testing.assert_array_equal(
                (moved * visible * valid[..., None]).sum(1), (common * valid[..., None]).sum(1)
            )
        print(mode, "changed", ((moved != ally).any(2) & valid).sum(), flush=True)
        yield mode, np.dstack([rest, moved])
    peers = I[:, None] // 5 * 5 + (I[:, None] + np.arange(1, 5)) % 5
    earlier = view[:, -2, peers, J[:, None]]
    now = view[:, -1, peers, J[:, None]]
    persistent = (earlier & now).sum(2)
    assert (persistent <= ally.min(2)).all()
    yield "persistence", np.dstack([support, persistent]).astype("f")
    ids = np.broadcast_to(np.arange(4), earlier.shape)
    active = live[:, peers]
    index = ids.copy()
    for s in (3, 2, 1):
        index = np.where(active & np.roll(active, -s, axis=2), (ids + s) % 4, index)
    shifted = np.take_along_axis(earlier, index, 2)
    np.testing.assert_array_equal(shifted.sum(2), earlier.sum(2))
    yield "shift_persistence", np.dstack([support, (shifted & now).sum(2)]).astype("f")
    yield (
        "acquisition",
        np.dstack([support, common[:, :, 1] * (~visible[:, :, 0]), (now & ~earlier).sum(2) * visible[:, :, 1]]).astype(
            "f"
        ),
    )


if __name__ == "__main__":
    main(recipes, "sharedsight")
