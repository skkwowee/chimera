"""Hold geometry fixed and vary which teammate supplies the extra aim interactions."""

import numpy as np
from bearingscore16 import main as score
from fadehit16 import builder as original
from firstrike16 import I, J, angles, main
from history16 import OUT
from social16 import peer_index


def builder(h):
    valid, old = original(h)
    control = old["control"]
    own = old["assigned"][..., control.shape[-1] :]
    rotated = old["rotated"][..., control.shape[-1] :]
    del old
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    rev = np.argsort(peer, axis=1)
    row = np.arange(len(h))[:, None]
    now = angles(h[:, -1])[1]
    then = angles(h[:, -2])[1]
    out = {k: own.copy() for k in ("reverse", "mean", "wrong", "single", "multi")}
    for k, (i, j) in enumerate(((I, J), (J, I))):
        start = 5 * k
        late = own[..., start]
        regain = control[..., control.shape[-1] - 10 + 5 * k + 2]
        mask = np.stack([late, late, regain], -1)
        team = live.reshape(len(h), 2, 5).sum(2)[:, i // 5]
        alone = team == 1
        idx = slice(start + 2, start + 5)

        def values(a, b, row=row, mask=mask):
            return mask * np.stack([now[row, a, b], then[row, a, b], then[row, a, b]], -1)

        np.testing.assert_allclose(values(i, j), own[..., idx], atol=1e-6)
        np.testing.assert_allclose(values(peer[:, i], j), rotated[..., idx], atol=1e-6)
        out["reverse"][..., idx] = values(rev[:, i], j)
        out["single"][..., idx] = own[..., idx] * alone[..., None]
        out["multi"][..., idx] = rotated[..., idx] * (~alone[..., None])
        for name, b in (("mean", j), ("wrong", peer[:, j])):
            avg = np.zeros_like(own[..., idx])
            for shift in range(1, 5):
                a = i // 5 * 5 + (i + shift) % 5
                avg += values(a, b) * live[:, a, None]
            avg /= np.maximum(1, team - 1)[..., None]
            out[name][..., idx] = np.where(alone[..., None], own[..., idx], avg)
    return valid, {k: np.dstack([control, z]) for k, z in out.items()}


if __name__ == "__main__":
    main(builder, "fadepool", horizon=320)
    for split in ("teams", "maps"):
        path = OUT / f"fadepool-{split}-local.npz"
        q = dict(np.load(path))
        q.update(dict(np.load(OUT / f"fadehit-{split}-local.npz")))
        np.savez(path, **q)
    score(
        "fadepool",
        "fadepool",
        [("late", x) for x in ("assigned", "rotated", "reverse", "mean", "single", "multi")]
        + [("wrong", "mean"), ("assigned", "mean"), ("reverse", "rotated"), ("single", "rotated")],
    )
