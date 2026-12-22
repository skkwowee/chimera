"""Zirconolite. Temporal controls on sharing gun evidence.

At the later decision update the same static support with individual
eight-tick reports in the original friendly frame. Downweight each
new bin. Alone keeps only the listener's subsequent reports.
Relay keeps only those of others after the initial shared update.
Rotate permutes the sectors of later reports, not initial evidence.
Limited allows only reports through +16. These are optimistic
simulated reports. No attempt to recover what players actually knew.
"""

import numpy as np
from zirconolitebank16 import CACHE, batch, development, mesh_for
from zirconolitebank16 import load as original

BANK = CACHE / "zirconolitetrack-local.npz"


def load():
    z = original()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def variants(log, full, likelihood, cue):
    rows = []
    wrong = []
    for j, t in enumerate((0, 8, 16, 24, 32), 1):
        report = cue[:, :, j, 1]
        rows.append(likelihood(report, t))
        wrong.append(likelihood(np.roll(report, 3, axis=2), t))
    own = sum(rows)
    group = own.sum(1, keepdims=True)
    old = sum(rows[:2]).sum(1, keepdims=True)
    return dict(
        track=full + 0.28 * group,
        alone=full + 0.28 * own,
        relay=full + 0.28 * (group - own),
        rotated=full + 0.28 * sum(wrong).sum(1, keepdims=True),
        limited=full + 0.28 * old,
        private=log + 0.28 * own,
        heavy=full + 0.7 * group,
        light=full + 0.1 * group,
    )


def main():
    z = original()
    arena = development()[0]["map"].to_numpy()[z["r"]]
    out = {k: z[k] for k in ("r", "tick", "v", "exact")}
    for name in np.unique(arena):
        scene, mesh, tri = mesh_for(name)
        ids = np.flatnonzero(arena == name)
        for idx in np.array_split(ids, (len(ids) + 511) // 512):
            for k, v in batch(z, idx, scene, variants).items():
                if k not in out:
                    out[k] = np.zeros((len(arena), 5, v.shape[2]), "f")
                out[k][idx] = v
                assert np.isfinite(v).all()
        print(name, len(ids), flush=True)
        del scene, mesh, tri
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(out)
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
