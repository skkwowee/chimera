"""Axinite. A sound report is available only once the bin has closed.

Each helper has current personal sectors. Delay other listeners by
16 ticks. At +32 and +38 the most recent complete eight-tick bin
available that way ends at +16. Buffer keeps the injury report and
the two following complete bins. Last keeps only the most recent
nonempty of those three per sender. Late keeps only +9..16.
Never let the listener send information to itself. Pose and wound
telemetry remain immediate. Simulated audio only.
"""

import numpy as np
from zirconolitebank16 import CACHE, batch, development, mesh_for
from zirconolitebank16 import load as original

BANK = CACHE / "axinitebank-local.npz"


def load():
    z = original()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "exact"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def variants(log, full, likelihood, cue):
    rows = [log]
    for j, t in enumerate((0, 8, 16, 24, 32), 1):
        rows.append(likelihood(cue[:, :, j, 1], t))

    def others(v):
        return v.sum(1, keepdims=True) - v

    own = log + 0.28 * sum(rows[1:])
    received = 0.72 * log + 0.28 * (rows[1] + rows[2])
    latest = np.zeros_like(log)
    for j in range(3):
        latest = np.where(cue[:, :, j, 1].any(2)[:, :, None], rows[j], latest)
    rotated = sum(
        (0.72 if j == 0 else 0.28) * likelihood(np.roll(cue[:, :, j, 1], 3, axis=2), t) for j, t in enumerate((0, 0, 8))
    )
    phase = np.arange(len(log))[:, None, None] * 101 + np.arange(5)[None, :, None] * 47
    keep = ((phase * 73 + 19) % 157) < 79
    return dict(
        buffer=own + others(received),
        last=own + 0.72 * others(latest),
        personal=own,
        instant=own + others(0.72 * log + 0.28 * sum(rows[1:])),
        late=own + 0.72 * others(rows[2]),
        injury=own + 0.72 * others(log),
        delay8=own + others(received + 0.28 * rows[3]),
        rotate=own + others(rotated),
        drop=own + others(received * keep),
        thin=own + 0.28 * others(rows[2]),
        none=0 * own,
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
