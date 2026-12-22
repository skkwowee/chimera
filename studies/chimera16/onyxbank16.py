"""Onyx. Rebuild the Nephrite +38 risk set for held helper forecasts.

Development only. Recheck every original wound and helper against
Malachite. Through +32 only we sample potential opponent screens every
eight ticks. Select a still living helper with no discharge through +38.
Facing and displacement are cut exactly at +38. Peer is a different
living helper's relative sector if unambiguous. Opponents supply
outcomes and eligibility only. No forecast receives enemy coordinates.
"""

import numpy as np
from malachitecue16 import FILE, A, setup
from malachitereact16 import OUT
from malachitereact16 import load as source
from nephritecue16 import intervals, sights

BANK = OUT / "onyxbank-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def main():
    z, t, c, *rest = setup()
    z.update(last=intervals(z, -7, 0), pre=intervals(z, -15, 0))
    sights(z)
    a = source()
    m = a["flank"]
    for k, j in zip(
        ("r", "tick", "j", "v", "sign", "hit", "shot", "lost", "initial"),
        ("r", "stamp", "actor", "ally", "cue", "hit", "gun", "death", "initial"),
        strict=True,
    ):
        np.testing.assert_array_equal(a[k][m], z[j] if j != "initial" else z["sub"][j])
    with np.load(FILE) as f:
        pos = f["pos"][:, :79]
    ok = z["sub"]["initial"] & z["unengaged"] & (z["gun"] > 38) & (pos[:, 78, 3] > 0) & (z["death"] > 38)
    assert ok.sum() == 3216
    ids = z["ids"][ok]
    peers = t["wrong"][ids]
    assert (peers != ids).all() and (c["g"][peers] == c["g"][ids]).all()
    report = c["audio"][peers, 1, 0]
    peer = A[report.argmax(1)] * (report.sum(1) == 1)
    ix = np.flatnonzero(m)[ok]
    b = {k: (v[:, ix] if k.startswith(("train_", "test_")) else v[ix]) for k, v in a.items()}
    b.update(peer=peer, rel=z["rel"][ok], pos=pos[ok], mirror=z["perm"][ok], lens=z["lens"][ok])
    assert (b["hit"] > 38).all() and (b["view"] > 38).all()
    print(len(ix), [(k, (b[k] <= 128).sum()) for k in ("shot", "hit", "view", "lens")])
    if BANK.exists():
        old = load()
        assert set(old) == set(b)
        for k, v in b.items():
            np.testing.assert_array_equal(v, old[k])
    else:
        np.savez(BANK, **b)


if __name__ == "__main__":
    main()
