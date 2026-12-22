"""Zirconolite. Shared sectors on both sides of a spectator forecast.

For each team anchor a separate search on their player involved in
the injury. For the attacking side that uses the identity and pose
of their shooter to hypothesize the target. Hence spectator only.
Supply no true opposite endpoint to the local search. Teams may
exchange anonymous reports immediately. Use no pose or sound later
than the decision. The wound plane and friendly masking conventions
are unchanged. Save only through-clock features in shared memory.
"""

import numpy as np
import pandas as pd
from refugegrid16 import read
from rhenitewide16 import events
from tourmalinitebank16 import load as source
from zirconolitebank16 import CACHE, batch, development, mesh_for

BANK = CACHE / "zirconoliteten-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "age", "v"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def main():
    z = source()
    b = read()
    ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0
    np.testing.assert_array_equal(z["ten_k"], b["i"][ix])
    np.testing.assert_array_equal(b["off"][5:10], np.arange(0, 33, 8))
    pos = b["x"][ix, 5:10]
    n = len(ix)
    last = z["age"] // 8
    u = np.arange(n)
    np.testing.assert_array_equal(z["ten_live"], pos[u, last, :, 5] > 0)
    focus = np.stack([np.where(z["side"] == s, z["v"], z["ten_k"]) for s in (0, 1)], 1)
    assert np.all(focus // 5 == np.arange(2)[None])
    sound = []
    for s in (0, 1):
        own = np.broadcast_to(np.arange(5) + 5 * s, (n, 5))
        # Discard outcome fields and truncate the independently masked bins.
        q = events(dict(z, k=z["ten_k"]), pos, own)["sound"]
        q &= np.arange(6)[None, None, :, None, None] <= last[:, None, None, None, None]
        sound.append(q)
    reports = np.stack(sound, 1)
    arena = development()[0]["map"].to_numpy()[z["r"]]
    out = {k: z[k] for k in ("r", "tick", "v", "age")}
    for name in np.unique(arena):
        scene, mesh, tri = mesh_for(name)
        ids = np.flatnonzero(arena == name)
        for idx in np.array_split(ids, (len(ids) + 255) // 256):
            at = np.minimum(last[idx, None], np.arange(33)[None] // 8)
            x = pos[idx[:, None], at].transpose(0, 2, 1, 3).reshape(-1, 5, 33, 15)
            a = dict(x=x, sound=reports[idx].reshape(-1, 5, 6, 2, 12), v=focus[idx].ravel())
            for k, v in batch(a, np.arange(len(x)), scene).items():
                if k not in out:
                    out[k] = np.zeros((n, 10, v.shape[-1]), "f")
                assert np.isfinite(v).all()
                out[k][idx] = v.reshape(len(idx), 10, -1)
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
