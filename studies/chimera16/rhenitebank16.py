"""Rhenite. Pool all development injury clocks for ten-player training.

Each decision uses its own through-clock histories and targets through
two further seconds or earlier round end. No selectivity on later clocks.
Mask only the side's own repeated steps or gun sounds. Use public scores,
spectator positions, wall rays, possible views and relative action
histories. No exact kit, player ID or map name. Check the +32 cohort
against Peridot before fitting. The fold always holds out entire demos.
"""

import numpy as np
import pandas as pd
from jaspergate16 import features
from malachitebank16 import OUT, development, geometry, notes, read, signals, source
from malachitebank16 import load as old
from malachitenet16 import features as reference

BANK = OUT / "rhenitebank-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def main():
    q = source()
    z = {k: q[k] for k in ("r", "v", "tick", "age", "side", "win")}
    z.update({k: v for k, v in q.items() if k.startswith(("train_", "test_"))})
    d = development()[0]
    b = read()
    ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0 and (np.diff(z["age"]) >= 0).all()
    raw = np.load(OUT / "popfire-local.npz")["events"]
    out = []
    for h in (0, 16, 32):
        m = z["age"] == h
        a = {k: q[k][m] for k in ("r", "v", "tick", "age", "side", "win")}
        a["ten_k"] = b["i"][ix[m]]
        t = dict(a, tick=a["tick"] + h - 16)
        x, geo = geometry(t, d, dict(b, off=b["off"] + 16 - h), ix[m])
        a.update(geo)
        a.update(signals(t, raw, a["ten_k"]))
        a.update(ten_x=x, ten_live=x[:, -1, :, 5] > 0, ten_sound=notes(a, b, ix[m], raw))
        assert not a["ten_y"][~a["ten_live"]].any()
        u = np.arange(len(x))[:, None]
        own = a["side"][:, None] * 5 + np.arange(5)
        np.testing.assert_array_equal(a["ten_sound"][u, own], q["notes"][m])
        np.testing.assert_array_equal(a["ten_view"][u, own, :, 0].any(2), q["screen"][m])
        clock = a["tick"] + h
        pub = np.c_[a["side"], (clock - b["start"][ix[m]]) / 64, b["plant"][ix[m]] <= clock]
        data, g = features(a, "both")
        data = np.concatenate([data, np.broadcast_to(pub[:, None], (*data.shape[:2], 3))], 2).astype("f")
        part = {k: a[k] for k in ("ten_y", "ten_live", "ten_death", "ten_k")}
        part.update(data=data, graph=g)
        out.append(part)
        print(h, data.shape, flush=True)
        if h == 32:
            prev = old()
            for k in ("r", "tick", "v", "ten_live", "ten_k", "ten_death", "ten_y"):
                np.testing.assert_array_equal(prev[k], a[k])
            rx, rg = reference(prev, "now")
            np.testing.assert_array_equal(rx, data)
            np.testing.assert_array_equal(rg, g)
    z.update({k: np.concatenate([a[k] for a in out]) for k in out[0]})
    for s in ("strict", "teams", "maps"):
        for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
            assert not np.intersect1d(z["r"][tr], z["r"][te]).size
    if BANK.exists():
        prev = load()
        assert set(prev) == set(z)
        for k, v in z.items():
            np.testing.assert_array_equal(v, prev[k])
    else:
        np.savez(BANK, **z)


if __name__ == "__main__":
    main()
