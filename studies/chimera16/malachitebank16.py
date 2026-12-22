"""Malachite. Ten-slot spectator clocks on identical +32 decisions.

Keep the live roster fixed by eligibility. Use the Ilmenite four
poses and half-second actor histories at the wound, +16 and +32.
Only +32 supplies targets through +160 or earlier round end. Earlier
outcomes returned by the common extractor are discarded.
"""

import numpy as np
import pandas as pd
from ilmenitebank16 import OUT, development, geometry, notes, read, signals
from labradoritebank16 import load as source

BANK = OUT / "malachitebank-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def at(z, h):
    return dict(z, **{k[3:]: v for k, v in z.items() if k.startswith(f"{h:02d}_")})


def main():
    q = source()
    m = q["age"] == 32
    z = {k: q[k][m] for k in ("r", "tick", "v", "side", "win")}
    for k in q:
        if k.startswith(("train_", "test_")):
            z[k] = q[k][:, m]
    d = development()[0]
    b = read()
    ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0
    k = b["i"][ix]
    z["ten_k"] = k
    raw = np.load(OUT / "popfire-local.npz")["events"]
    u = np.arange(len(k))
    own = z["side"][:, None] * 5 + np.arange(5)
    for h in (0, 16, 32):
        key = f"{h:02d}_"
        a = dict(z, tick=z["tick"] + h - 16)
        x, out = geometry(a, d, dict(b, off=b["off"] + 16 - h), ix)
        events = signals(a, raw, k)
        out.update(
            ten_x=x, ten_events=events["ten_events"], ten_sound=notes(dict(z, age=np.full(len(k), h)), b, ix, raw)
        )
        live = x[:, -1, :, 5] > 0
        if h == 0:
            z["ten_live"] = live
        np.testing.assert_array_equal(live, z["ten_live"])
        if h == 32:
            np.testing.assert_array_equal(out["ten_sound"][u[:, None], own], q["notes"][m])
            np.testing.assert_array_equal(out["ten_view"][u[:, None], own, :, 0].any(2), q["screen"][m])
            z.update(ten_y=events["ten_y"], ten_death=events["ten_death"])
            assert not z["ten_y"][~live].any()
        clock = z["tick"] + h
        out["public"] = np.c_[z["side"], (clock - b["start"][ix]) / 64, b["plant"][ix] <= clock]
        z.update({key + k: v for k, v in out.items()})
        print(h, len(k), live.sum(), flush=True)
    if BANK.exists():
        old = load()
        assert set(old) == set(z)
        for k, v in z.items():
            np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(BANK, **z)


if __name__ == "__main__":
    main()
