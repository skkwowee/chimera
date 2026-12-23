"""Causal-time pre-aim, competing attention and projection cues.
Only inputs at or before the kill landmark are used."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasemicanet16 import OUT, data
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasespinelcue-local.npz"
MODES = ("pad", "aim", "focus", "joint", "wrong", "old", "sound", "motion")


def main():
    b = data()
    z = sample()
    s = b["s"]
    np.testing.assert_array_equal(z["off"][:5], [-32, -16, -8, -1, 0])
    np.testing.assert_array_equal(z["hs"][:4], [-16, -8, -1, 0])
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    perm = rotate(b["alive"])
    n, i, k = np.where(b["mask"])
    j = 5 * (1 - i // 5) + k

    def build(mode):
        h = 1 if mode == "old" else 4
        before = 0 if h == 1 else 1
        x = z["x"][s, h]
        old = z["x"][s, before]
        d = degrees(x)
        prev = degrees(old)
        line = z["view"][s, h - 1] & (x[:, :, 14, None] <= 0)
        projected = x.copy()
        projected[:, :, :3] += 1.5 * (x[:, :, :3] - old[:, :, :3])
        lead = degrees(projected)
        other = perm[n, i] if mode == "wrong" else i
        rival = (np.arange(10) // 5 != i[:, None] // 5) & (np.arange(10) != j[:, None]) & b["alive"][n]
        focus = (np.exp(-d[n, other] / 20) * line[n, other] * rival).max(1)
        # Incoming aim and its recent change, plus extrapolated positions.
        aim = np.exp(-d[n, j, i] / 20)
        close = np.exp(-lead[n, j, i] / 20)
        gain = aim - np.exp(-prev[n, j, i] / 20)
        blind = ~line[n, j, i]
        side = d[n, i, j] > 45
        off = side & blind
        end = -16 if h == 1 else 0

        def heard(name, range_):
            src = count(name, end - 24, end, clock) > 0
            dist = np.linalg.norm(x[n, i, :3] - x[n, j, :3], axis=-1)
            return src[n, j] * np.exp(-dist / range_)

        p = np.stack([aim, gain, close, aim * off, close * off, gain * off], 1)
        q = np.stack([focus, focus * side, focus * off, focus * aim, focus * aim * off, focus * close * off], 1)
        if mode == "aim":
            q *= 0
        if mode == "focus":
            p *= 0
        if mode == "motion":
            q *= 0
            p = np.stack([aim, close - aim, close, aim * off, close * off, (close - aim) * off], 1)
        if mode == "sound":
            step = heard("step", 650)
            fire = heard("shot", 1600)
            damage = count("take", -24, 0, clock)[n, i] > 0
            q = np.stack([step, fire, step * focus, fire * focus, damage * focus, damage * aim], 1)
        out = np.zeros((*b["mask"].shape, 12), dtype="f")
        out[n, i, k] = np.c_[p, q]
        assert np.isfinite(out).all()
        return out

    out = {mode: build(mode) for mode in MODES[1:]}
    out["pad"] = np.zeros_like(out["aim"])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
