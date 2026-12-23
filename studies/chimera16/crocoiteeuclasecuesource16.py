"""Refit with corrected prior sight and identity/timing controls.
Reassign emissions before computing cue-distance and cue-turn products."""

import numpy as np
from crocoiteeuclaseclockplayer16 import (
    GRID,
    KIT,
    ROOT,
    SEEDS,
    STATE,
    design,
    development,
    extra,
    g,
    history,
    rotate,
    sample,
    torch,
    train,
)
from crocoiteeuclasecuenet16 import build
from crocoiteeuclaseexitgrid16 import events
from crocoiteeuclaseray16 import degrees, grid

FILE = ROOT / "crocoiteeuclasecuesource-local.npz"
MODES = ("clean", "rich", "rotate", "old", "foot", "sham")


def variants(z, b, h, x):
    s, q, j, path = grid(z)
    t, u, v, ok = b["t"], b["u"], b["v"], b["live"]
    np.testing.assert_array_equal(q[t], b["q"])
    np.testing.assert_array_equal(j[t], b["j"])
    now = path[:, -1]
    live = now[:, :, 5] > 0
    alt = rotate(live)
    n = np.where(z["hs"] == 24)[0].item()
    np.testing.assert_array_equal(z["off"][7], 24)
    row = t[:, None]
    angle = degrees(path[:, -2])
    line = z["view"][s[q], n]
    first = (j[t] == 0)[:, None] & ok
    time = (
        (100 * z["r"][s[q], None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[q], None] + 32 * (j[:, None] + 1)
    )
    count = events(z)
    cues = {}
    for offset in (0, -32):
        cues[offset] = np.stack(
            [
                count(name, offset + left, offset + right, time) > 0
                for name in ("shot", "step", "take")
                for left, right in ((-8, 0), (-24, -8), (-16, 0), (-32, -16))
            ],
            2,
        ).reshape(len(q), 10, 3, 4)

    def make(mode):
        data = build(h, x, ok, "quiet")
        for start, off, a, c in ((41, 86, v, u[:, None]), (0, 100, u[:, None], v)):
            # a observes c. The first history block observes the focal actor.
            if mode != "check":
                seen = line[row, a, c] & (angle[row, a, c] <= 45) & (path[row, -2, a, 14] <= 0)
                data[:, :, off + 3][first] = 2 * seen[first]
            if mode == "clean":
                continue
            source = alt[row, c] if mode in ("rotate", "sham") else c
            distance = np.linalg.norm(now[row, a, :3] - now[row, c, :3], axis=2)
            for k in range(3):
                if mode in ("foot", "sham") and k != 1:
                    continue
                active = cues[-32 if mode == "old" else 0][row, source, k]
                if k > 0:
                    step = 41 - start + 8 + 3 * k
                    data[:, :, step : step + 2] = 3 * active[:, :, 2:]
                idx = off + 5 + 3 * k
                data[:, :, idx : idx + 2] = 2 * active[:, :, :2] * np.exp(-distance[:, :, None] / 1200)
                data[:, :, idx + 2] = data[:, :, off + 1] * active[:, :, 1]
        data[~ok] = 0
        return data

    np.testing.assert_allclose(make("check"), build(h, x, ok, "sfd"), rtol=1e-5, atol=1e-6)
    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as b, np.load(KIT) as kit, np.load(STATE) as a:
        t, u, ok = b["t"], b["u"], b["live"]
        ix = np.unique(t, return_index=True)[1]
        q, j = b["q"][ix], b["j"][ix]
        i = b["s"][q]
        np.testing.assert_array_equal(b["s"], a["s"])
        hp = (a["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        x = design(b, kit, "combined")
        h = history(z, b)
        make = variants(z, b, h, x)
        full = np.zeros((len(i), 10, 5, x.shape[2] + h.shape[2]), "f")
        mask = np.zeros(full.shape[:3], bool)
        mask[t, u] = ok
        y = np.zeros((len(i), 10, 20), "f")
        y[t, u, :10] = b["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        y[t, u, 10:] = extra(b, z)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            full[t, u] = make(mode)
            lab = y.copy()
            for seed in SEEDS:
                out[split + "_" + mode + str(seed)] = train(
                    full, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                )[t, u]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
