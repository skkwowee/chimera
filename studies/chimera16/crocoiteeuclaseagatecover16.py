"""Count-centered tactical changes over every feasible post-exchange roster."""

import numpy as np
from crocoiteeuclaseagatemask16 import BITS, GROUP, OUT, load
from crocoiteeuclaseagatemask16 import FILE as MASK
from crocoiteeuclaseberylgatejoint16 import rotate
from crocoiteeuclasezinciteaction16 import FILE as ACTION
from crocoiteeuclasezinciteclean16 import FILE as RAY
from crocoitefeednet16 import degrees

FILE = OUT / "crocoiteeuclaseagatecover-local.npz"


def centered(n, m, value):
    key = n * 36 + GROUP[m]
    count = np.bincount(key)[key]
    avg = np.stack([np.bincount(key, weights=v)[key] / count for v in value.T], 1)
    result = value - avg
    np.testing.assert_allclose(np.bincount(key, weights=result[:, 0]), 0, atol=1e-6)
    return result.astype("f")


def signals(b, z):
    s = b["s"]
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    u = z["x"][s, 4]
    view = z["view"][s, 3][:, i, j]
    clear = u[:, :, 14, None] <= 0
    aim = np.exp(-degrees(u)[:, i, j] / 35)
    live = b["mask"]
    perm = rotate(b["alive"])
    with np.load(RAY) as f, np.load(ACTION) as a:
        rays = {k: f[k].astype(float) @ np.array([0.45, 0.35, 0.2]) for k in ("instant", "forward", "reverse")}
        sound = a["recent"][:, :, ::2].max(2)
    static = live * clear * aim * view
    future = live * clear * aim * rays["instant"]
    mix = 0.5 * (future + static)
    n = np.arange(len(u))[:, None, None]
    wrong = mix[n, perm[:, :, None], perm[n, j] % 5]
    assert not wrong[~live].any()
    distance = np.linalg.norm(u[:, i, :3] - u[:, j, :3], axis=-1)
    return dict(
        current=static,
        instant=future,
        blend=mix,
        slow=live * clear * aim * rays["forward"],
        reverse=live * clear * aim * rays["reverse"],
        wrong=wrong,
        reach=live * np.exp(-distance / 800),
        cue=mix * sound[:, :, None],
    )


def tactics(x, live):
    # Axes: row, firing side, shooter, opponent.
    a = live.reshape(-1, 2, 5)
    p = x.reshape(-1, 2, 5, 5) * a[:, :, :, None] * a[:, ::-1, None, :]
    coverage = 1 - (1 - p).prod(2)
    shooters = p.sum(3).clip(max=1)
    # Weight overlapping angles by the chance at least two shooters cover a rival.
    redundant = p.sum(2) - coverage
    unsupported = (coverage[:, ::-1] * (1 - shooters)).sum(2)

    def signed(z):
        return z[:, 0] - z[:, 1]

    return np.stack(
        [signed(coverage.sum(2)), signed(redundant.sum(2)), signed(shooters.sum(2)), signed(unsupported)], 1
    )


def main():
    b, z, d, _ = load()
    with np.load(MASK) as a:
        n, m = a["n"], a["m"]
    keep = b["alive"][n] & (BITS[m] == 0)
    out = {}
    for name, x in signals(b, z).items():
        base = tactics(x, b["alive"])
        value = np.empty((len(n), 4))
        for ix in np.array_split(np.arange(len(n)), 1 + len(n) // 30000):
            value[ix] = tactics(x[n[ix]], keep[ix])
        out[name] = centered(n, m, value)
        out[name + "_state"] = base.astype("f")
        print(name, np.abs(out[name]).mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
