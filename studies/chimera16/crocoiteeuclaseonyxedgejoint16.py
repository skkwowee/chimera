"""Distributional forecasts with identical ordered-kill weights."""

from crocoiteeuclaseonyxedgenet16 import FILE as SOURCE
from crocoiteeuclaseonyxedgenet16 import (
    OUT,
    SEEDS,
    SPLITS,
    compile_process,
    fields,
    fit,
    inputs,
    integrate,
    np,
    torch,
)

FILE = OUT / "crocoiteeuclaseonyxedgejoint-local.npz"
MODES = ("ordered", "orderonly", "rank", "direction", "exact")


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    extras = fields(b)
    x = b.pop("x")
    call = compile_process(rosters=True)
    out = {}
    for mode in MODES:
        if mode in ("ordered",):
            with np.load(SOURCE) as a:
                out.update({k: a[k] for k in a if any(k.startswith(split + "_" + mode) for split in SPLITS)})
            continue
        b["x"] = np.concatenate([x, extras["self"]], -1)
        for split in SPLITS:
            draws = [fit(b, split, mode, seed) for seed in SEEDS]
            v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = integrate(call, v, b)
            out[key + "_aux"] = p
            out[key + "_rate"] = v
            out[key + "_seq"] = h
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
