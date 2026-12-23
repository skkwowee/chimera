"""Inject projected shooting lanes into the full competing hazard model."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, compile_process, fields, inputs, integrate, torch
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoiteeuclaseonyxedgenet16 import fit
from crocoiteeuclasezinciteclean16 import FILE as RAY

FILE = OUT / "crocoiteeuclasezincitefinal-local.npz"
MODES = ("forward", "short", "old", "instant", "brake", "stop", "reverse", "mix")


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    with np.load(CUE) as f:
        x = np.concatenate([b["x"], fields(b)["self"], f["cover"]], -1)
    call = compile_process(rosters=True)
    out = {}
    with np.load(RAY) as f:
        i = np.arange(10)[:, None]
        j = 5 * (1 - i // 5) + np.arange(5)

        def incoming(k):
            return f[k][:, j, i % 5]

        for mode in MODES:
            extra = np.zeros((*b["mask"].shape, 9), dtype="f")
            if mode == "mix":
                extra[:] = np.concatenate([incoming(k) for k in ("forward", "short", "brake")], axis=-1)
            elif mode != "pad":
                extra[:, :, :, :3] = incoming(mode)
            b["x"] = np.concatenate([x, extra * b["mask"][..., None]], -1)
            for split in SPLITS:
                draws = [fit(b, split, "ordered", seed) for seed in SEEDS]
                v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
                key = split + "_" + mode
                out[key] = integrate(call, v, b)
                out[key + "_rate"] = v
                out[key + "_seq"] = h
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
