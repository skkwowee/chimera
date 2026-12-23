"""Inject projected shooting lanes into the full competing hazard model."""

import numpy as np
from crocoiteeuclaseazuritedata16 import FILE as DATA
from crocoiteeuclaseazuriteray16 import FILE as RAY
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, compile_process, fields, inputs, integrate, torch
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoiteeuclaseonyxedgenet16 import fit, gpu
from crocoiteeuclasespheneangle16 import links

FILE = OUT / "crocoiteeuclaseazuritejoint-local.npz"
MODES = ("pad", "forward", "reverse", "observer", "target", "joint", "teach", "shuffle")


def supervision(d, mode):
    n = np.arange(len(d["obs"]))
    idx = d["obs"]
    l = d["l"][idx]
    rr = links()[3][l]
    mask = np.zeros((len(n), 50), dtype="f")
    y = np.zeros_like(mask)
    mask[n[:, None], rr] = d["mask"][idx] & d["ok"][:, None]
    label = d["future"]
    if mode == "shuffle":
        label = label[n[:, None], d["perm"][idx]]
    y[n[:, None], rr] = label
    return gpu(mask), gpu(y), 2.0


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    with np.load(CUE) as f:
        x = np.concatenate([b["x"], fields(b)["self"], f["cover"]], -1)
    with np.load(DATA) as f:
        d = dict(f)
    call = compile_process(rosters=True)
    out = {}
    with np.load(RAY) as f:
        i = np.arange(10)[:, None]
        j = 5 * (1 - i // 5) + np.arange(5)

        def incoming(k):
            return f[k][:, j, i % 5]

        for mode in MODES:
            extra = np.zeros((*b["mask"].shape, 9), dtype="f")
            if mode in ("joint", "teach", "shuffle"):
                extra[:] = np.concatenate([incoming(k) for k in ("forward", "observer", "target")], axis=-1)
            elif mode != "pad":
                extra[:, :, :, :3] = incoming(mode)
            b["x"] = np.concatenate([x, extra * b["mask"][..., None]], -1)
            aux = supervision(d, mode) if mode in ("teach", "shuffle") else None
            for split in SPLITS:
                draws = [fit(b, split, "ordered", seed, sight=aux) for seed in SEEDS]
                v, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
                key = split + "_" + mode
                out[key] = integrate(call, v, b)
                out[key + "_rate"] = v
                out[key + "_seq"] = h
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
