"""Distill later teacher distributions strictly within each outer training fold."""

import numpy as np
from crocoiteeuclasequillnet16 import SPLITS, batches, features, gpu, load, pack, path, predict, solve, torch


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    from crocoiteeuclasequilldata16 import rotate

    rot = rotate(a["live"])
    out = {}
    live = gpu(a["live"])
    y = gpu(a["y"])
    x = gpu(features(a, 0, "base"))
    teachers = {h: gpu(features(a, h, "base")) for h in (16, 32)}
    with np.load(path("net")) as f:
        for split in SPLITS:
            k = split + "_"
            coef = {h: f[k + str(h) + "_base_beta"] for h in teachers}
            ix = 0
            dest = {
                name: np.zeros_like(a["y"], float) for name in ("half16", "all16", "half32", "all32", "both", "swapped")
            }
            for tr, te in batches(b, split):
                target = {}
                for h in teachers:
                    w = gpu(coef[h][ix : ix + len(tr)])
                    pred = predict(teachers[h], live, w)
                    use = gpu(tr & a["ok"] & a[str(h) + "_valid"]).bool()[:, :, None]
                    # Ineligible cases use the observed label. No future eligibility enters inference.
                    target[h] = torch.where(use, pred, y)
                ix += len(tr)
                wrong = torch.gather(target[32], 2, torch.as_tensor(rot, device="cuda")[None].expand(len(tr), -1, -1))
                wrong = torch.where(gpu(tr & a["32_valid"]).bool()[:, :, None], wrong, y)
                soft = dict(
                    half16=0.5 * (target[16] + y),
                    all16=target[16],
                    half32=0.5 * (target[32] + y),
                    all32=target[32],
                    both=(y + target[16] + target[32]) / 3,
                    swapped=0.5 * (wrong + y),
                )
                for name, label in soft.items():
                    w = solve(x, live, label, tr & a["ok"])
                    pack(dest[name], predict(x, live, w), te)
            for name, v in dest.items():
                assert not v[~a["live"]].any() and np.isfinite(v).all()
                out[k + name] = v
            print(split, torch.cuda.max_memory_allocated())
    np.savez(path("student"), **out)


if __name__ == "__main__":
    main()
