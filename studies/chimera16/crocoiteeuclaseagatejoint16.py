"""End-to-end win supervision via a differentiable two-death event tree."""

import numpy as np
from crocoiteeuclaseagatetable16 import FILE as TABLE
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, compile_process, fields, inputs, integrate, torch
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoiteeuclaseonyxedgenet16 import fit, gpu, graph
from crocoiteeuclasezinciteclean16 import FILE as RAY
from crocoiteeuclasezincitefinal16 import FILE as REF

FILE = OUT / "crocoiteeuclaseagatejoint-local.npz"
MODES = ("instant", "light", "medium", "strong", "brier", "tactical", "forward", "smooth")


def extra(b, table, mode):
    f, g, _, _, normal, reply, again = graph(b)
    allowed = normal | reply | again
    branches = gpu(
        np.concatenate([allowed * (np.arange(50) < 25), allowed * (np.arange(50) >= 25)], 0).astype("f").T.copy()
    )
    price = gpu(table)
    fold = gpu(np.arange(len(table))[:, None])
    y = gpu(b["win"].astype("f"))
    truth = (f.astype(int) + g).reshape(-1, 2, 25).sum(2)
    count = gpu(np.where(truth.sum(1) < 2, truth[:, 0] + 2 * truth[:, 1], 3 + truth[:, 1]))

    def penalty(idx, rate, order, first, tie):
        w = order.exp()
        z = 1 + w.sum(-1)
        t, c = (w @ branches).chunk(2, dim=-1)
        h = w / z.unsqueeze(-1) / (1 + t + c)

        def side(v):
            return v.reshape(*idx.shape, 2, 25).sum(-1).unbind(-1)

        one, two = side(h)
        a, b0 = side(h * t)
        c0, d = side(h * c)
        law = torch.stack([1 / z, one, two, a, b0 + c0, d], -1)
        p = (law * price[fold, idx]).sum(-1).clamp(1e-6, 1 - 1e-6)
        target = y[idx]
        if mode == "tactical":
            cost = -law.gather(-1, count[idx].unsqueeze(-1)).squeeze(-1).clamp_min(1e-12).log()
        elif mode == "brier":
            cost = (p - target) ** 2
        else:
            cost = -(p.log() * target + torch.log1p(-p) * (1 - target))
        coef = {"light": 2, "strong": 32, "brier": 24, "tactical": 2}.get(mode, 8)
        return coef * ((1 - tie) * cost).sum()

    return penalty


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    with np.load(CUE) as f:
        x = np.concatenate([b["x"], fields(b)["self"], f["cover"]], -1)
    call = compile_process(rosters=True)
    with np.load(REF) as ref:
        out = {k: ref[k] for k in ref if "_instant" in k}
    with np.load(RAY) as f, np.load(TABLE) as tables:
        i = np.arange(10)[:, None]
        j = 5 * (1 - i // 5) + np.arange(5)
        for mode in MODES[1:]:
            extra_x = np.zeros((*b["mask"].shape, 9), dtype="f")
            v = f["forward" if mode == "forward" else "instant"][:, j, i % 5]
            extra_x[..., :3] = v if mode != "smooth" else 0.5 * v + 0.5 * f["forward"][:, j, i % 5]
            b["x"] = np.concatenate([x, extra_x * b["mask"][..., None]], -1)
            for split in SPLITS:
                supplement = extra(b, tables[split], mode)
                draws = [fit(b, split, "ordered", seed, supplement) for seed in SEEDS]
                rate, h, p = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
                key = split + "_" + mode
                out[key] = integrate(call, rate, b)
                out[key + "_rate"] = rate
                out[key + "_seq"] = h
                print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
