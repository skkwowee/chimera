"""Target the next reply on the landmark killer in the joint process."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, compile_process, fields, inputs, integrate, torch
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoiteeuclasefeldspargraph16 import FILE as SOURCE
from crocoiteeuclaseonyxedgenet16 import fit, gpu

FILE = OUT / "crocoiteeuclasefeldsparreply-local.npz"
MODES = ("cover", "binary", "identity", "both", "strong", "adapt", "control")


def extra(b, mode):
    killer = b["killer"]
    if mode == "control":
        from crocoiteeuclaseberylgatejoint16 import rotate

        killer = rotate(b["alive"])[np.arange(len(killer)), killer]
    select = gpu((np.arange(10) == killer[:, None]).astype("f"))

    def penalty(idx, rate, order, first, tie):
        # Exact first competing event, before any roster changes.
        h = rate.exp()
        total = h.sum((2, 3))
        w = (total - total.cumsum(-1)).exp() * (-torch.expm1(-total)) / total.clamp_min(1e-12)
        risk = (h * w[:, :, None, None, :]).sum(-1)
        prob = order.exp()
        seq = (prob / (1 + prob.sum(-1, keepdim=True))).reshape_as(risk)
        sel = select[idx].unsqueeze(-1)
        p = (((risk + seq) * 0.5) * sel).sum(2)
        y = (first.reshape_as(risk) * sel).sum(2)
        q = p.sum(-1).clamp(1e-7, 1 - 1e-7)
        hit = y.sum(-1)
        binary = -hit * q.log() - (1 - hit) * torch.log1p(-q)
        who = -(y * (p.clamp_min(1e-12).log() - q.log().unsqueeze(-1))).sum(-1)
        loss = who if mode == "identity" else binary if mode == "binary" else who + binary
        return (4 if mode == "strong" else 1) * ((1 - tie) * loss).sum()

    return penalty


def main():
    torch.use_deterministic_algorithms(True)
    b = inputs()
    x = np.concatenate([b["x"], fields(b)["self"]], -1)
    call = compile_process(rosters=True)
    with np.load(SOURCE) as a:
        out = {k: a[k] for k in a if "_cover" in k}
    with np.load(CUE) as f:
        for mode in MODES[1:]:
            b["x"] = np.concatenate([x, f["react" if mode == "adapt" else "cover"]], -1)
            loss = extra(b, mode)
            for split in SPLITS:
                draws = [fit(b, split, "ordered", seed, loss) for seed in SEEDS]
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
