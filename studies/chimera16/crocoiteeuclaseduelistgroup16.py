"""Group paired damage errors around a shared opponent.
Projected graph membership is frozen at the read. Outcome masks are
training-only weights. Every ungrouped live edge retains its coefficient."""

import numpy as np
from crocoiteeuclasebalancescore16 import FILE as DATA
from crocoiteeuclaseduelistnet16 import ROOT, SEEDS, data, development, g, rotate, sample, torch, train

FILE = ROOT / "crocoiteeuclaseduelistgroup-local.npz"
MODES = ("trio", "rotated", "project", "fan", "observed", "single2", "single4", "mix")
WEIGHT = 1.0


def graphs(a, hp, truth):
    links = a["project"][:, :5, 5:]
    sizes = a["size"][:, :5, None]
    triple = links & (sizes == 3)
    assert np.all((triple.sum((1, 2)) % 2) == 0)
    perm = rotate(hp != 0)
    sham = triple[np.arange(len(hp))[:, None, None], perm[:, :5, None], perm[:, None, 5:] - 5]
    np.testing.assert_array_equal(triple.sum((1, 2)), sham.sum((1, 2)))
    known = abs(truth[:, :, :, 0].sum(2) * np.abs(hp) - a["actual"]) < 1e-5
    valid = known[:, :5, None] & known[:, None, 5:]
    return dict(trio=triple, rotated=sham, project=links, observed=valid)


def objective(truth, graphs, mode):
    target = torch.as_tensor(truth[..., 0], device="cuda")
    flag = torch.as_tensor(graphs[mode], device="cuda") if mode in graphs else None

    def loss(ix, hazard, logits):
        h = hazard[..., 0]
        credit = h / h.sum(3, keepdim=True).clamp_min(1e-12)
        err = logits[..., 0].sigmoid().unsqueeze(3) * credit - target[ix]
        if mode in ("single2", "single4"):
            return int(mode[-1]) * err.square().sum() / 20
        a, b = err.reshape(*ix.shape, 2, 5, 5).unbind(2)
        d = a - b.transpose(-1, -2)
        if mode == "observed":
            return WEIGHT * (d.square() * flag[ix]).sum() / 20
        if mode == "mix":
            return (0.5 * err.square().sum() + 0.5 * d.square().sum()) / 20
        part = d if flag is None else d * flag[ix]
        other = 0 if flag is None else (d - part).square().sum()
        grouped = (part.sum(2).square().sum() + part.sum(3).square().sum()) * 0.5
        return WEIGHT * (grouped + other) / 20

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    with np.load(DATA) as a:
        np.testing.assert_array_equal(a["s"][a["q"]], i)
        graph = graphs(a, hp, truth)
    out = {}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            fn = objective(truth, graph, mode)
            forecasts = []
            for seed in SEEDS:
                v = train(x, y, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed, edge_loss=fn, attribution=True)[t, u]
                forecasts.append(v)
            out[split + "_" + mode] = np.mean(forecasts, axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
